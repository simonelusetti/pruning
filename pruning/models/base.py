from __future__ import annotations

import copy
import time
import torch
import torch.nn as nn
from pruning.evaluation import classification_metrics, supervised_losses
from pruning.nnprune.canonicalize.attention import canonicalize_attention
from pruning.nnprune.canonicalize.gated import canonicalize_gated
from pruning.nnprune.canonicalize.mlp import canonicalize_mlp_tensors
from pruning.nnprune.network import linear_chains


def fisher_subset(data, count, seed, device):
    generator = torch.Generator(device=data[0].device).manual_seed(seed)
    indices = torch.randperm(len(data[0]), generator=generator, device=data[0].device)
    indices = indices[:count] if count is not None else indices
    return tuple(value[indices].to(device) for value in data)


def split_validation(data, seed=0):
    out = dict(data)
    x, y = data["val"]
    if len(x) < 2:
        raise ValueError("validation data needs at least two examples")
    generator = torch.Generator(device=x.device).manual_seed(seed + 1000)
    order = torch.randperm(len(x), generator=generator, device=x.device)
    first, second = order[:len(x) // 2], order[len(x) // 2:]
    out["valA"], out["valB"] = (x[first], y[first]), (x[second], y[second])
    return out


def profile(problem):
    """Fastest of at least three held-out evaluations (repeated until a second has elapsed): the minimum is the
    timing least affected by other load on the machine."""
    times = []
    while len(times) < 3 or (sum(times) < 1 and len(times) < 25):
        started = time.perf_counter()
        losses = problem.losses("reporting")
        times.append(time.perf_counter() - started)
    return losses, {"seconds": min(times), "repeats": len(times),
                    "parameter_bytes": problem.parameter_bytes()}


def silent(module):
    """Output units of a linear layer that are identically zero."""
    return module.weight.eq(0).all(1) & (module.bias.eq(0) if module.bias is not None else True)


def shrink_linear(module, keep, dim):
    weight = module.weight[keep] if dim == 0 else module.weight[:, keep]
    bias = module.bias if module.bias is None or dim == 1 else module.bias[keep]
    smaller = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None,
                        device=weight.device, dtype=weight.dtype)
    smaller.weight.copy_(weight)
    if bias is not None:
        smaller.bias.copy_(bias)
    return smaller


@torch.no_grad()
def compact_chain(container, indices):
    """Drop hidden units of a ReLU chain of linear layers that are silent or never read downstream."""
    for first, second in zip(indices, indices[1:]):
        keep = ~(container[second].weight.eq(0).all(0) | silent(container[first]))
        if not keep.all():
            container[first] = shrink_linear(container[first], keep, 0)
            container[second] = shrink_linear(container[second], keep, 1)


def full(module):
    """A linear module's weight with its bias as the last column."""
    return (torch.cat((module.weight.detach(), module.bias.detach()[:, None]), 1)
            if module.bias is not None else module.weight.detach().clone())


class TorchProblem:
    def __init__(self, model):
        self.model = model
        self.extra = {}

    def snapshot(self):
        return {"parameters": {name: value.detach().clone()
                                if getattr(self, "snapshot_device", None) is None else
                                value.detach().to(self.snapshot_device, copy=True)
                                for name, value in self.model.state_dict().items()},
                "structure": copy.deepcopy(self.extra)}

    def restore(self, snapshot):
        self.model.load_state_dict(snapshot["parameters"])
        self.extra = copy.deepcopy(snapshot["structure"])

    def model_parameters(self):
        return sum(parameter.numel() for parameter in self.model.parameters())

    def affine_modules(self):
        return {name: module for name, module in self.model.named_modules() if type(module) is nn.Linear}

    def parameter_bytes(self):
        return sum(parameter.numel() * parameter.element_size() for parameter in self.model.parameters())

    def outside_removed(self):
        return 0

    def compact(self):
        pass

    def profile(self):
        return profile(self)

    def prepare(self, index):
        return {}

    def fisher_data(self, count, seed):
        return fisher_subset(self.train, count, seed, self.device)

    def masked_remaining(self):
        return self.total - sum(int((~mask).sum()) for mask in self.extra["pruned_coordinates"].values())

    def cleanup_groups(self):
        """Canonical groups among the pruned modules: MLP chains as (names, activations), gated MLPs and attention."""
        if not hasattr(self, "_cleanup_groups"):
            modules = self.affine_modules()
            chains = self.linear_chains() if hasattr(self, "linear_chains") else linear_chains(self.model)
            gated = self.gated_groups() if hasattr(self, "gated_groups") else []
            attention = self.attention_groups() if hasattr(self, "attention_groups") else []
            self._cleanup_groups = (
                [(names, chain.activations) for chain in chains
                 if set(names := tuple(weight.rpartition(".")[0] for weight in chain.weights)) <= modules.keys()],
                [group for group in gated if set(group.names) <= modules.keys()],
                [group for group in attention if set(group.names) <= modules.keys()])
        return self._cleanup_groups

    def cleanup(self, values):
        """Function-preserving cleanup (dead units, folded constants), in place, of every group fully in `values`."""
        modules, (chains, gated, attention) = self.affine_modules(), self.cleanup_groups()
        for names, activations in chains:
            if set(names) <= values.keys():
                canonicalize_mlp_tensors([values[name][:, :modules[name].in_features] for name in names],
                                         [values[name][:, -1] if modules[name].bias is not None else None for name in names],
                                         activations)
        for group in gated:
            if set(group.names) <= values.keys():
                canonicalize_gated(*(values[name] for name in group.names))
        for group in attention:
            if set(group.names) <= values.keys():
                canonicalize_attention(*(values[name] for name in group.names), group.heads, group.rotary)

    def cleanup_removed(self):
        """Nonzero coefficients that cleanup would remove from the current model, one group at a time."""
        modules, (chains, gated, attention), count = self.affine_modules(), self.cleanup_groups(), 0
        for names in [names for names, _ in chains] + [group.names for group in gated + attention]:
            values = {name: full(modules[name]).float() for name in names}
            nonzero = {name: value.ne(0) for name, value in values.items()}
            self.cleanup(values)
            count += sum(int((nonzero[name] & values[name].eq(0)).sum()) for name in names)
        return count


class SupervisedProblem(TorchProblem):
    def losses(self, split):
        estimation = self.cfg.branch.get("estimation", {})
        return supervised_losses(self.model, self.splits[split], self.device, self.cfg.benchmark.batch_size,
                                 likelihood=estimation.get("likelihood", "auto"), variance=estimation.get("variance", 1.))

    def metrics(self, split):
        if self.cfg.branch.get("estimation", {}).get("likelihood", "auto") == "gaussian":
            return {}
        return classification_metrics(self.model, self.splits[split], self.device)

    def split_metadata(self, split):
        data = self.splits[split]
        count = len(data.dataset) if hasattr(data, "dataset") else len(data[0])
        return {"dataset": getattr(self, "dataset_name", self.cfg.benchmark.name), "split": split,
                "count": count, "seed": self.cfg.benchmark.validation_split_seed}
