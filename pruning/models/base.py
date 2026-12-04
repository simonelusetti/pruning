from __future__ import annotations

import copy
import torch
import torch.nn as nn
from pruning.nnprune.canonicalize.attention import canonicalize_attention
from pruning.nnprune.canonicalize.gated import canonicalize_gated
from pruning.nnprune.canonicalize.mlp import canonicalize_mlp_tensors
from pruning.nnprune.network import linear_chains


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
        if hasattr(self.model, '_pruning_sharing'):
            self.model._pruning_sharing['edges'] = self.extra.get('sharing', [])

    def model_parameters(self):
        return sum(parameter.numel() for parameter in self.model.parameters())

    def affine_modules(self):
        return {name: module for name, module in self.model.named_modules() if type(module) is nn.Linear}

    def outside_removed(self):
        return 0

    def prepare(self, index):
        return {}

    def masked_remaining(self):
        return self.total - sum(int((~mask).sum()) for mask in self.extra["pruned_coordinates"].values()) - self.extra.get('shared_parameters', 0)

    def canonical_groups(self):
        """Canonical groups among the pruned modules: MLP chains as (names, activations), gated MLPs and attention."""
        if not hasattr(self, "_canonical_groups"):
            modules = self.affine_modules()
            chains = self.linear_chains() if hasattr(self, "linear_chains") else linear_chains(self.model)
            gated = self.gated_groups() if hasattr(self, "gated_groups") else []
            attention = self.attention_groups() if hasattr(self, "attention_groups") else []
            self._canonical_groups = (
                [(names, activations) for names, activations in chains if set(names) <= modules.keys()],
                [group for group in gated if set(group.names) <= modules.keys()],
                [group for group in attention if set(group.names) <= modules.keys()])
        return self._canonical_groups

    def canonicalize(self, values):
        """Rewrite parameter values in place without changing tensor shapes or the model graph."""
        modules, (chains, gated, attention) = self.affine_modules(), self.canonical_groups()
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
                extended = self.extra.get("attention_constraints", False)
                constants = self.attention_constants(group) if extended and hasattr(self, "attention_constants") else None
                canonicalize_attention(*(values[name] for name in group.names), group.heads, group.rotary,
                                       extended=extended, constant_inputs=constants)

    def canonical_removed(self):
        """Extra logical removals from fixed-shape canonicalization, without changing pruning state."""
        modules, (chains, gated, attention), count = self.affine_modules(), self.canonical_groups(), 0
        for names in [names for names, _ in chains] + [group.names for group in gated + attention]:
            values = {name: full(modules[name]).float() for name in names}
            nonzero = {name: value.ne(0) for name, value in values.items()}
            self.canonicalize(values)
            count += sum(int((nonzero[name] & values[name].eq(0)).sum()) for name in names)
        return count
