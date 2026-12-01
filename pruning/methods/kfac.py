"""What our curvature methods share: the pruned coefficients, their neuron structure, budgets, cleanup and curvature.

Shared settings (conf/settings/default.yaml) mean the same thing in every method:
  scope   local: each solve unit meets the target on its own; global: one model-wide budget and problem.
  replay  local only: units are pruned block by block, each measured on the already pruned model.
  unit    weight: single coefficients; neuron: whole hidden units; both: either, with neuron savings credited.
  affine  biases are deletion candidates and compensation variables, or frozen.
  target  model: costs are the quadratic KL to the dense model; labels: deletion costs also carry g'delta, g the
          true-label loss gradient on the held-out selection split, with delta the deletion and, under compensation,
          its quadratic response. Compensation never follows g, so nothing moves unless something is deleted.
A solve unit is one affine module, or a whole canonical group (MLP chain, gated MLP) when neurons are candidates."""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
import math
import tempfile
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from pruning.evaluation import prediction_loss, tensor_batches
from pruning.nnprune.kronecker import KFAC, damage, example_kl, kronecker_factors, masked_cg
from pruning.nnprune.network import parameter_name
from pruning.nnprune.canonicalize.attention import AttentionGroup, head_rows, score_dims
from pruning.nnprune.canonicalize.gated import GatedGroup
from pruning.models.base import full
from pruning.nnprune.streaming import Store
from pruning.paths import SCRATCH
from pruning.models.opt import decoder_layers


def validate(branch, *, curvatures, scopes=("local", "global"), units=("weight", "neuron", "both")):
    if branch.scope not in scopes or branch.unit not in units or branch.curvature not in curvatures:
        raise ValueError(f"{branch.name} supports scope {scopes}, unit {units}, curvature {curvatures}")
    if branch.replay and (branch.scope != "local" or branch.curvature != "kfac"):
        raise ValueError("replay prunes block by block, so it needs scope=local and K-FAC curvature")
    if branch.compensation not in {"full", "none"}:
        raise ValueError("compensation is full or none")
    if branch.objective not in {"kl", "spread"} or (branch.objective == "spread" and branch.curvature != "kfac"):
        raise ValueError("objective is kl, or spread with K-FAC curvature")
    if branch.factor_backend not in {"memory", "streaming"} or (branch.factor_backend == "streaming" and branch.curvature != "kfac"):
        raise ValueError("factor_backend is memory, or streaming with K-FAC curvature")
    if branch.factor_backend == "streaming" and branch.replay:
        raise ValueError("replay already holds one layer's factors at a time; streaming applies without replay")
    if branch.target not in {"model", "labels"}:
        raise ValueError("target is model or labels")
    if not isinstance(branch.rounds, int) or branch.rounds < 1 or not isinstance(branch.round_curvature, bool):
        raise ValueError("rounds is a positive integer and round_curvature true or false")
    if branch.round_curvature and (branch.rounds < 2 or not branch.replay):
        raise ValueError("round_curvature re-estimates a layer between its passes: it needs rounds > 1 and replay "
                         "(without replay, smaller schedule steps re-estimate the same way)")
    if branch.target == "labels" and branch.unit != "weight":
        raise ValueError("target=labels supports unit=weight")


@dataclass(frozen=True)
class Cut:
    """One way to remove a structure's units: unit u deletes rows `index[u]` (axis 0, their first `fan` columns) or
    columns `index[u]` (axis 1) of module `name`."""
    name: str
    axis: int
    fan: int | None
    index: torch.Tensor


@dataclass(frozen=True)
class Structure:
    """Units removed by any one of their `cuts`, after which cleanup removes all of their `parts`."""
    cuts: tuple
    parts: tuple


def conditioned(a, fan):
    """Second moments of a row's first `fan` inputs with the rest of the row (its bias) left free to compensate: the
    Schur complement, which is the inverse of that block of the inverse."""
    if fan == a.shape[0]:
        return a
    return a[:fan, :fan] - a[:fan, fan:] @ torch.linalg.solve(a[fan:, fan:], a[fan:, :fan])


def blocks(matrix, index, *, invert):
    """matrix[index_u, index_u] for every unit, inverted when `invert`. Restricted inverses hold dead coordinates as
    zero rows and columns, so the inverse of the live part (dead diagonal set to one, then zeroed) is the pseudo-inverse."""
    index = index.to(matrix.device)
    block = matrix[index[:, :, None], index[:, None, :]]
    if not invert:
        return block
    dead = block.diagonal(dim1=1, dim2=2) <= 0
    inverse = torch.linalg.inv(block + torch.diag_embed(dead.to(block.dtype))) if index.shape[1] > 1 else 1 / (block + dead[:, :, None])
    return inverse.masked_fill(dead[:, :, None] | dead[:, None, :], 0.)


def structure_costs(left, right, weights, cut):
    """0.5 sum_bc weights[u,b,c] <left_b, right_c> over each unit's rows or columns: the K-FAC cost of deleting them
    together (exact OBS with inverse blocks, OBD with factor blocks)."""
    index = cut.index.to(left.device)
    if cut.axis == 0:
        return .5 * torch.einsum("ubc,ubf,ucf->u", weights, left[index], right[index])
    return .5 * torch.einsum("ubc,fub,fuc->u", weights, left[:, index], right[:, index])


def trusted(propose):
    """With target=labels a step is tried with the factor damping scaled by each of `branch.trust`, keeping the
    lowest selection-split loss: a grid Levenberg-Marquardt trust region on how far the linear term is believed."""
    def search(self, problem, target, index, progress):
        if self.branch.target != "labels":
            return propose(self, problem, target, index, progress)
        estimation = self.branch.estimation
        base, start, best = (estimation.a_damping, estimation.b_damping), problem.snapshot(), None
        try:
            for scale in self.branch.trust:
                problem.restore(start)
                estimation.a_damping, estimation.b_damping = base[0] * scale, base[1] * scale
                result = propose(self, problem, target, index, progress)
                loss = float(problem.losses("selection").mean())
                if best is None or loss < best[0]:
                    best = loss, scale, problem.snapshot(), result
        finally:
            estimation.a_damping, estimation.b_damping = base
        problem.restore(best[2])
        return best[3] | {"trust_scale": best[1], "trust_selection_loss": best[0]}
    return search


@torch.no_grad()
def write(module, values):
    module.weight.copy_(values[:, :module.in_features].to(module.weight))
    if module.bias is not None:
        module.bias.copy_(values[:, -1].to(module.bias))


class Coefficients:
    """The pruned coefficients of one method. With `cleanup` (methods that chase the savings K) every install is
    canonicalized, so each reported point is already cleaned; otherwise the path holds only the method's own
    deletions and cleanup is just reported alongside."""
    def __init__(self, problem, branch, *, cleanup):
        self.problem, self.branch, self.cleanup = problem, branch, cleanup
        model, extra = problem.model, problem.extra
        model.eval()
        self.modules = problem.affine_modules()
        self.device = problem.cfg.runtime.get("state_device", problem.device)
        self.initial = {name: full(module).ne(0).to(self.device) for name, module in self.modules.items()}
        extra["live"] = {name: torch.ones_like(mask) for name, mask in self.initial.items()}
        extra["pruned_coordinate_convention"] = "live"
        self.chains, self.gated, self.attention = problem.cleanup_groups()
        # Under cleanup, downstream biases absorb folded constants, so they are never deletion candidates.
        self.protected = {name for name in [name for names, _ in self.chains for name in names[1:]] +
                          [group.o for group in self.attention] if cleanup and self.modules[name].bias is not None}
        if (branch.objective == "spread" or branch.target == "labels") and hasattr(problem, "b_sequences"):
            raise ValueError("objective=spread and target=labels currently need a supervised benchmark")
        self.linear = {}
        self.dense = copy.deepcopy(model).eval() if branch.objective == "spread" else None
        self.account()

    def width(self, name):
        module = self.modules[name]
        return module.in_features + int(self.branch.affine and module.bias is not None)

    def value(self, name, dtype=None):
        return full(self.modules[name])[:, :self.width(name)].to(dtype or getattr(torch, self.branch.estimation.dtype))

    def live(self, name):
        """Free coordinates: deletions are permanent, so everything not yet deleted."""
        return self.problem.extra["live"][name][:, :self.width(name)].to(self.problem.device)

    def candidates(self, name):
        """Deletable coordinates: initially nonzero, still live, not a protected folding bias."""
        mask = self.initial[name] & self.problem.extra["live"][name]
        if name in self.protected:
            mask[:, -1] = False
        return mask[:, :self.width(name)].to(self.problem.device)

    def units(self):
        if self.branch.unit == "weight":
            return [((name,), None) for name in self.modules]
        units, used = [], set()
        for names, _ in self.chains:
            edges = tuple((left, right, self.modules[left].in_features) for left, right in zip(names, names[1:]))
            units.append((names, edges[0] if len(edges) == 1 else edges))
            used.update(names)
        for group in self.gated + self.attention:
            units.append((group.names, group))
            used.update(group.names)
        return units + ([((name,), None) for name in self.modules if name not in used] if self.branch.unit == "both" else [])

    def stages(self, units):
        """Units in forward order, grouped by the problem's blocks (decoder layers) or one unit per stage."""
        if not hasattr(self.problem, "stage"):
            return [[unit] for unit in units]
        groups = {}
        for unit in units:
            groups.setdefault(self.problem.stage(unit[0][0]), []).append(unit)
        return [groups[key] for key in sorted(groups)]

    def structures(self, pair, *, nested=False):
        """Removable structures of a canonical group; `nested` adds whole heads, which overlap their dimensions."""
        modules = self.modules
        if isinstance(pair, GatedGroup):
            units = torch.arange(modules[pair.gate].out_features)[:, None]
            cuts = (Cut(pair.gate, 0, modules[pair.gate].in_features, units), Cut(pair.up, 0, modules[pair.up].in_features, units),
                    Cut(pair.down, 1, None, units))
            return [Structure(cuts, cuts)]
        if isinstance(pair, AttentionGroup):
            q, k, v, o = pair.names
            width, fan = modules[q].out_features, modules[v].in_features
            dims, heads, scores = torch.arange(width)[:, None], head_rows(pair.heads, width), score_dims(pair.heads, width, pair.rotary)
            values = (Cut(v, 0, fan, dims), Cut(o, 1, None, dims))
            # A query cut takes the bias too (a constant query still weighs keys); a key bias never matters.
            quiet = (Cut(q, 0, self.width(q), scores),) if modules[q].bias is None or self.branch.affine else ()
            structures = [Structure(values, values),
                          Structure(quiet + (Cut(k, 0, self.width(k), scores),), (Cut(q, 0, None, scores), Cut(k, 0, None, scores)))]
            if nested:
                head = (Cut(v, 0, fan, heads), Cut(o, 1, None, heads))
                structures.append(Structure(head, head + (Cut(q, 0, None, heads), Cut(k, 0, None, heads))))
            return structures
        edges = [pair] if pair is not None and not isinstance(pair[0], tuple) else list(pair or ())
        result = []
        for left, right, fan in edges:
            units = torch.arange(modules[left].out_features)[:, None]
            cuts = (Cut(left, 0, fan, units), Cut(right, 1, None, units))
            result.append(Structure(cuts, cuts))
        return result

    def expand(self, name, value):
        module = self.modules[name]
        if value.shape[1] < module.in_features + int(module.bias is not None):
            value = torch.cat((value, module.bias.detach()[:, None].to(value)), 1)
        return value

    def removed(self, names, values=None):
        """Initially nonzero coordinates that are zero now, or would be after installing `values`."""
        current = {name: full(self.modules[name]) for name in names}
        if values is not None:
            current = {name: value.double() for name, value in current.items()}
            current.update({name: self.expand(name, value).double() for name, value in values.items()})
            if self.cleanup:
                self.problem.cleanup(current)
        return sum(int((self.initial[name] & current[name].eq(0).to(self.device)).sum()) for name in names)

    def size(self, names):
        return sum(self.initial[name].numel() for name in names)

    @torch.no_grad()
    def install(self, values):
        # Cleanup runs on the state device, so a large model's solved matrices need not stay on the GPU.
        full_values = {name: self.expand(name, value).double().to(self.device) for name, value in values.items()}
        if self.cleanup:
            touched = set(full_values)
            for names in [names for names, _ in self.chains] + [group.names for group in self.gated + self.attention]:
                if touched & set(names):
                    full_values.update({name: full(self.modules[name]).double().to(self.device) for name in names if name not in full_values})
            self.problem.cleanup(full_values)
        for name, value in full_values.items():
            write(self.modules[name], value)
            self.problem.extra["live"][name] &= ~(value.eq(0).to(self.device) & self.initial[name])
        self.account(full_values)

    def account(self, names=None):
        masks = self.problem.extra.setdefault("pruned_coordinates", {})
        for name in self.modules if names is None else names:
            module = self.modules[name]
            retained = full(module).ne(0).to(self.device) | ~self.initial[name]
            masks[parameter_name(name, "weight")] = retained[:, :module.in_features]
            if module.bias is not None:
                masks[parameter_name(name, "bias")] = retained[:, -1]

    def required(self, target, names=None):
        """New removals needed to reach `target`: model-wide, or within the given unit's modules."""
        problem = self.problem
        if names is None:
            return max(0, math.ceil(target * problem.total) - (problem.total - problem.remaining()))
        return max(0, math.ceil(target * self.size(names)) - self.removed(names))

    def factors(self, names, estimation):
        """Damped K-FAC factors. With objective=spread, each example is weighted by how much more than average the
        current model already distorts its prediction (exact KL from the dense model, standardized), which is the
        reweighted-Fisher step for the bound mean_i KL_i + beta * std_i KL_i, beta = sqrt(2 log(1/eta) / n).
        With target=labels the same call refreshes `linear`, the held-out gradient at the current weights."""
        problem, sampling = self.problem, self.problem.cfg.sampling
        language = hasattr(problem, "b_sequences")
        x, _ = problem.fisher_data(estimation.n, estimation.seed)
        weights = self.spread_weights(x, estimation) if self.dense is not None else None
        factors = kronecker_factors(
            problem.model, x, estimation, {name: self.modules[name] for name in names},
            b_inputs=torch.cat(problem.b_sequences).to(x.device) if language else None,
            max_b_tokens=(sampling.b_tokens or None) if language else None,
            a_batch_size=sampling.activation_batch_size if language else None,
            b_batch_size=sampling.b_batch_size if language else None, weights=weights,
            checkpoint=decoder_layers(problem.model) if language and sampling.b_checkpoint else ())
        if self.branch.target == "labels":
            self.linear.update(self.label_gradient(names, estimation))
        return {name: (a[:self.width(name), :self.width(name)], b) for name, (a, b) in factors.items()}

    @torch.no_grad()
    def spread_weights(self, x, estimation):
        def outputs(model):
            rows = [model(batch) for (batch,) in DataLoader(TensorDataset(x), batch_size=estimation.batch)]
            return torch.cat([row.logits if hasattr(row, "logits") else row for row in rows]).double()
        kl = example_kl(outputs(self.dense), outputs(self.problem.model), estimation)
        spread = kl.std(unbiased=False)
        z = (kl - kl.mean()) / spread if spread > 0 else torch.zeros_like(kl)
        beta = math.sqrt(2 * math.log(1 / estimation.confidence) / len(kl))
        return (1 + beta * z).clamp_min(0)

    def label_gradient(self, names, estimation):
        """Mean gradient of the true-label loss on the selection split, zero on coordinates no longer live."""
        data = self.problem.splits["selection"]
        parameters = [parameter for name in names for parameter in (self.modules[name].weight, self.modules[name].bias)
                      if parameter is not None]
        required = [parameter.requires_grad for parameter in parameters]
        totals, count = [torch.zeros_like(parameter, dtype=torch.float64) for parameter in parameters], 0
        try:
            for parameter in parameters:
                parameter.requires_grad_(True)
            with torch.enable_grad():
                for x, y in tensor_batches(data, estimation.batch):
                    output = self.problem.model(x.to(self.problem.device))
                    loss = prediction_loss(output, y.to(self.problem.device)).sum()
                    for total, gradient in zip(totals, torch.autograd.grad(loss, parameters)):
                        total += gradient.double()
                    count += len(y)
        finally:
            for parameter, flag in zip(parameters, required):
                parameter.requires_grad_(flag)
        totals, result = iter(totals), {}
        for name in names:
            gradient = next(totals) / count
            if self.modules[name].bias is not None:
                gradient = torch.cat((gradient, next(totals)[:, None] / count), 1)
            result[name] = gradient[:, :self.width(name)].masked_fill(~self.live(name), 0.).to(getattr(torch, estimation.dtype))
        return result

    @contextlib.contextmanager
    def store(self):
        """Factors and scores in memory, or in a scratch directory with factor_backend=streaming."""
        if self.branch.factor_backend == "memory":
            yield Store()
            return
        root = Path(self.problem.cfg.runtime.scratch or SCRATCH)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="factors-", dir=root) as directory:
            yield Store(Path(directory))

    def snapshot(self, units, store, estimation):
        """K-FAC factors on the unchanged model: one estimate, or one per stage when streaming."""
        groups = self.stages(units) if self.branch.factor_backend == "streaming" else [units]
        for group in groups:
            names = [name for names, _ in group for name in names]
            for name, factors in self.factors(names, estimation).items():
                store[name] = tuple(factor.to(self.device) for factor in factors)  # on the state device until used

    @contextlib.contextmanager
    def estimates(self, units, estimation):
        """Replay estimates each stage only when reached; otherwise freeze curvature before any unit is pruned."""
        if self.branch.replay:
            def stages():
                for stage in self.stages(units):
                    store = Store()
                    self.snapshot(stage, store, estimation)
                    yield stage, store
            yield stages()
        else:
            with self.store() as store:
                self.snapshot(units, store, estimation)
                yield [(units, store)]

    def step(self, target, prune, progress):
        """One schedule step of a K-FAC branch. Curvature is estimated per batch (one layer under replay, else every
        unit); each batch runs `branch.rounds` passes, re-estimating its curvature between passes with
        `branch.round_curvature`. A pass gives each solve group (the batch under global scope, each unit under local)
        an equal share of what it still needs; `prune(group, store, quota, history)` selects, compensates and
        installs, and returns its neuron cuts."""
        branch, problem, started, history, cuts = self.branch, self.problem, time.perf_counter(), [], 0
        before, rounds = problem.remaining(), branch.rounds
        with self.estimates(self.units(), branch.estimation) as batches:
            for batch, store in batches:
                groups = [batch] if branch.scope == "global" else [[unit] for unit in batch]
                for round_index in range(rounds):
                    if round_index and branch.round_curvature:
                        self.snapshot(batch, store, branch.estimation)
                    for group in groups:
                        first = len(history)
                        remaining = self.required(target, None if branch.scope == "global" else group[0][0])
                        cuts += prune(group, store, math.ceil(remaining / (rounds - round_index)), history)
                        for row in history[first:]:
                            row["round"] = round_index
                        progress(len(history), history, time.perf_counter() - started)
                # Overlapping candidates (a weight inside a chosen structure) can leave a group short; top it up.
                for group in groups:
                    remaining = self.required(target, None if branch.scope == "global" else group[0][0])
                    while remaining > 0:
                        first = len(history)
                        cuts += prune(group, store, remaining, history)
                        for row in history[first:]:
                            row["round"] = rounds
                        left = self.required(target, None if branch.scope == "global" else group[0][0])
                        if left >= remaining:
                            break
                        remaining = left
                progress(len(history), history, time.perf_counter() - started)
        return {"layers": history, "new_removed": before - problem.remaining(), "neuron_cuts": cuts,
                "predicted_fisher_damage": sum(row["predicted_fisher_damage"] for row in history)}

    def metric(self, store, names, *, inverses):
        return KFAC({name: tuple(factor.to(self.problem.device) for factor in store.get(name, self.problem.device)) for name in names},
                    inverses=inverses, live={name: self.live(name) for name in names})

    def parameter_costs(self, name, metric, value=None):
        value = self.value(name) if value is None else value
        compensate = self.branch.compensation == "full"
        cost = .5 * value.square() * (1 / metric.inverse_diagonal(name) if compensate else metric.diagonal(name))
        if name in self.linear:
            inverse_a, inverse_b = metric.inverses[name]
            cost = cost - value * (inverse_b @ self.linear[name] @ inverse_a / metric.inverse_diagonal(name)
                                   if compensate else self.linear[name])
        return cost

    def costs(self, unit, metric, structures):
        """Candidate costs of one unit on its current weights: every live weight (size 1) and every unit of each of
        `structures` (the cost of its cheapest cut over everything cleanup then frees). Without compensation a
        deletion costs its OBD diagonal term; with target=labels a weight also costs g'delta, delta being the deletion
        plus, under compensation, its quadratic response."""
        compensate, chunks = self.branch.compensation == "full", []
        if self.branch.unit != "neuron":
            for name in unit[0]:
                value = self.value(name)
                cost = self.parameter_costs(name, metric, value)
                chunks.append({"name": name, "ratio": cost.masked_fill(~(self.candidates(name) & value.ne(0)), torch.inf),
                               "size": None})
        for position, structure in enumerate(structures):
            costs = []
            for cut in structure.cuts:
                value, (a, b), (inverse_a, inverse_b) = self.value(cut.name), metric.factors[cut.name], metric.inverses[cut.name]
                if cut.axis == 0:
                    rows = value[:, :cut.fan]
                    moments = conditioned(a, cut.fan) if compensate else a[:cut.fan, :cut.fan]
                    weights = blocks(inverse_b if compensate else b, cut.index, invert=compensate)
                    costs.append(structure_costs(rows @ moments, rows, weights, cut))
                else:
                    weights = blocks(inverse_a if compensate else a, cut.index, invert=compensate)
                    costs.append(structure_costs(b @ value, value, weights, cut))
            size = 0
            for part in structure.parts:
                alive = self.open(part.name)
                size = size + alive.sum(1 - part.axis)[part.index.to(alive.device)].sum(1)
            cost, choice = torch.stack(costs).nan_to_num(nan=torch.inf).min(0)
            chunks.append({"structure": position, "ratio": torch.where(size > 0, cost / size.clamp_min(1), torch.inf),
                           "size": size.double(), "choice": choice})
        return chunks

    def open(self, name):
        """Coordinates a deletion can still free: initially nonzero, live and nonzero now (full width)."""
        return (self.initial[name] & self.problem.extra["live"][name]).to(self.problem.device) & full(self.modules[name]).ne(0)

    def apply(self, unit, chunks, chosen, structures, metric, history):
        """Delete the chosen candidates of one unit, give each changed module its exact compensation, install, and
        return how many structure units were cut. The rest of a cut structure is frozen (cleanup removes it, so it
        does not compensate); under affine a row cut keeps its bias free, the constant cleanup then folds."""
        names = unit[0]
        deleted = {name: torch.zeros_like(self.candidates(name)) for name in names}
        frozen = {name: torch.zeros_like(mask) for name, mask in deleted.items()}
        cuts, retired = 0, []
        for chunk, picked in zip(chunks, chosen):
            if "name" in chunk:
                deleted[chunk["name"]] |= picked.to(deleted[chunk["name"]].device)
                continue
            structure = structures[chunk["structure"]]
            cuts += int(picked.sum())
            for part in structure.parts:
                units = part.index[picked.cpu()].flatten()
                retired.append((part.name, part.axis, units))
                if part.axis == 0:
                    frozen[part.name][units] = True
                else:
                    frozen[part.name][:, units] = True
            for index, cut in enumerate(structure.cuts):
                units = cut.index[(picked & chunk["choice"].eq(index)).cpu()].flatten()
                if cut.axis == 0:
                    deleted[cut.name][units, :cut.fan] = True
                    frozen[cut.name][units, cut.fan:] = False
                else:
                    deleted[cut.name][:, units] = True
        values, options = {}, self.branch.options
        for name in names:
            # A structural cut also constrains initially zero coefficients that compensation may have made nonzero.
            mask = deleted[name] & self.live(name)
            if not mask.any():
                continue
            reference = {name: self.value(name)}
            solved = ({name: reference[name].masked_fill(mask, 0.)} if self.branch.compensation == "none" else
                      masked_cg(metric, reference, {name: reference[name].masked_fill(mask, 0.)},
                                {name: self.live(name) & ~mask & ~frozen[name]}, rtol=options.cg_rtol,
                                iterations=options.cg_max_iterations, strict=True, stop=options.cg_stop)[0])
            history.append({"module": name, "deleted": int(mask.sum()),
                            "predicted_fisher_damage": damage(metric, reference, solved)})
            values[name] = solved[name].to(self.device)
            del reference, solved
        self.install(values)
        # Cleanup retires whole structures, including their initially zero coefficients.
        for name, axis, units in retired:
            live = self.problem.extra["live"][name]
            units = units.to(live.device)
            if axis == 0:
                live[units] = False
            else:
                live[:, units] = False
        return cuts

