"""K-FAC curvature, candidate costs, compensation, cleanup and scheduling."""
from __future__ import annotations

import contextlib
import math
import tempfile
import time
from pathlib import Path
import torch
from pruning.nnprune.kronecker import KFAC, damage, kronecker_factors, masked_cg
from pruning.nnprune.network import parameter_name
from pruning.nnprune.canonicalize.attention import AttentionGroup
from pruning.nnprune.canonicalize.gated import GatedGroup
from pruning.models.base import full
from pruning.nnprune.streaming import Store
from pruning.paths import SCRATCH
from pruning.models.opt import decoder_layers
from pruning.nnprune.vocabulary import VocabularyModule
from pruning.nnprune.structures import neuron_structures, gated_structure, attention_structures


def validate(branch):
    if branch.scope not in {"local", "global"} or branch.candidates not in {"weights", "both", "structure"}:
        raise ValueError("scope must be local or global; candidates must be weights, both or structure")
    if branch.module_curvature and branch.scope != "local":
        raise ValueError("module_curvature requires scope=local")
    if branch.factor_backend not in {"memory", "streaming"}:
        raise ValueError("factor_backend must be memory or streaming")
    if branch.factor_backend == "streaming" and branch.module_curvature:
        raise ValueError("module_curvature already holds one module's factors at a time")
    if not isinstance(branch.substeps, int) or branch.substeps < 1 or not isinstance(branch.substep_curvature, bool):
        raise ValueError("substeps must be positive and substep_curvature boolean")
    if branch.substep_curvature and branch.substeps < 2:
        raise ValueError("substep_curvature requires substeps > 1")
    if not isinstance(branch.embedding_head, bool):
        raise ValueError("embedding_head must be boolean")


def conditioned(a, fan):
    """Second moments of a row's first `fan` inputs with the rest of the row (its bias) left free to compensate: the
    Schur complement, which is the inverse of that block of the inverse."""
    if fan == a.shape[0]:
        return a
    return a[:fan, :fan] - a[:fan, fan:] @ torch.linalg.solve(a[fan:, fan:], a[fan:, :fan])


def blocks(matrix, index):
    """Inverse of matrix[index_u, index_u] for every unit. Restricted inverses hold dead coordinates as
    zero rows and columns, so the inverse of the live part (dead diagonal set to one, then zeroed) is the pseudo-inverse."""
    index = index.to(matrix.device)
    block = matrix[index[:, :, None], index[:, None, :]]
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


@torch.no_grad()
def write(module, values):
    module.weight.copy_(values[:, :module.in_features].to(module.weight))
    if module.bias is not None:
        module.bias.copy_(values[:, -1].to(module.bias))


class Coefficients:
    """Fixed-shape pruning state: constraints, compensation, canonicalization and logical removal masks.

    Structural candidate modes canonicalize every install; weights-only mode reports extra canonical removals
    separately. Neither path removes modules or resizes tensors.
    """
    def __init__(self, problem, branch, *, canonicalization):
        self.problem, self.branch, self.canonicalization = problem, branch, canonicalization
        model, extra = problem.model, problem.extra
        model.eval()
        self.modules = problem.affine_modules()
        self.device = problem.cfg.runtime.get("state_device", problem.device)
        self.initial = {name: full(module).ne(0).to(self.device) for name, module in self.modules.items()}
        extra["live"] = {name: torch.ones_like(mask) for name, mask in self.initial.items()}
        self.chains, self.gated, self.attention = problem.canonical_groups()
        self.account()

    def width(self, name):
        module = self.modules[name]
        return module.in_features + int(module.bias is not None)

    def value(self, name, dtype=None):
        return full(self.modules[name])[:, :self.width(name)].to(dtype or getattr(torch, self.branch.estimation.dtype))

    def live(self, name):
        """Free coordinates; deleted entries stay fixed unless cleanup reuses a bias slot."""
        return self.problem.extra["live"][name][:, :self.width(name)].to(self.problem.device)

    def candidates(self, name):
        """Deletable coordinates: initially nonzero and still live, including biases."""
        mask = self.initial[name] & self.problem.extra["live"][name]
        return mask[:, :self.width(name)].to(self.problem.device)

    def units(self):
        if self.branch.candidates == "weights":
            return [((name,), None) for name in self.modules]
        units, used = [], set()
        for names, _ in self.chains:
            edges = tuple((left, right, self.modules[left].in_features) for left, right in zip(names, names[1:]))
            units.append((names, edges[0] if len(edges) == 1 else edges))
            used.update(names)
        for group in self.gated + self.attention:
            units.append((group.names, group))
            used.update(group.names)
        return units + ([((name,), None) for name in self.modules if name not in used] if self.branch.candidates == "both" else [])

    def module_groups(self, units):
        """Solve units grouped by parent module in forward order, for module curvature or factor streaming."""
        if not hasattr(self.problem, "module_group"):
            return [[unit] for unit in units]
        groups = {}
        for unit in units:
            groups.setdefault(self.problem.module_group(unit[0][0]), []).append(unit)
        return [groups[key] for key in sorted(groups)]

    def structures(self, pair, *, nested=False, constrain_key_bias=True):
        """Canonicalization effects and their sufficient conditions, shared with automatic cleanup."""
        parameters = {name: (module.weight, module.bias) for name, module in self.modules.items()}
        if isinstance(pair, GatedGroup):
            return [gated_structure(parameters, pair.names)]
        if isinstance(pair, AttentionGroup):
            return [structure for structure in attention_structures(
                parameters, pair.names, pair.heads, pair.rotary, nested=nested,
                constrain_key_bias=constrain_key_bias) if structure.conditions]
        edges = [pair] if pair is not None and not isinstance(pair[0], tuple) else list(pair or ())
        activations = {name: activation for names, functions in self.chains for name, activation in zip(names, functions)}
        return [structure for left, right, _ in edges
                for structure in neuron_structures(parameters, left, right, activations[left])]

    def removed(self, names, values=None):
        """Initially nonzero coordinates that are zero now, or would be after installing `values`."""
        current = {name: full(self.modules[name]) for name in names}
        if values is not None:
            current = {name: value.double() for name, value in current.items()}
            current.update({name: value.double() for name, value in values.items()})
            if self.canonicalization:
                self.problem.canonicalize(current)
        return sum(int((self.initial[name] & current[name].eq(0).to(self.device)).sum()) for name in names)

    def size(self, names):
        return sum(self.initial[name].numel() for name in names)

    @torch.no_grad()
    def cleanup_step(self, values):
        """Install values, canonicalize at fixed shapes when enabled, and update logical deletion masks."""
        # Cleanup runs on the state device, so a large model's solved matrices need not stay on the GPU.
        full_values = {name: value.double().to(self.device) for name, value in values.items()}
        if self.canonicalization:
            touched = set(full_values)
            for names in [names for names, _ in self.chains] + [group.names for group in self.gated + self.attention]:
                if touched & set(names):
                    full_values.update({name: full(self.modules[name]).double().to(self.device) for name in names if name not in full_values})
            self.problem.canonicalize(full_values)
        for name, value in full_values.items():
            write(self.modules[name], value)
            self.problem.extra["live"][name] &= ~(value.eq(0).to(self.device) & self.initial[name])
            if self.modules[name].bias is not None:
                # Folding can reuse a previously deleted bias slot; it is retained and scoreable again.
                self.problem.extra["live"][name][:, -1] |= self.modules[name].bias.detach().ne(0).to(self.device)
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

    def curvature_factors(self, names, estimation):
        """Damped K-FAC factors estimated on the current model."""
        problem, sampling = self.problem, self.problem.cfg.sampling
        language = hasattr(problem, "b_sequences")
        x, _ = problem.fisher_data(estimation.n, estimation.seed)
        factors = kronecker_factors(
            problem.model, x, estimation, {name: self.modules[name] for name in names},
            b_inputs=torch.cat(problem.b_sequences).to(x.device) if language else None,
            max_b_tokens=(sampling.b_tokens or None) if language else None,
            a_batch_size=sampling.activation_batch_size if language else None,
            b_batch_size=sampling.b_batch_size if language else None,
            checkpoint=decoder_layers(problem.model) if language and sampling.b_checkpoint else ())
        return {name: values if isinstance(self.modules[name], VocabularyModule) else
                (values[0][:self.width(name), :self.width(name)], values[1]) for name, values in factors.items()}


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

    def curvature_substep(self, units, store, estimation):
        """Curvature substep on an unchanged model; streaming estimates one parent module at a time."""
        groups = self.module_groups(units) if self.branch.factor_backend == "streaming" else [units]
        for group in groups:
            names = [name for names, _ in group for name in names]
            for name, factors in self.curvature_factors(names, estimation).items():
                store[name] = tuple(factor.to(self.device) for factor in factors)  # on the state device until used

    @contextlib.contextmanager
    def estimates(self, units, estimation):
        """With module curvature, estimate each parent module when reached; otherwise estimate all before deletion."""
        if self.branch.module_curvature:
            def module_curvature():
                for module_group in self.module_groups(units):
                    store = Store()
                    self.curvature_substep(module_group, store, estimation)
                    yield module_group, store
            yield module_curvature()
        else:
            with self.store() as store:
                self.curvature_substep(units, store, estimation)
                yield [(units, store)]

    def step(self, target, substep, progress):
        """Reach one step's target with model-wide or module-local curvature scheduling. Each substep scores, selects deletions,
        compensates and cleans up; curvature is refreshed between substeps when requested. A solve group receives
        an equal share of its remaining quota. Evaluation belongs to the outer step driver."""
        branch, problem, started, history, cuts = self.branch, self.problem, time.perf_counter(), [], 0
        before, substeps = problem.remaining(), branch.substeps
        with self.estimates(self.units(), branch.estimation) as module_groups:
            for modules, store in module_groups:
                groups = [modules] if branch.scope == "global" else [[unit] for unit in modules]
                for substep_index in range(substeps):
                    if substep_index and branch.substep_curvature:
                        self.curvature_substep(modules, store, branch.estimation)
                    for group in groups:
                        first = len(history)
                        remaining = self.required(target, None if branch.scope == "global" else group[0][0])
                        cuts += substep(group, store, math.ceil(remaining / (substeps - substep_index)), history)
                        for row in history[first:]:
                            row["substep"] = substep_index
                        progress(len(history), history, time.perf_counter() - started)
                # Overlapping candidates (a weight inside a chosen structure) can leave a group short; top it up.
                for group in groups:
                    remaining = self.required(target, None if branch.scope == "global" else group[0][0])
                    while remaining > 0:
                        first = len(history)
                        cuts += substep(group, store, remaining, history)
                        for row in history[first:]:
                            row["substep"] = substeps
                        left = self.required(target, None if branch.scope == "global" else group[0][0])
                        if left >= remaining:
                            break
                        remaining = left
                progress(len(history), history, time.perf_counter() - started)
        return {"module_updates": history, "new_removed": before - problem.remaining(), "neuron_cuts": cuts,
                "predicted_fisher_damage": sum(row["predicted_fisher_damage"] for row in history)}

    def metric(self, store, names, *, inverses, unrestricted=False):
        return KFAC({name: tuple(factor.to(self.problem.device) for factor in store.get(name, self.problem.device)) for name in names},
                    inverses=inverses, live=None if unrestricted else {name: self.live(name) for name in names})

    def prepare_rewrite(self, names, rewrite, metric):
        reference = {name: self.value(name) for name in names}
        target, free = rewrite.condition.impose(reference, {name: self.live(name) for name in names})
        options = self.branch.options
        solved = masked_cg(metric, reference, target, free, rtol=options.cg_rtol,
                            iterations=options.cg_max_iterations, strict=True, stop=options.cg_stop)[0]
        price = max(0., damage(metric, reference, solved))
        rewrite.apply(solved)
        self.problem.canonicalize(solved)
        gain = sum(int((self.initial[name].to(value.device) & value.eq(0)).sum()) -
                   int((self.initial[name].to(value.device) & reference[name].eq(0)).sum())
                   for name, value in solved.items())
        return {"name": rewrite.name, "values": {name: value.cpu() for name, value in solved.items()},
                "gain": gain, "price": price}

    def apply_rewrite(self, unit, prepared, history):
        self.cleanup_step(prepared["values"])
        # A basis change can restore old coordinate zeros; charge their net cost and retain the new representation.
        for name in unit[0]:
            self.problem.extra["live"][name] = full(self.modules[name]).ne(0).to(self.device) | ~self.initial[name]
        history.append({"module": ",".join(unit[0]), "constraint": prepared["name"],
                        "net_removed": prepared["gain"], "predicted_fisher_damage": prepared["price"]})
        return 1

    def parameter_costs(self, name, metric, value=None):
        value = self.value(name) if value is None else value
        return .5 * value.square() * (1 / metric.inverse_diagonal(name))

    def constraint_costs(self, constraint, metric):
        """Joint zero-cut damage; cleanup-only parameters are not constrained or charged."""
        value, (a, b) = self.value(constraint.name), metric.factors[constraint.name]
        if constraint.axis == 0:
            fan = value.shape[1] if constraint.fan is None else constraint.fan
            rows = value[:, :fan]
            moments = conditioned(a, fan)
            weights = blocks(metric.inverses[constraint.name][1], constraint.index)
            return structure_costs(rows @ moments, rows, weights, constraint)
        weights = blocks(metric.inverses[constraint.name][0], constraint.index)
        return structure_costs(b @ value, value, weights, constraint)

    def compensate_and_cleanup(self, unit, chunks, chosen, structures, metric, history):
        """Compensation substep and cleanup step for one solve unit's selected deletion set. Return the number of
        structural cuts. The rest of a cut structure is frozen (cleanup removes it, so it
        does not compensate); a row cut keeps its bias free, the constant cleanup then folds."""
        names = unit[0]
        deleted = {name: torch.zeros_like(self.candidates(name)) for name in names}
        frozen = {name: torch.zeros_like(mask) for name, mask in deleted.items()}
        cuts, retired = 0, []
        for chunk, picked in zip(chunks, chosen):
            if "name" in chunk:
                deleted[chunk["name"]] |= picked.to(deleted[chunk["name"]].device)
                continue
            alternatives = chunk["alternatives"]
            cuts += int(picked.sum())
            for part in structures[alternatives[0][0]].parts:
                units = part.index[picked.cpu()].flatten()
                retired.append((part.name, part.axis, units))
                if part.axis == 0:
                    frozen[part.name][units] = True
                else:
                    frozen[part.name][:, units] = True
            for index, (structure, condition) in enumerate(alternatives):
                members = (picked & chunk["condition"].eq(index)).nonzero().flatten()
                structures[structure].conditions[condition].impose(deleted, frozen, members)
        values, options = {}, self.branch.options
        for name in names:
            # A structural cut also constrains initially zero coefficients that compensation may have made nonzero.
            mask = deleted[name] & self.live(name)
            if not mask.any():
                continue
            reference = {name: self.value(name)}
            solved = masked_cg(metric, reference, {name: reference[name].masked_fill(mask, 0.)},
                                {name: self.live(name) & ~mask & ~frozen[name]}, rtol=options.cg_rtol,
                                iterations=options.cg_max_iterations, strict=True, stop=options.cg_stop)[0]
            history.append({"module": name, "deleted": int(mask.sum()),
                            "predicted_fisher_damage": damage(metric, reference, solved)})
            values[name] = solved[name].to(self.device)
            del reference, solved
        self.cleanup_step(values)
        # Cleanup retires whole structures, including their initially zero coefficients.
        for name, axis, units in retired:
            live = self.problem.extra["live"][name]
            units = units.to(live.device)
            if axis == 0:
                live[units] = False
            else:
                live[:, units] = False
        return cuts

