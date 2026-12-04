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
from pruning.nnprune.structures import neuron_structures, gated_structure, attention_structures
from pruning.nnprune import sharing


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

    def value(self, name, dtype=None):
        return full(self.modules[name]).to(dtype or getattr(torch, self.branch.estimation.dtype))

    def live(self, name):
        """Free coordinates; deleted entries stay fixed unless cleanup reuses a bias slot."""
        return self.problem.extra["live"][name].to(self.problem.device)

    def candidates(self, name):
        """Deletable coordinates: initially nonzero and still live, including biases."""
        mask = self.initial[name] & self.problem.extra["live"][name]
        return mask.to(self.problem.device)

    def units(self):
        if self.branch.candidates == "weights":
            return [((name,), None) for name in self.modules]
        units, used = [], set()
        for names, _ in self.chains:
            units.append((names, tuple(zip(names, names[1:]))))
            used.update(names)
        for group in self.gated + self.attention:
            units.append((group.names, group))
            used.update(group.names)
        units += ([((name,), None) for name in self.modules if name not in used]
                  if self.branch.candidates == "both" or self.branch.get('sharing') else [])
        if self.branch.get('sharing', {}).get('matrix') == 'local':
            merged = []
            for names, pattern in units:
                patterns = [pattern]
                while True:
                    parents = {name.rpartition('.')[0] for name in names}
                    matches = [index for index, (other, _) in enumerate(merged)
                               if parents & {name.rpartition('.')[0] for name in other}]
                    if not matches:
                        break
                    for index in reversed(matches):
                        other, previous = merged.pop(index)
                        names, patterns = (*other, *names), [*previous, *patterns]
                merged.append((names, patterns))
            units = merged
        return units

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
        if isinstance(pair, list):
            return [structure for pattern in pair for structure in self.structures(
                pattern, nested=nested, constrain_key_bias=constrain_key_bias)]
        parameters = {name: (module.weight, module.bias) for name, module in self.modules.items()}
        if isinstance(pair, GatedGroup):
            return [gated_structure(parameters, pair.names)]
        if isinstance(pair, AttentionGroup):
            return [structure for structure in attention_structures(
                parameters, pair.names, pair.heads, pair.rotary, nested=nested,
                constrain_key_bias=constrain_key_bias) if structure.conditions]
        activations = {name: activation for names, functions in self.chains for name, activation in zip(names, functions)}
        return [structure for left, right in pair or ()
                for structure in neuron_structures(parameters, left, right, activations[left])]

    def removed(self, names, values=None):
        """Initially nonzero coordinates that are zero now, or would be after installing `values`."""
        current = {name: full(self.modules[name]) for name in names}
        if values is not None:
            current = {name: value.double() for name, value in current.items()}
            current.update({name: value.double() for name, value in values.items()})
            if self.canonicalization:
                self.problem.canonicalize(current)
        edges = [(a, b) for a, b in self.problem.extra.get('sharing', ()) if a.name in current and b.name in current]
        return sharing.removed(current, self.initial, edges)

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
        edges = self.problem.extra.get('sharing', ())
        if edges:
            shared_names = {part.name for edge in edges for part in edge}
            parameters = {name: full(self.modules[name]).to(self.device) for name in shared_names}
            edges = self.problem.extra['sharing'] = sharing.retained(edges, parameters)
            self.problem.extra['shared_parameters'] = sharing.removed(parameters, self.initial, edges) - sharing.removed(
                parameters, self.initial)
        else:
            self.problem.extra['shared_parameters'] = 0
        if self.branch.get('sharing'):
            self.problem.model._pruning_sharing = {'edges': list(edges)}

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
        return kronecker_factors(
            problem.model, x, estimation, {name: self.modules[name] for name in names},
            b_inputs=torch.cat(problem.b_sequences).to(x.device) if language else None,
            max_b_tokens=(sampling.b_tokens or None) if language else None,
            a_batch_size=sampling.activation_batch_size if language else None,
            b_batch_size=sampling.b_batch_size if language else None,
            checkpoint=decoder_layers(problem.model) if language and sampling.b_checkpoint else ())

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
        connected = sharing.closure(names, self.problem.extra.get('sharing', ()))
        names = [name for name in self.modules if name in connected]
        return KFAC({name: tuple(factor.to(self.problem.device) for factor in store.get(name, self.problem.device)) for name in names},
                    inverses=inverses, live=None if unrestricted else {name: self.live(name) for name in names})

    def prepare_rewrite(self, names, rewrite, metric):
        reference = {name: self.value(name) for name in names}
        target, free = rewrite.condition.impose(reference, {name: self.live(name) for name in names})
        previous = [(a, b) for a, b in self.problem.extra.get('sharing', ()) if a.name in reference and b.name in reference]
        edges = (*previous, *rewrite.condition.edges)
        equalities = sharing.Equalities(edges, {name: value.shape for name, value in reference.items()}, self.problem.device) if edges else None
        options = self.branch.options
        solved = masked_cg(metric, reference, target, free, rtol=options.cg_rtol,
                            iterations=options.cg_max_iterations, stop=options.cg_stop, equalities=equalities)
        price = max(0., damage(metric, reference, solved))
        rewrite.apply(solved)
        self.problem.canonicalize(solved)
        gain = sharing.removed(solved, self.initial, edges) - sharing.removed(reference, self.initial, previous)
        return {"name": rewrite.name, "values": {name: value.cpu() for name, value in solved.items()},
                "gain": gain, "price": price, 'sharing': sharing.retained(edges, solved)}

    def apply_rewrite(self, unit, prepared, history):
        if prepared['sharing']:
            kept = [(a, b) for a, b in self.problem.extra.get('sharing', ()) if a.name not in unit[0] and b.name not in unit[0]]
            self.problem.extra['sharing'] = [*kept, *prepared['sharing']]
        self.cleanup_step(prepared["values"])
        # A basis change can restore old coordinate zeros; charge their net cost and retain the new representation.
        for name in unit[0]:
            self.problem.extra["live"][name] = full(self.modules[name]).ne(0).to(self.device) | ~self.initial[name]
        history.append({"module": ",".join(unit[0]), "constraint": prepared["name"],
                        "net_removed": prepared["gain"], "predicted_fisher_damage": prepared["price"]})
        return 1

    def parameter_costs(self, name, metric, value=None):
        value = self.value(name) if value is None else value
        costs = .5 * value.square() * (1 / metric.inverse_diagonal(name))
        edges = [(a, b) for a, b in self.problem.extra.get('sharing', ()) if a.name in metric.factors and b.name in metric.factors]
        if edges:
            values = {key: self.value(key) for key in metric.factors}
            all_costs = {key: costs if key == name else .5 * tensor.square() / metric.inverse_diagonal(key)
                         for key, tensor in values.items()}
            graph = sharing.Equalities(edges, {key: tensor.shape for key, tensor in values.items()}, self.problem.device)
            totals = graph.totals(graph.gather(all_costs))
            graph.install(all_costs, totals[graph.groups])
            costs = all_costs[name]
        return costs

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

    def compensate_and_cleanup(self, unit, chunks, chosen, structures, metric, history, *, new_sharing=()):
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
        pending = set(names)
        while pending:
            name = next(name for name in names if name in pending)
            connected = sharing.closure((name,), self.problem.extra.get('sharing', ()))
            pending.difference_update(connected)
            # A structural cut also constrains initially zero coefficients that compensation may have made nonzero.
            selected = {key: deleted[key] & self.live(key) for key in connected if key in deleted}
            if not any(mask.any() for mask in selected.values()) and not any(a.name in connected or b.name in connected
                                                                            for a, b in new_sharing):
                continue
            reference = {key: self.value(key) for key in self.modules if key in connected}
            selected = {key: selected.get(key, torch.zeros_like(value, dtype=torch.bool)) for key, value in reference.items()}
            free = {key: self.live(key) & ~selected[key] & ~frozen.get(key, torch.zeros_like(mask))
                    for key, mask in selected.items()}
            edges = [(a, b) for a, b in self.problem.extra.get('sharing', ()) if a.name in reference and b.name in reference]
            equalities = sharing.Equalities(edges, {key: value.shape for key, value in reference.items()}, self.problem.device) if edges else None
            if equalities is not None:
                cleanup_only = {key: frozen.get(key, torch.zeros_like(mask)) & ~mask for key, mask in selected.items()}
                edges = equalities.without(cleanup_only)
                untouched = [(a, b) for a, b in self.problem.extra['sharing'] if a.name not in reference and b.name not in reference]
                self.problem.extra['sharing'] = [*untouched, *edges]
                equalities = sharing.Equalities(edges, {key: value.shape for key, value in reference.items()}, self.problem.device) if edges else None
            solved = masked_cg(metric, reference, {key: value.masked_fill(selected[key], 0.) for key, value in reference.items()},
                                free, rtol=options.cg_rtol, iterations=options.cg_max_iterations,
                                stop=options.cg_stop, equalities=equalities)
            history.append({"module": ','.join(reference), "deleted": sum(int(mask.sum()) for mask in selected.values()),
                            "predicted_fisher_damage": damage(metric, reference, solved)})
            values.update({key: value.to(self.device) for key, value in solved.items()})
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

