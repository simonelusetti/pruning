from __future__ import annotations

import contextlib
import math
from pathlib import Path
import random
import tempfile
import time

import torch
from omegaconf import OmegaConf
from pruning.state import PruningState
from pruning.paths import SCRATCH
from pruning.curvature.kfac import kronecker_factors, load_metric
from pruning.models.language import decoder_layers
from pruning.scoring import score, score_weights
from pruning.ranking import rank, rank_weights
from pruning.compensation import compensate
from pruning.canonicalization import canonicalize, count_removed
from pruning.models.structure import full
from pruning.candidates.structures import Assignment, solve_units
from pruning import constraints
from pruning.evaluation import loss_change
from pruning.profiling import measure_problem
from pruning.results import Recorder

SUPPORTED = {"mnist": {"pruning"}, "opt": {"pruning", "native"}, "llama": {"pruning", "native"}}


def label(branch, *, language=False):
    """Method name in plots, including internal-method settings."""
    if branch.name == "pruning":
        parts = [branch.candidates, branch.scope]
        if language and branch.embedding_head:
            parts += ["embedding/head"]
        parts += ["module curvature"] if branch.module_curvature else []
        if branch.candidates != "weights":
            parts += [f"{branch.moduel_damage} damage"]
        parts += [f"{branch.substeps} substeps"] if branch.get("substeps", 1) > 1 else []
        parts += ["substep curvature"] if branch.get("substep_curvature") else []
        return " · ".join(parts)
    return branch.get("label", branch.name)


def validate(cfg):
    family, method = cfg.benchmark.family, cfg.branch.name
    paper = cfg.protocol.get("mode") == "paper"
    schedule = cfg.schedule
    from pruning.compaction.compact import BACKENDS
    if cfg.compaction.backend not in BACKENDS:
        raise ValueError(f"Unknown compaction backend {cfg.compaction.backend}; available: {tuple(BACKENDS)}")
    if (not isinstance(cfg.profiling.enabled, bool) or not isinstance(cfg.compaction.structural, bool) or
            not isinstance(cfg.profiling.batch_size, int) or cfg.profiling.batch_size < 1 or
            not isinstance(cfg.profiling.warmup, int) or cfg.profiling.warmup < 0 or
            cfg.profiling.dtype not in {"float16", "bfloat16", "float32", "float64"}):
        raise ValueError("profiling needs a positive batch_size, nonnegative warmup and floating-point dtype")
    if any(value is not None and (not math.isfinite(value) or value < 0)
           for value in (cfg.profiling.rtol, cfg.profiling.atol)):
        raise ValueError("profiling rtol/atol must be finite and nonnegative, or null for dtype defaults")
    if (schedule.mode not in {"multi_step", "single_step"} or not 0 <= schedule.target <= 1 or
            not math.isfinite(schedule.target) or not 0 < schedule.step_size <= 1 or
            not isinstance(schedule.max_steps, int) or schedule.max_steps < 1):
        raise ValueError("schedule needs mode=multi_step|single_step, target in [0,1], positive step_size and max_steps")
    if not isinstance(cfg.validation, bool):
        raise ValueError("validation must be true or false")
    if paper and (method != "native" or cfg.validation):
        raise ValueError("protocol=paper needs a native branch and validation=false; use protocol=default for validation")
    if method == "native":
        from pruning.baselines.specs import SPECS
        if schedule.mode == "multi_step" and not SPECS[cfg.branch.options.program].get("multi_step", False):
            raise ValueError("This native launcher supports a single step from dense; use schedule=single_step")
    if not paper and (family not in SUPPORTED or method not in SUPPORTED[family]):
        raise ValueError(f"unsupported benchmark/method: {cfg.benchmark.name}/{method}")
    p, s = cfg.protocol, cfg.sampling
    if p.rho < 0 or p.n_sigma < 0:
        raise ValueError("invalid validation margin")
    if p.reporting_every < 0 or s.refresh not in {"fixed", "estimate"}:
        raise ValueError("invalid reporting cadence or calibration refresh (fixed or estimate)")
    if family in {"opt", "llama"} and cfg.branch.get("estimation", {}).get("n") is not None:
        raise ValueError("language curvature uses the whole calibration sample; size it with sampling.calibration_sequences")
    if min(s.calibration_sequences, s.b_sequences) < 1 or s.b_tokens < 0:
        raise ValueError("calibration counts must be positive and B token cap nonnegative")
    if min(s.context, s.b_context, s.selection_context, s.heldout_context) < 2:
        raise ValueError("sequence contexts must contain at least two tokens")
    if s.heldout_sequences < 2 or (cfg.validation and s.selection_sequences < 2):
        raise ValueError("reporting and enabled selection checks need at least two sequences")
    if min(s.evaluation_batch_size, s.b_batch_size, s.activation_batch_size) < 1:
        raise ValueError("evaluation, activation, and B batch sizes must be positive")


def validate_pruning(branch):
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


class Store:
    """Tensors kept in memory, or spilled to a scratch directory when a model's factors exceed memory."""
    def __init__(self, directory: Path | None = None):
        self.directory, self.items = directory, {}

    def __setitem__(self, key, value):
        if self.directory is None:
            self.items[key] = value
        else:
            path = self.items.get(key, self.directory / f"{len(self.items)}.pt")
            torch.save(value, path)
            self.items[key] = path

    def get(self, key, device):
        value = self.items[key]
        return value if self.directory is None else torch.load(value, map_location=device, weights_only=True)


class Pruner:
    def __init__(self, problem, branch, *, sampling, state_device=None, scratch=None):
        validate_pruning(branch)
        if branch.moduel_damage not in {"sum", "constraint"}:
            raise ValueError("moduel_damage must be sum or constraint")
        if branch.get("constraint_patterns", "basic") not in {"basic", "attention"}:
            raise ValueError("constraint_patterns is basic or attention")
        configuration = branch.get('sharing', {})
        if any(key not in {'parameter', 'row', 'column', 'matrix', 'neuron', 'head'} or scope not in {'local', 'global'}
               for key, scope in configuration.items()):
            raise ValueError('sharing keys are parameter, row, column, matrix, neuron or head; each value is local or global')
        if configuration and (branch.candidates == 'weights' or branch.moduel_damage != 'constraint'):
            raise ValueError('Sharing requires structural candidates and moduel_damage=constraint')
        if 'global' in configuration.values() and (branch.scope != 'global' or branch.module_curvature):
            raise ValueError('Global sharing pairs require scope=global and module_curvature=false')
        self.problem, self.branch, self.sampling = problem, branch, sampling
        self.scratch, self.curvature_estimates = scratch, 0
        self.dtype = getattr(torch, branch.estimation.dtype)
        self.canonicalization = branch.candidates != "weights"
        self.state = PruningState(problem.model, problem.affine_modules(), problem.canonical_groups(), problem.extra,
                                  device=state_device or problem.device, sharing=bool(branch.get('sharing')))
        self.units = solve_units(self.state.initial, self.state.groups, mode=branch.candidates, sharing=branch.get('sharing', {}))
        self.extended = self.canonicalization and branch.moduel_damage == "constraint" and branch.get("constraint_patterns", "basic") == "attention"
        if self.extended:
            problem.extra["attention_constraints"] = True

    def module_groups(self, units):
        """Solve units grouped by parent module in forward order, for module curvature or factor streaming."""
        if not hasattr(self.problem, "module_group"):
            return [[unit] for unit in units]
        groups = {}
        for unit in units:
            groups.setdefault(self.problem.module_group(unit[0][0]), []).append(unit)
        return [groups[key] for key in sorted(groups)]

    def required(self, target, names=None):
        """New removals needed to reach `target`: model-wide, or within the given unit's modules."""
        problem = self.problem
        if names is None:
            return max(0, math.ceil(target * problem.total) - (problem.total - problem.remaining()))
        return max(0, math.ceil(target * sum(self.state.initial[name].numel() for name in names)) - self.state.removed(names))

    def curvature_factors(self, names, estimation):
        """Damped K-FAC factors estimated on the current model."""
        problem, sampling = self.problem, self.sampling
        language = hasattr(problem, "b_sequences")
        if language and sampling.refresh == 'estimate':
            if self.curvature_estimates:
                problem.draw(self.curvature_estimates)
            self.curvature_estimates += 1
        x, _ = problem.fisher_data(estimation.n, estimation.seed)
        return kronecker_factors(
            problem.model, x, estimation, {name: self.state.modules[name] for name in names},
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
        root = Path(self.scratch or SCRATCH)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="factors-", dir=root) as directory:
            yield Store(Path(directory))

    def curvature_substep(self, units, store, estimation):
        """Curvature substep on an unchanged model; streaming estimates one parent module at a time."""
        groups = self.module_groups(units) if self.branch.factor_backend == "streaming" else [units]
        for group in groups:
            names = [name for names, _ in group for name in names]
            for name, factors in self.curvature_factors(names, estimation).items():
                store[name] = tuple(factor.to(self.state.device) for factor in factors)  # on the state device until used

    def step(self, target, progress):
        """Reach one step's target with model-wide or module-local curvature scheduling. Each substep scores, selects deletions,
        compensates and cleans up; curvature is refreshed between substeps when requested. A solve group receives
        an equal share of its remaining quota. Evaluation belongs to the outer step driver."""
        branch, problem, started, history, cuts = self.branch, self.problem, time.perf_counter(), [], 0
        before, substeps = problem.remaining(), branch.substeps
        with self.store() as store:
            for modules in self.module_groups(self.units) if branch.module_curvature else [self.units]:
                if branch.module_curvature:
                    store = Store()
                self.curvature_substep(modules, store, branch.estimation)
                groups = [modules] if branch.scope == "global" else [[unit] for unit in modules]
                for substep_index in range(substeps):
                    if substep_index and branch.substep_curvature:
                        self.curvature_substep(modules, store, branch.estimation)
                    for group in groups:
                        first = len(history)
                        remaining = self.required(target, None if branch.scope == "global" else group[0][0])
                        cuts += self.substep(group, store, math.ceil(remaining / (substeps - substep_index)), history)
                        for row in history[first:]:
                            row["substep"] = substep_index
                        progress(len(history), history, time.perf_counter() - started)
                # Overlapping candidates (a weight inside a chosen structure) can leave a group short; top it up.
                for group in groups:
                    remaining = self.required(target, None if branch.scope == "global" else group[0][0])
                    while remaining > 0:
                        first = len(history)
                        cuts += self.substep(group, store, remaining, history)
                        for row in history[first:]:
                            row["substep"] = substeps
                        left = self.required(target, None if branch.scope == "global" else group[0][0])
                        if left >= remaining:
                            break
                        remaining = left
                progress(len(history), history, time.perf_counter() - started)
        return {"module_updates": history, "new_removed": before - problem.remaining(), "neuron_cuts": cuts,
                "predicted_fisher_damage": sum(row["predicted_fisher_damage"] for row in history)}

    def substep(self, group, store, quota, history):
        if not group:
            return 0
        if self.branch.candidates == 'weights':
            for names, _ in group:
                scope = constraints.closure(names, self.state.extra.get('sharing', ()))
                score_weights(self.state.capture(scope, dtype=self.dtype), names, store, device=self.problem.device)
            for unit, chosen in rank_weights(group, store, quota, self.problem.device):
                parameters = self.state.capture(unit[0], dtype=self.dtype)
                selected = constraints.Resolution(parameters, (unit,), canonicalization=False)
                rows, cols = chosen.nonzero(as_tuple=True)
                assignment = Assignment(unit[0][0], 2, rows * chosen.shape[1] + cols,
                                        torch.zeros(len(rows), device=self.state.device))
                selected.accept(selected.propose((assignment,)))
                self.apply_selection(selected, store, history)
            return 0
        names = [name for names, _ in group for name in names]
        candidates = score(self.state.capture(names, dtype=self.dtype), group, store, device=self.problem.device,
                           mode=self.branch.candidates, damage=self.branch.moduel_damage,
                           sharing=self.branch.get('sharing', {}), extended=self.extended)
        selected = rank(candidates, quota, extended=self.extended)
        self.apply_selection(selected, store, history)
        return selected.cuts

    def apply_selection(self, selected, store, history):
        units = [(names, None) for names in dict.fromkeys(selected.units.values())]
        for connected in constraints.connected_units(units, selected.edges):
            names = tuple(name for unit, _ in connected for name in unit)
            if not selected.selected.intersection(names):
                continue
            before = self.state.removed(names)
            parameters = self.state.capture(names, dtype=self.dtype)
            reference = {name: parameters.values[name].to(self.problem.device) for name in names}
            target = {name: selected.target[name].to(reference[name]) for name in names}
            free = {name: ~selected.fixed[name].to(self.problem.device) for name in names}
            edges = [(a, b) for a, b in selected.edges if a.name in reference and b.name in reference]
            metric = load_metric(store, names, device=self.problem.device, live=parameters.live)
            options = self.branch.options
            solved, predicted = compensate(metric, reference, target, free, edges=edges,
                                            rtol=options.cg_rtol, iterations=options.cg_max_iterations, stop=options.cg_stop)
            values = {name: value.to(self.state.device) for name, value in solved.items()}
            effects = [effect for effect in selected.effects if set(effect.names) <= values.keys()]
            plan = canonicalize(values, selected.fans, selected.groups, effects=effects, extended=selected.extended)
            self.state.install(plan, edges=edges, fixed=selected.fixed)
            history.append({'module': ','.join(names), 'predicted_fisher_damage': predicted,
                            'net_removed': self.state.removed(names) - before})

    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        before = problem.remaining()
        if self.extended:
            chains, gated, attention = self.state.groups
            for group in attention:
                parameters = self.state.capture(group.names, dtype=self.dtype)
                values = {name: value.double() for name, value in parameters.values.items()}
                touched = set(values)
                for names in [names for names, _ in chains] + [item.names for item in gated + attention]:
                    if touched & set(names):
                        values.update({name: full(self.state.modules[name]).double().to(self.state.device)
                                       for name in names if name not in values})
                fans = {name: self.state.modules[name].in_features for name in values}
                self.state.install(canonicalize(values, fans, self.state.groups, extended=True))
        result = self.step(target, progress)
        result['new_removed'] = before - problem.remaining()
        result['shared_parameters'] = problem.extra.get('shared_parameters', 0)
        return result


def run_experiment(cfg, run):
    validate(cfg)
    if cfg.protocol.get("mode") == "paper":
        from pruning.baselines.native import run_paper
        return run_paper(cfg, run)
    torch.set_num_threads(cfg.runtime.threads)
    torch.manual_seed(cfg.benchmark.seed)
    random.seed(cfg.benchmark.seed)
    execution = (f"single-step target {100 * cfg.schedule.target:g}%" if cfg.schedule.mode == "single_step" else
                 f"multi-step {100 * cfg.schedule.step_size:g}% to {100 * cfg.schedule.target:g}%")
    branch_label = label(cfg.branch, language=cfg.benchmark.family in {"opt", "llama"})
    if cfg.branch.name == 'pruning' and cfg.branch.candidates != 'weights':
        sharing = cfg.get('sharing', {})
        branch_label += ' · sharing ' + (', '.join(f'{key} {value}' for key, value in sorted(sharing.items())) if sharing else 'off')
    metadata = {"benchmark": cfg.benchmark.name, "method": cfg.branch.name,
                "label": f"{branch_label} · {execution} · " + ("validated" if cfg.validation else "unchecked")}
    if cfg.branch.name == "native":
        from pruning.baselines.native import NativeMethod, NativeProblem
        problem = NativeProblem(cfg, run)
        recorder = Recorder(run, {**metadata, **problem.metadata})
        return run_path(problem, NativeMethod(), cfg, recorder)
    options = OmegaConf.merge(
        OmegaConf.to_container(cfg.benchmark.get("methods", {}).get(cfg.branch.name, OmegaConf.create({})), resolve=True),
        OmegaConf.to_container(cfg.branch.options, resolve=True))
    if cfg.benchmark.family in {"opt", "llama"}:
        from pruning.models.language import LanguageProblem
        if cfg.branch.embedding_head and cfg.branch.candidates == 'structure' and not any(
                key in cfg.get('sharing', {}) for key in ('parameter', 'row', 'column', 'matrix')):
            raise ValueError('embedding_head needs scalar candidates or parameter/row/column/matrix sharing; otherwise disable it')
        problem = LanguageProblem(cfg.benchmark, cfg.sampling, device=cfg.runtime.device,
                                  snapshot_device=cfg.runtime.get('snapshot_device'), validation=cfg.validation,
                                  modules=options.get('modules', 'all'),
                                  accounting_modules=options.get('accounting_modules', options.get('modules', 'all')),
                                  embedding_head=cfg.branch.embedding_head)
    else:
        from pruning.models.mnist import MnistProblem
        estimation = cfg.branch.get('estimation', {})
        problem = MnistProblem(cfg.benchmark, device=cfg.runtime.device,
                               likelihood=estimation.get('likelihood', 'auto'), variance=estimation.get('variance', 1.))
    branch = OmegaConf.merge(OmegaConf.to_container(cfg.branch, resolve=True),
                             {"options": options, 'sharing': cfg.get('sharing', {})})
    method = Pruner(problem, branch, sampling=cfg.sampling,
                    state_device=cfg.runtime.get('state_device'), scratch=cfg.runtime.scratch)
    metadata["experiment_generation"] = "constraint-resolution-v1"
    metadata['sharing_implementation'] = 'linear-equalities-v3'
    metadata['resolution_implementation'] = 'original-coordinates-v1'
    metadata['canonicalization_implementation'] = 'shared-effects-v1'
    if method.extended:
        metadata["constraint_implementation"] = "composed-realizations-v1"
    if method.canonicalization:
        metadata["bias_bookkeeping"] = "folded-v1"
    if cfg.benchmark.family in {"opt", "llama"}:
        metadata.update(pruning_modules=list(problem.names), accounting_modules=list(problem.accounting_names))
        if problem.vocabulary:
            metadata["vocabulary_curvature"] = {"approximation": "diagonal vocabulary; sum of role factors",
                                                "blocks": list(problem.vocabulary), "cross_use_terms": False}
    return run_path(problem, method, cfg, Recorder(run, metadata))


def targets(schedule):
    if schedule.mode == "single_step" or schedule.target == 0:
        return [schedule.target]
    count = min(math.ceil(schedule.target / schedule.step_size), schedule.max_steps)
    return [round(min(index * schedule.step_size, schedule.target), 10) for index in range(1, count + 1)]


def run_path(problem, method, cfg, recorder):
    """Prune fixed-shape state; evaluate compacted inference copies only at step boundaries."""
    protocol, schedule = cfg.protocol, cfg.schedule
    accepted_state = problem.snapshot()
    denominator, model_total = problem.total, problem.model_parameters()
    validation_reference = problem.losses("validation") if cfg.validation else None
    reporting_reference = problem.losses("reporting")
    dense = measure_problem(problem, cfg)

    def model_removed(remaining):
        return 100 * (denominator - remaining + problem.outside_removed()) / model_total

    def metrics():
        """Held-out classification metrics, for problems that define them."""
        return {f"heldout_{key}": value for key, value in problem.metrics("reporting").items()} if hasattr(problem, "metrics") else {}

    def canonical_removal(remaining):
        """Logical canonical removals; physical compaction is evaluated separately on an inference copy."""
        if getattr(method, "canonicalization", False) or not hasattr(problem, "affine_modules"):
            return {}
        return {"canonical_removed_percent": 100 * (denominator - remaining + count_removed(problem.affine_modules(), problem.canonical_groups())) / denominator}

    recorder.result.update(parameter_denominator=denominator, total_model_parameters=model_total,
                           selection={"enabled": cfg.validation, "rho": protocol.rho, "n_sigma": protocol.n_sigma,
                                      **(problem.split_metadata("validation") if cfg.validation else {})},
                           heldout=problem.split_metadata("reporting") | {
                               "reference_loss": float(reporting_reference.mean())})
    accepted = {"step": 0, "target_sparsity": 0., "removed_percent": 0., "frac_removed": 0.,
                "model_removed_percent": model_removed(denominator), "k_eff": problem.remaining(), **canonical_removal(denominator),
                "inference": dense,
                "accepted": True, "admissible": True if cfg.validation else None,
                "heldout_loss": float(reporting_reference.mean()), "heldout_damage_percent": 0.,
                "heldout_variance": float(reporting_reference.var()), **metrics(), "seconds": 0.}
    if cfg.validation:
        accepted.update(selection_loss=float(validation_reference.mean()), selection_damage_percent=0.)
    if protocol.save_model:
        recorder.checkpoint(problem, accepted)
    recorder.record(accepted)
    reason, solver_calls = "target_reached", 0
    for target in targets(schedule):
        if denominator - problem.remaining() >= math.ceil(target * denominator):
            continue
        if solver_calls >= schedule.max_steps:
            reason = "max_steps"
            break
        index = len(recorder.result["steps"])
        before = accepted_state
        try:
            with recorder.step(index, target) as active:
                active["starting_removed_percent"] = 100 * (denominator - problem.remaining()) / denominator
                started = time.perf_counter()
                remaining = problem.remaining()
                active["first_solver_call"] = active["last_solver_call"] = solver_calls
                active.update(problem.prepare(solver_calls))
                details = method.propose(problem, target, solver_calls, recorder.progress)
                solver_calls += 1
                stop = "candidate_exhaustion" if details is None else "no_progress" if problem.remaining() >= remaining else None
                if details is None:
                    problem.restore(before)
                    active["status"], reason = "no_candidates", stop
                    break
                pruning_seconds = time.perf_counter() - started
                measured = time.perf_counter()
                validation = loss_change(problem.losses("validation"), validation_reference) if cfg.validation else None
                selection_seconds = time.perf_counter() - measured
                measured = time.perf_counter()
                reporting = (loss_change(problem.losses("reporting"), reporting_reference)
                             if protocol.reporting_every and (index + 1) % protocol.reporting_every == 0 else None)
                passed = validation is None or validation["delta"] <= (
                    protocol.n_sigma * validation["se"] + protocol.rho * float(validation_reference.mean()))
                remaining = problem.remaining()
                row = {"step": index + 1, "target_sparsity": target,
                       "target_reached": denominator - remaining >= math.ceil(target * denominator),
                       "k_eff": remaining, "removed_percent": 100 * (denominator - remaining) / denominator,
                       "frac_removed": (denominator - remaining) / denominator,
                       "model_removed_percent": model_removed(remaining), **canonical_removal(remaining), "accepted": passed,
                       "admissible": passed if cfg.validation else None, "seconds": pruning_seconds,
                       "selection_seconds": selection_seconds, "heldout_seconds": time.perf_counter() - measured,
                       "total_seconds": time.perf_counter() - started,
                       **{key: value for key, value in details.items() if key != "module_updates"}}
                for prefix, statistics in (("heldout", reporting), ("selection", validation)):
                    if statistics is not None:
                        row.update({f"{prefix}_{key}": value for key, value in statistics.items()})
                if reporting is not None:
                    row.update(metrics())
                row["inference"] = measure_problem(problem, cfg)
                if protocol.save_model and reporting is not None:
                    recorder.checkpoint(problem, row)
                active.update(status="complete", **row)
                recorder.record(row)
                print(f"{recorder.result['method']} step {index + 1}: {row['removed_percent']:.3f}% removed", flush=True)
                if not passed:
                    problem.restore(before)
                    active["rolled_back"], reason = True, "loss_limit"
                    break
                accepted, accepted_state = row, problem.snapshot()
                if stop:
                    reason = stop
                    break
        except Exception:
            problem.restore(before)
            raise
    if reason == "target_reached" and denominator - problem.remaining() < math.ceil(schedule.target * denominator):
        reason = "max_steps" if solver_calls >= schedule.max_steps else "target_not_reached"
    if "heldout_loss" not in accepted:
        reporting = loss_change(problem.losses("reporting"), reporting_reference)
        accepted.update({f"heldout_{key}": value for key, value in reporting.items()})
        recorder.run.push_log({"heldout_loss": reporting["loss"],
                               "heldout_damage_percent": reporting["damage_percent"]}, step=accepted["step"])
    if protocol.save_model:
        if "model_artifact" not in accepted:
            recorder.checkpoint(problem, accepted)
        recorder.result["model_artifact"] = accepted["model_artifact"]
    return recorder.finish(reason, accepted)
