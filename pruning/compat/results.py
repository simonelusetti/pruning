"""Read historical and current experiments without changing saved artifacts."""
from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from forge import ExperimentStore, Selection, artifacts
from omegaconf import OmegaConf
from pruning.compat.configuration import plot_config, compatible, comparable

RENAMED = {"continuous": "singular", "discrete": "joint"}
RETIRED = {"joint_simple", "joint_simple_global"}
BASELINES = {"native", "berman", "sparsegpt", "wanda", "flap", "slicegpt", "llm_pruner"}
OURS = ("singular", "joint_submodular", "joint", "classic")


def result_payload(result):
    # Already-running legacy launchers require this terminal marker; Forge owns the actual run status.
    return {**result, **({"status": "complete"} if "termination_reason" in result else {})}


def load_result(run):
    result = json.loads((run.path / "result.json").read_text())
    profiles = artifacts([Selection(run.experiment, [run])], 'profiles/*.json')
    if profiles:
        profile = json.loads(max(profiles[0][1], key=lambda path: path.stat().st_mtime_ns).read_text())
        for row in result.get('curve', ()):
            if row.get('model_artifact') in profile['points']:
                row['inference'] = profile['points'][row['model_artifact']]
        if 'bare_inference' in profile:
            result['bare_inference'] = profile['bare_inference']
    if result.get("result_schema", 0) >= 9:
        result["status"] = {"done": "complete"}.get(run.status, run.status)
        if "stop_index" in result:
            endpoint = result["curve"][result["stop_index"]]
            result.update(accepted_endpoint=endpoint, summary=endpoint,
                          rejected_candidate=next((row for row in result["curve"] if row.get("admissible") is False), None))
    return result


def setting_of(config):
    """(directory name, title) of a run's setting: the pruned model and what it is evaluated on. Works sharing both
    share one plot, whatever their calibration."""
    benchmark = config.benchmark
    if benchmark.family not in {"opt", "llama"}:
        return benchmark.name, benchmark.get("setting", benchmark.name)
    native = config.branch.name == "native"
    dataset = benchmark.get("reporting_dataset", "wikitext2_test" if native else config.sampling.dataset).removesuffix("_test")
    model, context = benchmark.model.split("/")[-1], config.sampling.heldout_context
    return f"{model}_{dataset}_{context}", f"{model} · {dataset}, context {context}"



def settings(store: Path):
    """Every setting with a completed run: {directory name: title}."""
    database, found = ExperimentStore(store), {}
    for run in database.list_runs():
        if run.status == "done":
            found.setdefault(*setting_of(run.experiment.config))
    return found



def grid_generation(config, result):
    """The preceding 1/16 grid and current 1/8 grid, excluding exploratory configurations."""
    branch = config.branch
    if branch.name not in {"singular", "joint_submodular"} or "schedule" not in config:
        return None
    schedule = config.schedule
    substeps = branch.get("substeps", 1)
    expected = {"curvature": "kfac", "unit": "weight" if branch.name == "singular" else "both",
                "objective": "kl", "compensation": "full", "damage_reference": "model",
                "factor_backend": "memory", "substep_curvature": substeps > 1}
    if (substeps not in {1, 8, 16} or config.get("validation", False) or
            any(branch.get(key) != value for key, value in expected.items())):
        return None
    if schedule.mode == "single_step":
        if not any(math.isclose(schedule.target, target / 10) for target in range(1, 10)):
            return None
    elif (schedule.mode != "multi_step" or not math.isclose(schedule.target, .9) or
          not math.isclose(schedule.step_size, .1)):
        return None
    if branch.name == "joint_submodular" and branch.get("moduel_damage") not in {"sum", "constraint"}:
        return None
    if (substeps in {1, 8} and result.get("experiment_generation") in {"attention-constraints-v1", "constraint-resolution-v1"} and
            branch.scope == "global" and not branch.get("module_curvature", False) and
            branch.get("affine", True) and branch.get("embedding_head", False) and
            (branch.name == "singular" or result.get("bias_bookkeeping") == "folded-v1")):
        return "new"
    old_affine = not (branch.name == "singular" and config.benchmark.family == "opt")
    if (substeps in {1, 16} and branch.scope == "local" and branch.get("module_curvature", False) and
            branch.get("affine", True) == old_affine and not branch.get("embedding_head", False) and
            result.get("bias_bookkeeping") is None and
            (branch.name == "singular" or branch.get("moduel_damage") == "sum")):
        return "old"
    return None



def load_runs(store: Path, setting: str, *, include_running=False, generation=None):
    """Every method's curve in `setting` (a directory name from `setting_of`). A multi-step method draws its latest run. Single-step runs,
    the authors' programs included) merge into one curve per label: the latest run per target, the dense point from a
    target-0 row. A row without a damage is measured against that dense loss."""
    database = ExperimentStore(store)
    multi_step_runs, single_step_runs = {}, {}
    for run, _ in artifacts(database.all_selections(), "result.json"):
        try:
            if (setting_of(run.experiment.config)[0] != setting or
                    run.status not in ({"done", "running"} if include_running else {"done"})):
                continue
            cfg = plot_config(run.experiment.config)
            tuning = cfg.protocol.get("tuning", False)
            branch = cfg.branch
            schedule = cfg.get("schedule", {"mode": "single_step"})
            if branch.name == "joint_submodular" and branch.get("moduel_damage") not in {"sum", "constraint"}:
                continue
            result = load_result(run)
            if tuning and (run.status != "done" or not saved_curve(run.path, result, cfg)):
                continue
            if generation is not None and branch.name not in BASELINES and grid_generation(cfg, result) != generation:
                continue
            # Runs from before method labels were recorded predate the current methods and are not drawn.
            name = re.sub(r"^(continuous|discrete)", lambda match: RENAMED[match[1]], result.get("label") or "")
            name = display_label(name)
            if tuning:
                name = f"native_{branch.options.program} · validation-selected"
            if cfg.branch.name == "joint_submodular" and cfg.branch.get("unit") == "neuron":
                name = re.sub(r"^both(?= ·|$)", "structure", name)
            if not name or name.split(" · ")[0] in RETIRED or not result.get("curve"):
                continue
            if branch.name in OURS and branch.get("affine", True):
                name = name.replace(" · affine", "")
            if result.get("bias_bookkeeping") == "folded-v1":
                name += " · net folding gains"
            if result.get("resolution_implementation") == "original-coordinates-v1":
                name += " · original-coordinate resolution"
            if branch.name == "native":
                name += (f" · multi-step {100 * schedule['step_size']:g}% to {100 * schedule['target']:g}%"
                         if schedule.get("mode") == "multi_step" else " · single-step")
            elif branch.name in {"singular", "joint_submodular"} and branch.get("substeps", 1) == 1:
                name += " · 1 substep"
            if branch.name in OURS and run.experiment.config.benchmark.family in {"opt", "llama"}:
                sample = run.experiment.config.sampling
                name += f" · {sample.dataset} {sample.calibration_sequences}×{sample.context} calibration"
            if schedule.get("mode", "single_step") == "single_step":
                ignore = ("branch.options.l2", "branch.options.num_iterations") if tuning else ()
                config = comparable(run.experiment.config, resources=True, ignore=("schedule.target", *ignore))
                native_language = branch.name == "native" and cfg.benchmark.family in {"opt", "llama"}
                dense = result.get("bare_inference") if native_language else next(
                    (row["inference"] for row in result["curve"] if row.get("target_sparsity") == 0
                     and row.get("inference", {}).get("status") == "ok"), None)
                if dense is not None and dense.get("status") != "ok":
                    dense = None
                for row in result["curve"]:
                    row = {**row, '_run_path': str(run.path)}
                    if tuning:
                        row['_native_options'] = dict(branch.options)
                    if native_language:
                        row = {**row, "_native_language": True}
                    if dense is not None:
                        row = {**row, "_dense_inference": dense}
                    single_step_runs.setdefault(re.sub(r" · single-step target [0-9.]+%", " · single-step", name), []).append(
                        (run.launched_on, config, run, result, row))
            elif name not in multi_step_runs or run.launched_on > multi_step_runs[name][0].launched_on:
                multi_step_runs[name] = run, result
        except (OSError, ValueError, KeyError) as error:
            warnings.warn(f"Skipping unreadable result for {run.signature}: {error}")
    runs = dict(multi_step_runs)
    for name, entries in single_step_runs.items():
        # Only runs sharing the newest run's configuration (all but target and runtime) form its curve.
        newest = max(entries, key=lambda entry: entry[0])
        points = {}
        for launched, config, run, result, row in sorted(entries, key=lambda entry: entry[0]):
            if compatible(config, newest[1]):
                target = row.get("target_sparsity", 0)
                previous = points.get(target)
                # Reporting loss never participates in hyperparameter selection.
                if (not run.experiment.config.protocol.get("tuning", False) or previous is None or
                        row['validation_loss'] < previous[2]['validation_loss']):
                    points[target] = run, result, row
        runs[name] = newest[2], {**newest[3], "curve": [points[target][2] for target in sorted(points)]}
    for _, result in runs.values():
        dense = next((row for row in result["curve"] if row["removed_percent"] == 0 and "heldout_loss" in row), None)
        for row in result["curve"]:
            if "heldout_damage_percent" not in row and dense is not None and "heldout_loss" in row:
                row["heldout_damage_percent"] = 100 * (row["heldout_loss"] / dense["heldout_loss"] - 1)
    return dict(sorted(runs.items()))



def display_label(name):
    """Translate archived display text without rewriting experiment artifacts."""
    name = name.replace("curvature per round", "substep curvature").replace("curvature per substep", "substep curvature")
    name = re.sub(r"\b(\d+) rounds?\b", r"\1 substeps", name)
    name = re.sub(r"\b1 substeps\b", "1 substep", name)
    name = name.replace(" · replay", " · module curvature").replace(" · module substeps", " · module curvature")
    name = name.replace(" · module substep", " · module curvature")
    name = name.replace(" · progressive", " · multi-step").replace(" · one-shot", " · single-step")
    name = name.replace(" · additive costs", " · sum damage")
    name = re.sub(r"^singular(?= ·|$)", "weights", name)
    name = re.sub(r"^joint_submodular(?= ·|$)", "both", name)
    name = re.sub(r" · (weight|neuron|both|kfac)(?= ·|$)", "", name)
    return re.sub(r" · target (?=[0-9.]+%)", " · single-step target ", name)



def model_removed(row, result):
    if "model_removed_percent" in row:
        return row["model_removed_percent"]
    total = result.get("total_model_parameters")
    return row["removed_percent"] * result["parameter_denominator"] / total if total else None



def legend_settings(names, runs):
    """Only configuration fields that vary among this branch's curves in the current figure."""
    configurations = {}
    for name in names:
        run, result = runs[name]
        cfg = plot_config(run.experiment.config)
        branch, schedule = cfg.branch, cfg.get("schedule", {})
        ours = branch.name in OURS
        language = cfg.benchmark.family in {"opt", "llama"}
        mode = schedule.get("mode", "single_step")
        options = branch.get("options", {})
        substeps = branch.get("substeps", 1)
        fields = {
            "implementation": None if ours else "authors' code" if branch.name == "native" else "re-implementation",
            "scheme": options.get("scheme"),
            "score": options.get("score"),
            "scope": branch.get("scope"),
            "unit": branch.get("unit"),
            "biases": ("biases scored" if branch.get("affine", True) else "biases frozen") if ours else None,
            "curvature": branch.get("curvature"),
            "embedding_head": ("embedding/head on" if branch.get("embedding_head", False) else "embedding/head off")
                              if ours and language else None,
            "module_curvature": ("module curvature on" if branch.get("module_curvature", False) else "module curvature off")
                                if ours else None,
            "objective": branch.get("objective"),
            "compensation": f"compensation {branch.compensation}" if "compensation" in branch else None,
            "damage_reference": f"{branch.damage_reference} reference" if "damage_reference" in branch else None,
            "moduel_damage": f"{branch.moduel_damage} damage" if "moduel_damage" in branch else None,
            "constraint_patterns": f"{branch.constraint_patterns} constraints" if "constraint_patterns" in branch else None,
            'sharing': ('sharing ' + (', '.join(f'{key} {value}' for key, value in sorted(cfg.sharing.items())) or 'off')
                        if 'sharing' in cfg else 'legacy head sharing' if branch.get('moduel_damage') == 'constraint'
                        and branch.get('constraint_patterns') == 'attention' else 'sharing off') if branch.name == 'joint_submodular' else None,
            "substeps": f"{substeps} substep" + ("s" if substeps != 1 else "") if ours else None,
            "substep_curvature": ("substep curvature on" if branch.get("substep_curvature", False) else "substep curvature off")
                                 if ours else None,
            "factor_backend": branch.get("factor_backend"),
            "precision": branch.get("estimation", {}).get("dtype"),
            "update_pool": f"{options['update_pool']} updates" if "update_pool" in options else None,
            "update_penalty": f"update penalty {options['lambda_u']:g}" if "lambda_u" in options else None,
            "schedule": mode.replace("_", "-"),
            "step_size": f"step size {100 * schedule['step_size']:g}%" if mode == "multi_step" else None,
            "target": f"target {100 * schedule['target']:g}%" if mode == "multi_step" else None,
            "validation": "validation on" if cfg.get("validation", cfg.protocol.get("selection_check", False)) else "validation off",
            "protocol": cfg.protocol.get("mode", "default"),
            "folding": ("net folding gains" if result.get("bias_bookkeeping") == "folded-v1" else "legacy folding gains")
                       if branch.name == "joint_submodular" or branch.name == "singular" and branch.get("unit") != "weight" else None,
        }
        if ours and language:
            sample = cfg.sampling
            fields.update(calibration_dataset=f"{sample.dataset} calibration",
                          calibration_sequences=f"{sample.calibration_sequences} calibration sequences",
                          calibration_context=f"{sample.context} calibration context")
        if branch.name == "native" and options.get("program") in {"chita", "osscar"}:
            fields.update({f"native_{key}": f"{key.replace('_', ' ')}={value}" for key, value in options.items()
                           if key not in {"program", "allow_version_mismatch"}})
            if cfg.protocol.get("tuning", False):
                for key in ('l2', 'num_iterations'):
                    values = {row['_native_options'][key] for row in result['curve'] if row.get('target_sparsity', 0) > 0}
                    value = next(iter(values)) if len(values) == 1 else 'per target'
                    fields[f'native_{key}'] = f"{key.replace('_', ' ')}={value}"
            if options.get('program') == 'chita':
                fields['selection'] = 'validation-selected' if cfg.protocol.get('tuning', False) else 'untuned'
        configurations[name] = fields
    keys = dict.fromkeys(key for fields in configurations.values() for key in fields)
    varying = {key for key in keys if len({fields.get(key) for fields in configurations.values()
                                          if fields.get(key) is not None}) > 1}
    return {name: " · ".join(str(value) for key, value in fields.items() if key in varying and value is not None)
            for name, fields in configurations.items()}



def memory_basis(inference):
    if inference.get("memory_basis"):
        return inference["memory_basis"]
    if not inference["workload"]["device"].startswith("cuda"):
        return "cpu_storage"
    # Earlier CUDA points used logical storage instead of resident allocator block sizes.
    return "cuda_allocator" if inference.get("memory_convention", "").startswith("model/input footprint") else "cuda_storage"




def saved_curve(path, result, config):
    config = plot_config(config)
    if result.get("status") != "complete":
        return False
    if (config.branch.name == "joint_submodular" and config.branch.get("constraint_patterns") == "attention" and
            config.branch.get("moduel_damage") == "constraint" and
            result.get("constraint_implementation") not in {"fixed-realizations-v1", "composed-realizations-v1"}):
        return False
    if (config.branch.name == "joint_submodular" or
            config.branch.name == "singular" and config.branch.unit != "weight"):
        if result.get("bias_bookkeeping") != "folded-v1":
            return False
    curve = [row for row in result.get("curve", []) if "heldout_loss" in row]
    if not curve:
        return False
    if config.protocol.get("tuning", False) and any("validation_loss" not in row for row in curve):
        return False
    for row in curve:
        artifact = row.get("model_artifact")
        if not artifact or not (path / artifact).is_file() or (path / artifact).stat().st_size == 0:
            return False
    from pruning.runner import targets
    expected = set(round(value, 10) for value in targets(config.schedule))
    if config.branch.name != "native" or config.branch.options.program == "berman":
        expected.add(0.)
    return expected <= {round(row.get("target_sparsity", 0), 10) for row in curve}


