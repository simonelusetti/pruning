"""One comparison per setting (the pruned model and its evaluation), built only from saved Forge results."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
import tempfile
import textwrap
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from forge import ExperimentStore
from omegaconf import OmegaConf
from pruning.configuration import canonical_config


# Labels recorded before the branches were renamed.
RENAMED = {"continuous": "singular", "discrete": "joint"}
# Removed branches whose saved runs stay on disk but are no longer drawn.
RETIRED = {"joint_simple", "joint_simple_global"}
BASELINES = {"native", "berman", "sparsegpt", "wanda", "flap", "slicegpt", "llm_pruner"}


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
    for meta in database.xps_dir.glob("*/*/meta.json"):
        try:
            run = database.load_run(*meta.relative_to(database.xps_dir).parts[:2])
            if run.status == "done":
                found.setdefault(*setting_of(run.experiment.config))
        except (OSError, ValueError, KeyError) as error:
            warnings.warn(f"Skipping unreadable Forge run {meta.parent}: {error}")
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
    if (substeps in {1, 8} and result.get("experiment_generation") == "attention-constraints-v1" and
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
    for artifact in sorted(database.xps_dir.glob("*/*/result.json")):
        try:
            run = database.load_run(*artifact.relative_to(database.xps_dir).parts[:2])
            if (setting_of(run.experiment.config)[0] != setting or
                    run.status not in ({"done", "running"} if include_running else {"done"})):
                continue
            cfg = canonical_config(run.experiment.config)
            branch = cfg.branch
            schedule = cfg.get("schedule", {"mode": "single_step"})
            if branch.name == "joint_submodular" and branch.get("moduel_damage") not in {"sum", "constraint"}:
                continue
            result = json.loads(artifact.read_text())
            if generation is not None and branch.name not in BASELINES and grid_generation(cfg, result) != generation:
                continue
            # Runs from before method labels were recorded predate the current methods and are not drawn.
            name = re.sub(r"^(continuous|discrete)", lambda match: RENAMED[match[1]], result.get("label") or "")
            name = display_label(name)
            if not name or name.split(" · ")[0] in RETIRED or not result.get("curve"):
                continue
            if branch.name in OURS and branch.get("affine", True):
                name = name.replace(" · affine", "")
            if result.get("bias_bookkeeping") == "folded-v1":
                name += " · net folding gains"
            if branch.name == "native":
                name += (f" · multi-step {100 * schedule['step_size']:g}% to {100 * schedule['target']:g}%"
                         if schedule.get("mode") == "multi_step" else " · single-step")
            elif branch.name in {"singular", "joint_submodular"} and branch.get("substeps", 1) == 1:
                name += " · 1 substep"
            if branch.name in OURS and run.experiment.config.benchmark.family in {"opt", "llama"}:
                sample = run.experiment.config.sampling
                name += f" · {sample.dataset} {sample.calibration_sequences}×{sample.context} calibration"
            if schedule.get("mode", "single_step") == "single_step":
                config = OmegaConf.to_container(cfg, resolve=True)
                config.pop("runtime", None), config.pop("forge", None), config.get("schedule", {}).pop("target", None)
                config.get("protocol", {}).pop("save_model", None)
                config["branch"].setdefault("affine", True)
                config["branch"].setdefault("embedding_head", False)
                if config.get("branch", {}).get("name") == "native":
                    config.pop("sampling", None)  # the authors' programs use their own published calibration
                native_language = branch.name == "native" and branch.options.program != "berman"
                dense = result.get("bare_inference") if native_language else next(
                    (row["inference"] for row in result["curve"] if row.get("target_sparsity") == 0
                     and row.get("inference", {}).get("status") == "ok"), None)
                if dense is not None and dense.get("status") != "ok":
                    dense = None
                for row in result["curve"]:
                    if native_language:
                        row = {**row, "_native_language": True}
                    if dense is not None:
                        row = {**row, "_dense_inference": dense}
                    single_step_runs.setdefault(re.sub(r" · single-step target [0-9.]+%", " · single-step", name), []).append(
                        (run.launched_on, config, run, result, row))
            elif name not in multi_step_runs or run.launched_on > multi_step_runs[name][0].launched_on:
                multi_step_runs[name] = run, result
        except (OSError, ValueError, KeyError) as error:
            warnings.warn(f"Skipping unreadable Forge artifact {artifact}: {error}")
    runs = dict(multi_step_runs)
    for name, entries in single_step_runs.items():
        # Only runs sharing the newest run's configuration (all but target and runtime) form its curve.
        newest = max(entries, key=lambda entry: entry[0])
        points = {}
        for launched, config, run, result, row in sorted(entries, key=lambda entry: entry[0]):
            if compatible(config, newest[1]):
                points[row.get("target_sparsity", 0)] = run, result, row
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
    return re.sub(r" · target (?=[0-9.]+%)", " · single-step target ", name)


def compatible(first, second):
    """Equal on every setting both configurations define; settings added since one of them was run are ignored."""
    if isinstance(first, dict) and isinstance(second, dict):
        return all(compatible(first[key], second[key]) for key in first.keys() & second.keys())
    return first == second


def model_removed(row, result):
    if "model_removed_percent" in row:
        return row["model_removed_percent"]
    total = result.get("total_model_parameters")
    return row["removed_percent"] * result["parameter_denominator"] / total if total else None


FAMILIES = ("singular", "joint_submodular", "joint", "classic", "sparsegpt", "wanda", "flap", "berman",
            "slicegpt", "llm_pruner", "reference")
VARIANTS = {"cold": ["#0072b2", "#6656b7", "#009aa6", "#47a5db", "#293f75", "#7a8cda", "#006b65", "#5b7790"],
            "warm": ["#d55e00", "#b22222", "#c58d00", "#ee8646", "#86502d", "#de5a42", "#a65b00", "#bc704a"],
            "neutral": ["#111111", "#737373", "#454545", "#999999"]}
OURS = ("singular", "joint_submodular", "joint", "classic")
DEFAULTS = {"singular": "global · both · kfac",
            "joint_submodular": "global · both · kfac",
            "joint": "global · both · fisher"}


def family(name):
    head = name.split(" · ")[0].removeprefix("native_")
    return next((key for key in FAMILIES if head == key or head.startswith(key + "_")), head)


def setting(name):
    """What distinguishes a method inside its branch."""
    if name.startswith("native_"):
        rest = name.partition(" · ")[2].removeprefix("paper").strip(" ·")
        return "authors' code" + (f" · {rest}" if rest else "")
    rest = name.removeprefix(family(name)).lstrip(" ·_")
    if not rest:
        return "default" if family(name) in OURS else "re-implementation"
    return f"{rest} (default)" if DEFAULTS.get(family(name)) == rest else rest


def legend_settings(names, runs):
    """Only configuration fields that vary among this branch's curves in the current figure."""
    configurations = {}
    for name in names:
        run, result = runs[name]
        cfg = canonical_config(run.experiment.config)
        branch, schedule = cfg.branch, cfg.get("schedule", {})
        ours = family(name) in OURS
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
        configurations[name] = fields
    keys = dict.fromkeys(key for fields in configurations.values() for key in fields)
    varying = {key for key in keys if len({fields.get(key) for fields in configurations.values()
                                          if fields.get(key) is not None}) > 1}
    return {name: " · ".join(str(value) for key, value in fields.items() if key in varying and value is not None)
            for name, fields in configurations.items()}


def ordered(names):
    """Branches in palette order; within a branch the default comes first."""
    return sorted(names, key=lambda name: (list(FAMILIES).index(family(name)) if family(name) in FAMILIES else len(FAMILIES),
                                           not setting(name).endswith(("default", "(default)", "re-implementation")), name))


def styles(names):
    """Singular stays cold, other internal branches warm, and baselines neutral across all plots."""
    groups, colors = {}, {}
    for name in ordered(names):
        branch = family(name)
        group = "cold" if branch == "singular" else "warm" if branch in OURS else "neutral"
        groups.setdefault(group, []).append(name)
    for group, members in groups.items():
        palette = VARIANTS[group]
        if len(members) > len(palette):
            cmap = matplotlib.colors.LinearSegmentedColormap.from_list(group, palette)
            palette = [matplotlib.colors.to_hex(cmap(index / (len(members) - 1))) for index in range(len(members))]
        colors.update(zip(members, palette))
    return colors


def memory_basis(inference):
    if inference.get("memory_basis"):
        return inference["memory_basis"]
    if not inference["workload"]["device"].startswith("cuda"):
        return "cpu_storage"
    # Earlier CUDA points used logical storage instead of resident allocator block sizes.
    return "cuda_allocator" if inference.get("memory_convention", "").startswith("model/input footprint") else "cuda_storage"


def plot(runs, output: Path, title: str, metric="removed"):
    """Loss against removed parameters or measured resources of the executable inference representation."""
    if not runs:
        return False
    resource = "peak_memory_bytes" if metric == "memory" else "matrix_flops"

    def resource_signature(inference):
        keys = ("workload", "torch_version", "implementation", "backend", "structural", "attention_backend")
        values = {key: inference.get(key) for key in keys}
        if metric == "memory":
            values["memory_basis"] = memory_basis(inference)
        return json.dumps(values, sort_keys=True)

    references = {}
    for _, result in runs.values():
        dense = [row["inference"] for row in result["curve"] if row.get("target_sparsity") == 0
                 and not row.get("_native_language")
                 and row.get("inference", {}).get("status") == "ok"]
        dense += [row["_dense_inference"] for row in result["curve"] if "_dense_inference" in row]
        dense += [result.get("inference", {}).get("dense", {})]
        references[id(result)] = {resource_signature(value): value[resource] for value in dense
                                  if value.get("status") == "ok" and value.get(resource, 0) > 0}
    shared = {key: value for dense in references.values() for key, value in dense.items()}

    def coordinate(row, result):
        if metric == "removed":
            return model_removed(row, result)
        inference = row.get("inference", {})
        if inference.get("status") != "ok":
            return None
        key = resource_signature(inference)
        reference = references[id(result)].get(key, shared.get(key))
        dense = row.get("_dense_inference", {})
        if dense.get(resource, 0) > 0 and resource_signature(dense) == key:
            reference = dense[resource]
        return 100 * (1 - inference[resource] / reference) if reference is not None else None

    figure, axis = plt.subplots(figsize=(13, 8))
    colors, margins, series = styles(runs), set(), []
    allocator_available = metric == "memory" and any(
        row.get("inference", {}).get("status") == "ok" and memory_basis(row["inference"]) == "cuda_allocator"
        for _, result in runs.values() for row in result["curve"])
    for name, (run, result) in runs.items():
        rows = [row for row in result["curve"] if "heldout_damage_percent" in row and coordinate(row, result) is not None]
        if allocator_available:
            rows = [row for row in rows if memory_basis(row["inference"]) != "cuda_storage"]
        if metric != "removed" and rows:
            reference = rows[-1]["inference"]
            rows = [row for row in rows if row["inference"]["workload"] == reference["workload"] and
                    (metric != "memory" or memory_basis(row["inference"]) == memory_basis(reference))]
        good = [row for row in rows if row.get("accepted", True)]
        rejected = next((row for row in rows if row.get("accepted") is False), None)
        if result.get("selection", {}).get("enabled"):
            margins.add(result["selection"]["rho"])
        if good:
            series.append((name, result, good, rejected))
        elif metric != "removed":
            measured = [row for row in result["curve"] if row.get("inference", {}).get("status") == "ok"]
            if not measured:
                reason = "no successful saved resource measurements"
            elif not any(coordinate(row, result) is not None for row in measured):
                reason = "no compatible full-model resource measurement for percentage savings"
            else:
                reason = "no accepted points with matching loss, workload and memory accounting"
            print(f"{output}: omitted {name}: {reason}")
    if not series:
        plt.close(figure)
        return False
    accepted_damage = [row["heldout_damage_percent"] for _, _, good, _ in series for row in good]
    top = max(6.5, 130 * max(margins) if margins else 1.1 * max(accepted_damage))
    bottom = 1.5 * min(0., min(accepted_damage)) - .2
    seen = set()
    for name, result, good, rejected in series:
        x = [coordinate(row, result) for row in good]
        damage = [row["heldout_damage_percent"] for row in good]
        # A curve identical to an earlier one is dashed, so neither hides the other.
        signature = tuple((round(a, 2), round(b, 2)) for a, b in zip(x, damage))
        style = "--" if signature in seen else "-"
        seen.add(signature)
        pruned = [index for index, row in enumerate(good) if row["removed_percent"] > 0]
        if metric != "removed" and 0 < len(pruned) <= 3:
            for index in pruned:
                target = good[index]["target_sparsity"]
                axis.annotate(f"target {100 * target:g}%", (x[index], min(damage[index], top)),
                              textcoords="offset points", xytext=(6, 6), fontsize=8, color=colors[name])
        if len(pruned) == 1:
            value = damage[pruned[0]]
            axis.scatter([x[pruned[0]]], [min(value, top)], s=70, clip_on=False, zorder=5, marker="D", color=colors[name], label=name)
            if value > top:
                axis.annotate(f"{value:.1f}%", (x[pruned[0]], top), textcoords="offset points", xytext=(6, -4),
                              fontsize=8, color=colors[name], annotation_clip=False)
            continue
        axis.plot(x, damage, marker="s" if "multi-step" in name else "o", markersize=3.5, linewidth=2, linestyle=style, color=colors[name], label=name)
        if rejected is not None:
            value = rejected["heldout_damage_percent"]
            axis.scatter(coordinate(rejected, result), min(value, top), marker="x" if value <= top else "^", s=70,
                         linewidths=2, color=colors[name], zorder=5, clip_on=False)
    xs = [coordinate(row, result) for _, result, good, _ in series for row in good]
    low, high = min(0., min(xs)), max(5., max(xs))
    span = high - low or abs(high) * .1 or 1.
    axis.axhline(5., color="#8a6a2a", linestyle=":", linewidth=1.2)
    for rho in sorted(margins - {.05}):
        axis.axhline(100 * rho, color="#8a6a2a", linestyle=(0, (4, 3)), linewidth=1.2)
    # Linear within +-1%, logarithmic beyond: small differences and collapses stay readable together.
    axis.set_yscale("symlog", linthresh=1.)
    xlabel = {"removed": "Total model parameters removed (%)", "memory": "Peak inference memory saved vs. full model (%)",
              "operations": "Inference matrix operations saved vs. full model (%)"}[metric]
    axis.set(xlabel=xlabel, ylabel="Held-out loss increase from original (%, log beyond 1%)",
             xlim=(low - .02 * span, high + .04 * span), ylim=(bottom, top))
    axis.grid(color="#e6e6e6", linewidth=.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    # One legend column per branch: a bold header, then the settings that distinguish its curves.
    handles = dict(zip(*reversed(axis.get_legend_handles_labels())))
    columns = {}
    for name in ordered(handles):
        columns.setdefault(family(name), []).append(name)
    depth = max(len(members) if len(members) > 1 else 0 for members in columns.values())
    blank = plt.Line2D([], [], linestyle="none")
    entries = []
    for branch, members in columns.items():
        kind = "ours" if branch in OURS else "control" if branch == "reference" else "baseline"
        labels = legend_settings(members, runs)
        entries += [(handles[members[0]] if len(members) == 1 else blank, f"{branch} ({kind})")]
        if len(members) > 1:
            entries += [(handles[name], textwrap.fill(labels[name], 48)) for name in members]
        entries += [(blank, "")] * (depth - (len(members) if len(members) > 1 else 0))
    legend = figure.legend(*zip(*entries), loc="upper center", bbox_to_anchor=(.5, .94), ncol=len(columns), fontsize=8,
                           frameon=False, handlelength=1.6, columnspacing=1.8)
    for text in legend.get_texts()[::depth + 1]:
        text.set_fontweight("bold")
    figure.suptitle(title, fontsize=14, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, .94 - .034 * (depth + 1)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        figure.savefig(temporary, dpi=160)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(figure)
    print(output)
    return True
