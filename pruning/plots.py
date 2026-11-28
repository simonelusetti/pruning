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


# Labels recorded before the branches were renamed.
RENAMED = {"continuous": "singular", "discrete": "joint"}
# Removed branches whose saved runs stay on disk but are no longer drawn.
RETIRED = {"joint_simple", "joint_simple_global"}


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


def load_runs(store: Path, setting: str, *, include_running=False):
    """Every method's curve in `setting` (a directory name from `setting_of`). A progressive method draws its latest run. One-shot runs (target mode,
    the authors' programs included) merge into one curve per label: the latest run per target, the dense point from a
    target-0 row. A row without a damage is measured against that dense loss."""
    database = ExperimentStore(store)
    progressive, oneshot = {}, {}
    for artifact in sorted(database.xps_dir.glob("*/*/result.json")):
        try:
            run = database.load_run(*artifact.relative_to(database.xps_dir).parts[:2])
            if (setting_of(run.experiment.config)[0] != setting or
                    run.status not in ({"done", "running"} if include_running else {"done"})):
                continue
            result = json.loads(artifact.read_text())
            # Runs from before method labels were recorded predate the current methods and are not drawn.
            name = re.sub(r"^(continuous|discrete)", lambda match: RENAMED[match[1]], result.get("label") or "")
            if not name or name.split(" · ")[0] in RETIRED or not result.get("curve"):
                continue
            if result.get("schedule", {}).get("mode", "target") == "target":
                config = OmegaConf.to_container(run.experiment.config, resolve=True)
                config.pop("runtime", None), config.pop("forge", None), config.get("schedule", {}).pop("target", None)
                if config.get("branch", {}).get("name") == "native":
                    config.pop("sampling", None)  # the authors' programs use their own published calibration
                for row in result["curve"]:
                    oneshot.setdefault(re.sub(r" · target [0-9.]+%", " · one-shot", name), []).append(
                        (run.launched_on, config, run, result, row))
            elif name not in progressive or run.launched_on > progressive[name][0].launched_on:
                progressive[name] = run, result
        except (OSError, ValueError, KeyError) as error:
            warnings.warn(f"Skipping unreadable Forge artifact {artifact}: {error}")
    runs = dict(progressive)
    for name, entries in oneshot.items():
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


# One validated categorical hue per branch, fixed across benchmarks. The assignment maximises the smallest colour
# difference between branches that share a benchmark; branches that never meet (singular and classic, joint
# and SliceGPT, SparseGPT and LLM-Pruner, joint_submodular and classic) may share a hue.
FAMILIES = {"singular": "#e87ba4", "joint_submodular": "#e34948", "joint": "#008300",
            "classic": "#e34948",
            "sparsegpt": "#2a78d6", "wanda": "#eb6834", "flap": "#1baf7a", "berman": "#eda100",
            "slicegpt": "#008300", "llm_pruner": "#2a78d6", "reference": "#898781"}
OURS = ("singular", "joint_submodular", "joint", "classic")
DEFAULTS = {"singular": "global · both · affine · kfac",
            "joint_submodular": "global · both · affine · kfac",
            "joint": "global · both · affine · fisher"}


def family(name):
    head = name.split(" · ")[0].removeprefix("native_")
    return next((key for key in FAMILIES if head == key or head.startswith(key + "_")), head)


def setting(name):
    """What distinguishes a method inside its branch."""
    if name.startswith("native_"):
        return "authors' code"
    rest = name.removeprefix(family(name)).lstrip(" ·_")
    if not rest:
        return "default" if family(name) in OURS else "re-implementation"
    return f"{rest} (default)" if DEFAULTS.get(family(name)) == rest else rest


def oklab(rgb, inverse=False):
    """sRGB (0-1) to OKLab, or back with inverse=True (Ottosson's matrices)."""
    import numpy as np
    m1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566],
                   [.0883024619, .2817188376, .6299787005]])
    m2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099],
                   [.0259040371, .7827717662, -.8086757660]])
    if inverse:
        lms = np.linalg.solve(m2, rgb) ** 3
        linear = np.linalg.solve(m1, lms)
        return np.clip(np.where(linear > .0031308, 1.055 * np.abs(linear) ** (1 / 2.4) - .055, 12.92 * linear), 0, 1)
    linear = np.where(rgb > .04045, ((rgb + .055) / 1.055) ** 2.4, rgb / 12.92)
    return m2 @ np.cbrt(m1 @ linear)


def shades(base, count):
    """One method keeps the base hue; several get evenly spaced OKLab lightness steps, darkest first."""
    import numpy as np
    lab = oklab(np.array([int(base[index:index + 2], 16) / 255 for index in (1, 3, 5)]))
    levels = [lab[0]] if count == 1 else np.linspace(.42 if count > 3 else .46, .80 if count > 3 else .76, count)
    return ["#" + "".join(f"{round(255 * value):02x}" for value in oklab(np.array([level, *lab[1:]]), inverse=True))
            for level in levels]


def ordered(names):
    """Branches in palette order; within a branch the default comes first."""
    return sorted(names, key=lambda name: (list(FAMILIES).index(family(name)) if family(name) in FAMILIES else len(FAMILIES),
                                           not setting(name).endswith(("default", "(default)", "re-implementation")), name))


def styles(names):
    """Branch hue for every method; settings of one branch are shades of it, the default darkest."""
    groups = {}
    for name in ordered(names):
        groups.setdefault(family(name), []).append(name)
    return {name: color for members in groups.values()
            for name, color in zip(members, shades(FAMILIES.get(family(members[0]), "#52514e"), len(members)))}


def plot(runs, output: Path, title: str):
    """Held-out loss increase against the share of all model parameters removed, one curve per method."""
    if not runs:
        return False
    figure, axis = plt.subplots(figsize=(13, 8))
    colors, margins, series, unplaced = styles(runs), set(), [], []
    for name, (run, result) in runs.items():
        rows = [row for row in result["curve"] if "heldout_damage_percent" in row and model_removed(row, result) is not None]
        good = [row for row in rows if row.get("accepted", True)]
        rejected = next((row for row in rows if row.get("accepted") is False), None)
        if result.get("selection", {}).get("enabled"):
            margins.add(result["selection"]["rho"])
        if good:
            series.append((name, result, good, rejected))
        else:
            unplaced.append(name)
    if not series:
        return False
    accepted_damage = [row["heldout_damage_percent"] for _, _, good, _ in series for row in good]
    top = 130 * max(margins) if margins else 1.1 * max(accepted_damage)
    bottom = 1.5 * min(0., min(accepted_damage)) - .2
    seen = set()
    for name, result, good, rejected in series:
        x = [model_removed(row, result) for row in good]
        damage = [row["heldout_damage_percent"] for row in good]
        # A curve identical to an earlier one is dashed, so neither hides the other.
        signature = tuple((round(a, 2), round(b, 2)) for a, b in zip(x, damage))
        style = "--" if signature in seen else "-"
        seen.add(signature)
        pruned = [index for index, row in enumerate(good) if row["removed_percent"] > 0]
        if len(pruned) == 1:
            value = damage[pruned[0]]
            axis.scatter([x[pruned[0]]], [min(value, top)], s=70, clip_on=False, zorder=5, marker="D", color=colors[name], label=name)
            if value > top:
                axis.annotate(f"{value:.1f}%", (x[pruned[0]], top), textcoords="offset points", xytext=(6, -4),
                              fontsize=8, color=colors[name], annotation_clip=False)
            continue
        axis.plot(x, damage, marker="o", markersize=3.5, linewidth=2, linestyle=style, color=colors[name], label=name)
        if rejected is not None:
            value = rejected["heldout_damage_percent"]
            axis.scatter(model_removed(rejected, result), min(value, top), marker="x" if value <= top else "^", s=70,
                         linewidths=2, color=colors[name], zorder=5, clip_on=False)
    xs = [value for _, result, good, _ in series for value in (model_removed(row, result) for row in good)]
    low, high = min([0., *xs]), max([5., *xs])
    for rho in sorted(margins):
        axis.axhline(100 * rho, color="#8a6a2a", linestyle=(0, (4, 3)), linewidth=1.2)
    # Linear within +-1%, logarithmic beyond: small differences and collapses stay readable together.
    axis.set_yscale("symlog", linthresh=1.)
    axis.set(xlabel="Total model parameters removed (%)", ylabel="Held-out loss increase from original (%, log beyond 1%)",
             xlim=(low - .02 * (high - low), high + .04 * (high - low)), ylim=(bottom, top))
    axis.grid(color="#e6e6e6", linewidth=.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    # One legend column per branch: a bold header, then the settings that distinguish its curves.
    handles = dict(zip(*reversed(axis.get_legend_handles_labels())))
    columns = {}
    for name in ordered(handles):
        columns.setdefault(family(name), []).append(name)
    depth = max(map(len, columns.values()))
    blank = plt.Line2D([], [], linestyle="none")
    entries = []
    for branch, members in columns.items():
        kind = "ours" if branch in OURS else "control" if branch == "reference" else "baseline"
        entries += [(blank, f"{branch} ({kind})")] + [
            (handles[name], textwrap.fill(setting(name).removesuffix(" · unchecked"), 48)) for name in members]
        entries += [(blank, "")] * (depth - len(members))
    legend = figure.legend(*zip(*entries), loc="upper center", bbox_to_anchor=(.5, .94), ncol=len(columns), fontsize=8,
                           frameon=False, handlelength=1.6, columnspacing=1.8)
    for text in legend.get_texts()[::depth + 1]:
        text.set_fontweight("bold")
    figure.suptitle(title, fontsize=14, fontweight="bold")
    note = "Latest completed run per method; one-shot runs joined across targets · dashed: identical to another curve · " \
           "× first rejected step · ◆ single pruned point · brown line: validation margin"
    if unplaced:
        note += "\nNot placed (no total-parameter count): " + ", ".join(unplaced)
    figure.text(.5, .01, note, ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .05, 1, .94 - .034 * (depth + 1)))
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
