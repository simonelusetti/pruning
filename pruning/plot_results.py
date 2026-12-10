from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import json
import tempfile
import textwrap
import sys

from forge import ExperimentStore

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pruning.results import legend_settings


FAMILIES = ("weights", "both", "structure", "sparsegpt", "wanda", "flap", "berman",
            "slicegpt", "llm_pruner", "osscar", "chita", "chita_no_first_order", "magnitude", "cbs", "surgeon")
VARIANTS = {"cold": ["#0072b2", "#6656b7", "#009aa6", "#47a5db", "#293f75", "#7a8cda", "#006b65", "#5b7790"],
            "warm": ["#d55e00", "#b22222", "#c58d00", "#ee8646", "#86502d", "#de5a42", "#a65b00", "#bc704a"],
            "neutral": ["#111111", "#737373", "#454545", "#999999"]}
OURS = ("weights", "both", "structure")
BASELINE_COLORS = {"sparsegpt": "#009e73", "wanda": "#e7298a", "flap": "#56b4e9",
                   "berman": "#111111", "slicegpt": "#ccbb44", "llm_pruner": "#999999",
                   "osscar": "#8c564b", "chita": "#e7298a", "magnitude": "#ccbb44",
                   "cbs": "#009e73", "surgeon": "#17becf", "chita_no_first_order": "#8c564b"}


def family(name):
    head = name.split(" · ")[0].removeprefix("native_")
    if head in FAMILIES:
        return head
    return next((key for key in FAMILIES if head == key or head.startswith(key + "_")), head)


def setting(name):
    """What distinguishes a method inside its branch."""
    if name.startswith("native_"):
        rest = name.partition(" · ")[2].removeprefix("paper").strip(" ·")
        return "authors' code" + (f" · {rest}" if rest else "")
    rest = name.removeprefix(family(name)).lstrip(" ·_")
    if not rest:
        return "default" if family(name) in OURS else "re-implementation"
    return rest


def ordered(names):
    """Branches in palette order; within a branch the default comes first."""
    return sorted(names, key=lambda name: (list(FAMILIES).index(family(name)) if family(name) in FAMILIES else len(FAMILIES),
                                           not setting(name).endswith(("default", "(default)", "re-implementation")), name))


def styles(names):
    """Weights stay cold, structures warm; baseline families have fixed, distinct colors within each setting."""
    groups, colors = {}, {}
    for name in ordered(names):
        branch = family(name)
        group = "cold" if branch == "weights" else "warm" if branch in OURS else "neutral"
        groups.setdefault(group, []).append(name)
    for group, members in groups.items():
        palette = VARIANTS[group]
        if len(members) > len(palette):
            cmap = matplotlib.colors.LinearSegmentedColormap.from_list(group, palette)
            palette = [matplotlib.colors.to_hex(cmap(index / (len(members) - 1))) for index in range(len(members))]
        colors.update(zip(members, palette))
    colors.update({name: BASELINE_COLORS[family(name)] for name in names if family(name) in BASELINE_COLORS})
    return colors


def plot(runs, output: Path, title: str, metric="removed", *, axis=None):
    """Loss against removed parameters or measured resources of the executable inference representation."""
    if not runs:
        return False
    resource = "peak_memory_bytes" if metric == "memory" else "matrix_flops"

    def resource_signature(inference):
        keys = ("workload", "torch_version", "implementation", "attention_backend")
        values = {key: inference.get(key) for key in keys}
        values['compaction_policy'] = inference.get('compaction_policy')
        if metric == "memory":
            values["memory_basis"] = inference.get("memory_basis")
        return json.dumps(values, sort_keys=True)

    references = {}
    for _, result in runs.values():
        dense = [row["inference"] for row in result["curve"] if row.get("target_sparsity") == 0
                 and not row.get("_native_language")
                 and row.get("inference", {}).get("status") == "ok"]
        dense += [row["_dense_inference"] for row in result["curve"] if "_dense_inference" in row]
        references[id(result)] = {resource_signature(value): value[resource] for value in dense
                                  if value.get("status") == "ok" and value.get(resource, 0) > 0}
    shared = {key: value for dense in references.values() for key, value in dense.items()}

    def coordinate(row, result):
        if metric == "removed":
            return row.get("model_removed_percent")
        inference = row.get("inference", {})
        if inference.get("status") != "ok":
            return None
        if result.get('source_commit') and inference.get('backend') != 'native':
            return None
        key = resource_signature(inference)
        reference = references[id(result)].get(key, shared.get(key))
        dense = row.get("_dense_inference", {})
        if dense.get(resource, 0) > 0 and resource_signature(dense) == key:
            reference = dense[resource]
        return 100 * (1 - inference[resource] / reference) if reference is not None else None

    embedded = axis is not None
    if embedded:
        figure = axis.figure
    else:
        figure, axis = plt.subplots(figsize=(13, 8))
    colors, margins, series = styles(runs), set(), []
    for name, (run, result) in runs.items():
        rows = [row for row in result["curve"] if "heldout_damage_percent" in row and coordinate(row, result) is not None]
        if metric != "removed" and rows:
            reference = rows[-1]["inference"]
            rows = [row for row in rows if resource_signature(row['inference']) == resource_signature(reference)]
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
        if embedded:
            axis.text(.5, .5, 'Awaiting completed measurements', ha='center', transform=axis.transAxes)
            axis.set_xlabel('Total model parameters removed (%)' if metric=='removed' else 'Peak inference memory saved (%)')
        else:
            plt.close(figure)
        return False
    accepted_damage = [row["heldout_damage_percent"] for _, _, good, _ in series for row in good]
    top = max(6.5, 130 * max(margins) if margins else 1.1 * max(accepted_damage))
    bottom = 1.5 * min(0., min(accepted_damage)) - .2
    seen = set()
    fallback_shown = False
    for name, result, good, rejected in series:
        x = [coordinate(row, result) for row in good]
        damage = [row["heldout_damage_percent"] for row in good]
        # A curve identical to an earlier one is dashed, so neither hides the other.
        signature = tuple((round(a, 2), round(b, 2)) for a, b in zip(x, damage))
        style = "--" if signature in seen else "-"
        seen.add(signature)
        fallback = [metric != 'removed' and row.get('inference', {}).get('compaction_fallback', False)
                    for row in good]
        pruned = [index for index, row in enumerate(good) if row["removed_percent"] > 0]
        if metric != "removed" and 0 < len(pruned) <= 3:
            for index in pruned:
                target = good[index]["target_sparsity"]
                axis.annotate(f"target {100 * target:g}%", (x[index], min(damage[index], top)),
                              textcoords="offset points", xytext=(6, 6), fontsize=8, color=colors[name])
        if len(pruned) == 1:
            value = damage[pruned[0]]
            failed = fallback[pruned[0]]
            fallback_shown |= failed
            axis.scatter([x[pruned[0]]], [min(value, top)], s=70, clip_on=False, zorder=5, marker="D",
                         facecolors='none' if failed else colors[name], edgecolors=colors[name], label=name)
            if value > top:
                axis.annotate(f"{value:.1f}%", (x[pruned[0]], top), textcoords="offset points", xytext=(6, -4),
                              fontsize=8, color=colors[name], annotation_clip=False)
            continue
        line_x, line_y = [], []
        missing=set(result.get('paper_expected_targets',()))-{row['target_sparsity'] for row in good}
        previous=-1.
        for coordinate_,value,failed,row in zip(x,damage,fallback,good):
            if any(previous < target < row['target_sparsity'] for target in missing):
                line_x.append(float('nan'));line_y.append(float('nan'))
            line_x.append(coordinate_);line_y.append(float('nan') if failed else value)
            previous=row['target_sparsity']
        axis.plot(line_x, line_y,
                  marker="s" if "multi-step" in name else "o", markersize=3.5, linewidth=2,
                  linestyle=style, color=colors[name], label=name)
        if any(fallback):
            fallback_shown = True
            axis.scatter([value for value, failed in zip(x, fallback) if failed],
                         [value for value, failed in zip(damage, fallback) if failed],
                         marker='D', facecolors='none', edgecolors=colors[name], s=40, zorder=5)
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
    if fallback_shown:
        axis.legend([plt.Line2D([], [], marker='D', markerfacecolor='none', color='#555555', linestyle='none')],
                    ['Fallback representation'], loc='lower right', fontsize=8)
    if embedded:
        return True
    depth=add_legend(figure, runs, dict(zip(*reversed(axis.get_legend_handles_labels()))))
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


def add_legend(figure, runs, handles, *, paper=False):
    if paper:
        names={'weights':'Individual weights','both':'Mixed candidates','sparsegpt':'SparseGPT',
               'slicegpt':'SliceGPT','wanda':'Wanda','osscar':'OSSCAR','surgeon':'LLM Surgeon',
               'magnitude':'Magnitude','berman':'Berman Fisher','chita':'CHITA++',
               'chita_no_first_order':'CHITA++ (first-order off)','cbs':'CBS-S'}
        entries=[]
        for name in ordered(handles):
            run,result=runs[name]
            label=names.get(family(name),family(name))
            if family(name) in OURS:
                count=run.experiment.config.branch.substeps
                label+=f' · {count} substep'+('s' if count!=1 else '')
            entries.append((handles[name],label))
        figure.legend(*zip(*entries),loc='upper center',bbox_to_anchor=(.5,.92),ncol=3,
                      fontsize=9,frameon=False,handlelength=2.2,columnspacing=2.)
        return 3
    columns = {}
    for name in ordered(handles):
        columns.setdefault(family(name), []).append(name)
    depth = max(len(members) if len(members) > 1 else 0 for members in columns.values())
    blank = plt.Line2D([], [], linestyle="none")
    entries = []
    for branch, members in columns.items():
        kind = "ours" if branch in OURS else "baseline"
        labels = legend_settings(members, runs)
        entries += [(handles[members[0]] if len(members) == 1 else blank, f"{branch} ({kind})")]
        if len(members) > 1:
            entries += [(handles[name], textwrap.fill(labels[name], 48)) for name in members]
        entries += [(blank, "")] * (depth - (len(members) if len(members) > 1 else 0))
    legend = figure.legend(*zip(*entries), loc="upper center", bbox_to_anchor=(.5, .94), ncol=len(columns), fontsize=8,
                           frameon=False, handlelength=1.6, columnspacing=1.8)
    for text in legend.get_texts()[::depth + 1]:
        text.set_fontweight("bold")
    return depth


def paper_figures(store):
    from pruning.results import paper_runs
    sources = [('opt125m', 'OPT-125M · WikiText-2 test · context 2048', store/'plots/paper/queue.json'),
               ('mnist', 'SimpleNN · MNIST', store/'plots/paper/queue.json')]
    sources += [(path.name.removesuffix('.queue.json'),
                 json.loads(path.read_text()).get('title', path.name.removesuffix('.queue.json')), path)
                for path in (store/'plots/paper').glob('*.queue.json')]
    for setting,title,manifest in sources:
        if not manifest.is_file():
            continue
        runs=paper_runs(store,setting,manifest)
        figure,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
        limits=[]
        for axis,metric in zip(axes,('removed','memory')):
            plot(runs, store/'plots/paper'/f'{setting}.png',title,metric,axis=axis)
            limits.append(axis.get_ylim())
        axes[0].set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
        axes[1].set_ylabel('')
        axes[0].set_ylabel('Held-out loss increase (%)')
        handles={name:handle for axis in axes for handle,name in zip(*axis.get_legend_handles_labels())}
        colors=styles(runs)
        for name in runs:
            handles.setdefault(name,plt.Line2D([],[],color=colors[name],linestyle='--',label=name))
        depth=add_legend(figure,runs,handles,paper=True)
        figure.suptitle(title,fontsize=14,fontweight='bold')
        incomplete=[]
        for name,(_,result) in runs.items():
            pending=[target for target,status in result['paper_status'] if status not in {'done','reused'}]
            if pending:incomplete.append(f"{result['paper_label']}: {len(pending)} pending/failed")
        if incomplete:figure.text(.5,.015,textwrap.fill('; '.join(incomplete),160),ha='center',fontsize=8)
        figure.tight_layout(rect=(0,.06 if incomplete else 0,1,.94-.034*(depth+1)))
        output=store/'plots/paper'/f'{setting}.png'
        output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent,suffix='.png',delete=False) as handle:
            temporary=Path(handle.name)
        try:
            figure.savefig(temporary,dpi=240);temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True);plt.close(figure)
        print(output)



def main():
    parser = argparse.ArgumentParser(description="Refresh the maintained comparison plots from saved results.")
    parser.add_argument("setting", nargs="?", help="A setting directory name; default: every setting")
    parser.add_argument("--run", type=Path, help="Completed Forge run directory; defaults to FORGE_RUN_PATH")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--paper", action="store_true", help="Two-panel paper figures from the curated queue")
    parser.add_argument("--include-running", action="store_true")
    args = parser.parse_args()
    if os.environ.get("FORGE_STATUS") == "failed":
        return
    from pruning.results import load_runs, setting_of, settings
    trigger = args.run or (Path(os.environ["FORGE_RUN_PATH"]) if "FORGE_RUN_PATH" in os.environ else None)
    if trigger is not None:
        trigger = trigger.resolve()
        if args.store is None:
            default = ROOT / "outputs"
            args.store = default if trigger.is_relative_to((default / "xps").resolve()) else trigger.parents[2]
    store = (args.store or ROOT / "outputs").resolve()
    if args.paper:
        paper_figures(store)
        return
    if trigger is not None:
        run = ExperimentStore(store).load_run(trigger.parent.name, trigger.name)
        if run.status != "done" and not args.include_running:
            print(f"Plot unchanged: {trigger} is not complete")
            return
        wanted = dict([setting_of(run.experiment.config)])
    else:
        wanted = settings(store)
        if args.setting is not None:
            if args.setting not in wanted:
                parser.error(f"unknown setting {args.setting}; known: {', '.join(sorted(wanted))}")
            wanted = {args.setting: wanted[args.setting]}
    for setting, title in sorted(wanted.items()):
        output = store / "plots" / setting / "comparison.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        # Lock before loading so concurrent completion hooks cannot publish an older snapshot last.
        with output.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            runs = load_runs(store, setting, include_running=args.include_running)
            for metric, filename in (("removed", "comparison.png"), ("memory", "memory.png"),
                                     ("operations", "operations.png")):
                destination = output.with_name(filename)
                if not plot(runs, destination, title, metric):
                    destination.unlink(missing_ok=True)
                    print(f"No saved {setting} grid points with {metric} measurements")


if __name__ == "__main__":
    main()
