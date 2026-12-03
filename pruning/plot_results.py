from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys

from forge import ExperimentStore

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="Refresh old/new weights and structural ranking grid plots from saved results.")
    parser.add_argument("setting", nargs="?", help="A setting directory name; default: every setting")
    parser.add_argument("--run", type=Path, help="Completed Forge run directory; defaults to FORGE_RUN_PATH")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--include-running", action="store_true")
    parser.add_argument("--generation", choices=("old", "new"), help="Default: refresh both generations")
    args = parser.parse_args()
    if os.environ.get("FORGE_STATUS") == "failed":
        return
    from pruning.compat.results import load_runs, setting_of, settings
    from pruning.plots import plot
    trigger = args.run or (Path(os.environ["FORGE_RUN_PATH"]) if "FORGE_RUN_PATH" in os.environ else None)
    if trigger is not None:
        trigger = trigger.resolve()
        if args.store is None:
            default = ROOT / "outputs"
            args.store = default if trigger.is_relative_to((default / "xps").resolve()) else trigger.parents[2]
    store = (args.store or ROOT / "outputs").resolve()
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
    for generation in (args.generation,) if args.generation else ("old", "new"):
        for setting, title in sorted(wanted.items()):
            output = store / "plots" / generation / setting / "comparison.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            # Lock before loading so concurrent completion hooks cannot publish an older snapshot last.
            with output.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                runs = load_runs(store, setting, include_running=args.include_running, generation=generation)
                for metric, filename in (("removed", "comparison.png"), ("memory", "memory.png"),
                                         ("operations", "operations.png")):
                    destination = output.with_name(filename)
                    if not plot(runs, destination, title, metric):
                        destination.unlink(missing_ok=True)
                        print(f"No saved {generation}/{setting} grid points with {metric} measurements")


if __name__ == "__main__":
    main()
