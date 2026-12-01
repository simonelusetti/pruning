from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="Refresh setting comparison plots from saved Forge results.")
    parser.add_argument("setting", nargs="?", help="A setting directory name (outputs/plots/<setting>); default: every setting")
    parser.add_argument("--run", type=Path, help="Completed Forge run directory; defaults to FORGE_RUN_PATH")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--include-running", action="store_true")
    args = parser.parse_args()
    if os.environ.get("FORGE_STATUS") == "failed":
        return
    from pruning.plots import load_runs, plot, setting_of, settings
    trigger = args.run or (Path(os.environ["FORGE_RUN_PATH"]) if "FORGE_RUN_PATH" in os.environ else None)
    if trigger is not None:
        trigger = trigger.resolve()
        if json.loads((trigger / "result.json").read_text()).get("status") != "complete" and not args.include_running:
            print(f"Plot unchanged: {trigger} is not complete")
            return
        args.store = args.store or trigger.parents[2]
    store = (args.store or ROOT / "outputs").resolve()
    if trigger is not None:
        wanted = dict([setting_of(OmegaConf.load(trigger.parent / "config.yaml"))])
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
                if not plot(runs, output.with_name(filename), title, metric):
                    print(f"Plot unchanged: no saved {setting} runs with {metric} measurements")


if __name__ == "__main__":
    main()
