from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from pruning.checkpoints import save_model
from pruning.compat.results import result_payload


def scalar_metrics(row):
    return {key: float(value) for key, value in row.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}


class Recorder:
    def __init__(self, run, metadata):
        self.run = run
        self.result = {"result_schema": 9, **metadata,
                       "curve": [], "steps": []}
        self.active = None

    def write(self):
        path = self.run.path / "result.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result_payload(self.result), indent=2) + "\n")
        temporary.replace(path)

    @contextmanager
    def step(self, index, target, *, rollback=lambda: None):
        self.active = {"step": index + 1, "target_sparsity": target, "status": "running"}
        self.result["steps"].append(self.active)
        self.write()
        started = time.perf_counter()
        try:
            yield self.active
        except Exception as error:
            rollback()
            self.active.update(status="failed", error=str(error))
            raise
        finally:
            self.active["total_seconds"] = time.perf_counter() - started
            self.write()

    def record(self, row):
        if "model_artifact" in row and not (self.run.path / row["model_artifact"]).is_file():
            raise FileNotFoundError(self.run.path / row["model_artifact"])
        self.result["curve"].append(row)
        self.run.push_log(scalar_metrics(row), step=len(self.result["curve"]) - 1)
        self.write()

    def progress(self, completed, history, seconds):
        if self.active is not None:
            self.active.update(completed_module_updates=completed, module_updates=history, seconds=seconds)
            self.write()

    def finish(self, reason, accepted=None):
        if accepted is not None:
            self.result["stop_index"] = self.result["curve"].index(accepted)
        self.result["termination_reason"] = reason
        self.write()
        return scalar_metrics(accepted or {})

    def checkpoint(self, problem, row):
        if hasattr(problem, "model"):
            path = save_model(problem.model, self.run.path / "checkpoints", row["step"],
                              structure=problem.extra, metadata={"point": dict(row),
                              **{key: self.result[key] for key in ("benchmark", "method")}})
        else:
            path = Path(problem.state["model_artifact"])
        row["model_artifact"] = str(path.relative_to(self.run.path))
