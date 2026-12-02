"""Observe an author's final live model for independent profiling and checkpointing."""
from __future__ import annotations

import functools
import importlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch

from pruning.profiling import measure_model


def main():
    program, script, *arguments = sys.argv[1:]
    if "PRUNING_INFERENCE" in os.environ:
        from pruning.baselines.native_reference import measure_reference
        settings = json.loads(os.environ["PRUNING_INFERENCE"])
        inputs = torch.load(os.environ["PRUNING_INFERENCE_INPUT"], map_location="cpu")
        reference = measure_reference(os.environ["PRUNING_REFERENCE_MODEL"], inputs, settings)
        Path(os.environ["PRUNING_REFERENCE_OUTPUT"]).write_text(json.dumps(reference))
    found = []
    functions = {"wanda": ("lib.eval", "eval_ppl", 1), "flap": ("lib.eval", "eval_ppl", 0),
                 "llm_pruner": ("LLMPruner.evaluator.ppl", "PPLMetric", 0),
                 "slicegpt": ("slicegpt.gpu_utils", "evaluate_ppl", 0)}
    sys.path.insert(0, str(Path(script).parent))
    if program in functions:
        module, name, position = functions[program]
        module = importlib.import_module(module)
        original = getattr(module, name)

        @functools.wraps(original)
        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            found[:] = [args[position] if len(args) > position else kwargs["model"]]
            return result

        setattr(module, name, observe)
    sys.argv = [script, *arguments]
    scope = runpy.run_path(script, run_name="__main__")
    try:
        model = scope["model"] if program == "sparsegpt" else found[-1]
    except (KeyError, IndexError) as error:
        raise RuntimeError(f"Could not observe the native model: {error}") from error
    if "PRUNING_CHECKPOINT_DIR" in os.environ:
        from pruning.checkpoints import save_model
        save_model(model, os.environ["PRUNING_CHECKPOINT_DIR"], 1,
                   metadata={"program": program, "target_sparsity": float(os.environ["PRUNING_CHECKPOINT_TARGET"])})
    if "PRUNING_INFERENCE" in os.environ:
        measurement = measure_model(model, (inputs,), {"use_cache": False}, "cuda:0",
                                    settings["compaction"], settings["profiling"])
        Path(os.environ["PRUNING_INFERENCE_OUTPUT"]).write_text(json.dumps(measurement))


if __name__ == "__main__":
    main()
