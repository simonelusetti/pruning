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
    sys.path.insert(0, str(Path(script).parent))
    if program == "chita":
        from pruning.paths import BASELINE_CACHE
        import utils.main_utils as native
        load_mnist = native.mnist_get_datasets
        native.mnist_get_datasets = lambda _: load_mnist(str(BASELINE_CACHE / "chita"))
        output = Path(os.environ["PRUNING_NATIVE_OUTPUT"])
        (output / "checkpoints").symlink_to(Path(script).parent / "checkpoints", target_is_directory=True)
        os.chdir(output)
    elif "PRUNING_INFERENCE" in os.environ:
        from pruning.baselines.native_reference import measure_reference
        settings = json.loads(os.environ["PRUNING_INFERENCE"])
        inputs = torch.load(os.environ["PRUNING_INFERENCE_INPUT"], map_location="cpu")
        reference = measure_reference(os.environ["PRUNING_REFERENCE_MODEL"], inputs, settings)
        Path(os.environ["PRUNING_REFERENCE_OUTPUT"]).write_text(json.dumps(reference))
    found = []
    functions = {"wanda": ("lib.eval", "eval_ppl", 1), "flap": ("lib.eval", "eval_ppl", 0),
                 "llm_pruner": ("LLMPruner.evaluator.ppl", "PPLMetric", 0),
                 "slicegpt": ("slicegpt.gpu_utils", "evaluate_ppl", 0)}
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
    if program == "chita":
        from pruning.evaluation import loss_change
        from pruning.checkpoints import save_model
        target = float(os.environ["PRUNING_CHECKPOINT_TARGET"])
        settings = json.loads(os.environ.get("PRUNING_INFERENCE", "{}"))
        indices = json.loads(Path(os.environ["PRUNING_REPORTING_INDICES"]).read_text())
        reporting = torch.utils.data.Subset(scope["test_dataset"], indices)
        splits = {"heldout": reporting}
        if "PRUNING_VALIDATION_INDICES" in os.environ:
            indices = json.loads(Path(os.environ["PRUNING_VALIDATION_INDICES"]).read_text())
            splits["validation"] = torch.utils.data.Subset(scope["test_dataset"], indices)
        loaders = {name: torch.utils.data.DataLoader(data, batch_size=500,
                   generator=torch.Generator().manual_seed(0)) for name, data in splits.items()}
        rows, references = [], {}
        models = (scope["model"], scope["multi_stage_pruner"].pruner.model)
        accuracy = (scope["dense_acc"], scope["multi_stage_pruner"].results[-1]["test_acc"])
        for point, (model, score) in enumerate(zip(models, accuracy)):
            # The author's FLOP reporter leaves local-function hooks on the model; they cannot be pickled.
            for module in model.modules():
                module._forward_hooks.clear()
            device = next(model.parameters()).device
            model.eval()
            total = sum(parameter.numel() for parameter in model.parameters())
            zeros = sum(int((parameter == 0).sum()) for parameter in model.parameters())
            ratio = target if point else 0.
            row = {"step": point, "target_sparsity": ratio, "removed_percent": 100 * ratio,
                   "model_removed_percent": 100 * zeros / total, "accepted": True,
                   "native_accuracy": score}
            with torch.no_grad():
                for name, loader in loaders.items():
                    losses = torch.cat([scope["criterion"](model(x.to(device)), y.to(device), reduction="none").cpu()
                                        for x, y in loader]).double()
                    references.setdefault(name, losses)
                    row.update({f"{name}_{key}": value for key, value in loss_change(losses, references[name]).items()})
            if "PRUNING_CHECKPOINT_DIR" in os.environ:
                save_model(model, os.environ["PRUNING_CHECKPOINT_DIR"], point,
                           metadata={"program": program, "target_sparsity": ratio})
                row["model_artifact"] = f"checkpoints/point_{point:06d}.pt"
            if settings:
                inputs = next(iter(torch.utils.data.DataLoader(reporting,
                              batch_size=settings["profiling"]["batch_size"],
                              generator=torch.Generator().manual_seed(0))))[0]
                row["inference"] = measure_model(model, (inputs,), {}, device,
                                                 settings["compaction"], settings["profiling"])
            rows.append(row)
        (output / "mnist.json").write_text(json.dumps(rows))
        return
    try:
        model = scope["model"] if program in {"sparsegpt", "osscar"} else found[-1]
    except (KeyError, IndexError) as error:
        raise RuntimeError(f"Could not observe the native model: {error}") from error
    if program == "osscar":
        weights = [module.weight for layer in model.model.decoder.layers
                   for module in (layer.self_attn.out_proj, layer.fc2)]
        total = sum(parameter.numel() for parameter in model.parameters())
        removed = sum(int((weight == 0).sum()) for weight in weights)
        report = {"model_removed_fraction": removed / total, "total_model_parameters": total,
                  "zeroed_projection_weights": removed,
                  "accounting": "explicit zeros in out_proj and fc2; conservative before canonicalization"}
        (Path(os.environ["PRUNING_NATIVE_OUTPUT"]) / "removal.json").write_text(json.dumps(report))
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
