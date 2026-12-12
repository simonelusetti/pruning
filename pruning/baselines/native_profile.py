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


def record_mnist(models, test_dataset, criterion, accuracy=None):
    from pruning.evaluation import loss_change
    from pruning.checkpoints import save_model
    output = Path(os.environ["PRUNING_NATIVE_OUTPUT"])
    program = os.environ["PRUNING_NATIVE_PROGRAM"]
    target = float(os.environ["PRUNING_CHECKPOINT_TARGET"])
    settings = json.loads(os.environ.get("PRUNING_INFERENCE", "{}"))
    indices = json.loads(Path(os.environ["PRUNING_REPORTING_INDICES"]).read_text())
    reporting = torch.utils.data.Subset(test_dataset, indices)
    splits = {"heldout": reporting}
    if "PRUNING_VALIDATION_INDICES" in os.environ:
        indices = json.loads(Path(os.environ["PRUNING_VALIDATION_INDICES"]).read_text())
        splits["validation"] = torch.utils.data.Subset(test_dataset, indices)
    loaders = {name: torch.utils.data.DataLoader(data, batch_size=500,
               generator=torch.Generator().manual_seed(0)) for name, data in splits.items()}
    rows, references = [], {}
    accuracy = accuracy or [None] * len(models)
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
                losses = torch.cat([criterion(model(x.to(device)), y.to(device), reduction="none").cpu()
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
                                             None, settings["profiling"])
        rows.append(row)
    (output / "mnist.json").write_text(json.dumps(rows))
    return rows


def main():
    program, script, *arguments = sys.argv[1:]
    sys.path.insert(0, str(Path(script).parent))
    shared = json.loads(os.environ['PRUNING_SHARED']) if 'PRUNING_SHARED' in os.environ else None
    if program == "chita":
        from pruning.paths import BASELINE_CACHE
        import utils.main_utils as native
        load_mnist = native.mnist_get_datasets
        native.mnist_get_datasets = lambda _: load_mnist(str(BASELINE_CACHE / "chita"))
        if os.environ.get('PRUNING_NATIVE_BENCHMARK') == 'berman':
            from pruning.models.mnist import SimpleNN
            from pruning.paths import CHECKPOINTS
            def model_factory(arch, dset_path, pretrained=True):
                model = SimpleNN()
                model.load_state_dict(torch.load(CHECKPOINTS / 'berman/simplenn_mnist_official.pt', map_location='cpu'))
                train, test = native.mnist_get_datasets(dset_path)
                return model, train, test, torch.nn.functional.cross_entropy, [n for n, _ in model.named_parameters() if n.endswith('weight')]
            native.model_factory = model_factory
        output = Path(os.environ["PRUNING_NATIVE_OUTPUT"])
        (output / "checkpoints").symlink_to(Path(script).parent / "checkpoints", target_is_directory=True)
        os.chdir(output)
    elif "PRUNING_INFERENCE" in os.environ:
        from pruning.baselines.native_reference import measure_reference
        settings = json.loads(os.environ["PRUNING_INFERENCE"])
        inputs = torch.load(os.environ["PRUNING_INFERENCE_INPUT"], map_location="cpu")
        reference = measure_reference(os.environ["PRUNING_REFERENCE_MODEL"], inputs, settings)
        Path(os.environ["PRUNING_REFERENCE_OUTPUT"]).write_text(json.dumps(reference))
    if program == 'osscar' and os.environ.get('PRUNING_NATIVE_BENCHMARK') == 'opt_osscar125m':
        import datautils
        import osscar_prune
        original_prune = osscar_prune.OSSCAR_prune.prune
        def prune(self, *args, **kwargs):
            # Full-sequential collection stores NumPy targets, but the official solver expects tensors.
            if self.XtY is not None:
                self.XtY = torch.as_tensor(self.XtY, device=self.dev)
            return original_prune(self, *args, **kwargs)
        osscar_prune.OSSCAR_prune.prune = prune
        original_loaders = datautils.get_loaders
        def get_loaders(name, *args, **kwargs):
            if name != 'c4':
                return original_loaders(name, *args, **kwargs)
            tokens = torch.load(os.environ['PRUNING_CALIBRATION_INPUT'], map_location='cpu')
            return [(x, x.clone()) for x in tokens], original_loaders(name, *args, **kwargs)[1]
        datautils.get_loaders = get_loaders
    if program == 'surgeon':
        import datautils
        def get_c4(model, nsamples=128, seed=0, seqlen=2048):
            from types import SimpleNamespace
            from datasets import load_from_disk
            from transformers import AutoTokenizer
            from pruning.paths import MODEL_CACHE, BASELINE_CACHE
            tokenizer = AutoTokenizer.from_pretrained(model, cache_dir=MODEL_CACHE, use_fast=False)
            tokens = torch.load(os.environ['PRUNING_CALIBRATION_INPUT'], map_location='cpu')
            validation = load_from_disk(str(BASELINE_CACHE / 'osscar/c4/c4-val'))
            ids = tokenizer(' '.join(validation[:1100]['text']), return_tensors='pt').input_ids[:, :256 * seqlen]
            return [(x, x.clone()) for x in tokens], SimpleNamespace(input_ids=ids)
        datautils.get_c4 = get_c4
    if program == 'slicegpt' and os.environ.get('PRUNING_NATIVE_BENCHMARK') == 'opt_paper_slicegpt':
        from slicegpt import data_utils
        from pruning.data import c4_training_data
        get_dataset = data_utils.get_dataset
        def paper_dataset(name):
            if name == 'c4':
                return {'train': c4_training_data(), 'test': get_dataset('wikitext2')['test']}
            return get_dataset(name)
        data_utils.get_dataset = paper_dataset
    if shared:
        from pruning.baselines.shared import install_loaders
        install_loaders(program, shared)
    found, first_evaluation, dense_zeros = [], [], []
    functions = {"wanda": ("lib.eval", "eval_ppl", 1), "flap": ("lib.eval", "eval_ppl", 0),
                 "llm_pruner": ("LLMPruner.evaluator.ppl", "PPLMetric", 0),
                 "slicegpt": ("slicegpt.gpu_utils", "evaluate_ppl", 0), "surgeon": ("eval", "eval_model", 0)}
    if program in functions:
        module, name, position = functions[program]
        module = importlib.import_module(module)
        original = getattr(module, name)

        @functools.wraps(original)
        def observe(*args, **kwargs):
            if shared:
                (args[position] if len(args) > position else kwargs['model']).seqlen = shared['context']
            result = original(*args, **kwargs)
            found[:] = [args[position] if len(args) > position else kwargs["model"]]
            if program == 'surgeon':
                if not first_evaluation:
                    first_evaluation.append(args[2])
                    dense_zeros.append(sum(int(p.eq(0).sum()) for p in found[0].parameters()))
                if args[2] is first_evaluation[0]:
                    print('PRUNING_WIKITEXT_PPL', result['ppl'])
            return result

        setattr(module, name, observe)
    sys.argv = [script, *arguments]
    if shared and float(os.environ['PRUNING_CHECKPOINT_TARGET']) == 0:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(os.environ['PRUNING_REFERENCE_MODEL'],
                    cache_dir=os.environ['TRANSFORMERS_CACHE'], torch_dtype=getattr(torch, shared['dtype'])).eval()
        found[:] = [model]
        scope = {'model': model}
    elif shared:
        from pruning.baselines.shared import run_driver
        scope = run_driver(script, program, shared['context'])
    else:
        scope = runpy.run_path(script, run_name="__main__")
    if program == "chita":
        record_mnist((scope["model"], scope["multi_stage_pruner"].pruner.model), scope["test_dataset"],
                     scope["criterion"], (scope["dense_acc"], scope["multi_stage_pruner"].results[-1]["test_acc"]))
        return
    try:
        model = scope["model"] if program in {"sparsegpt", "osscar"} else found[-1]
    except (KeyError, IndexError) as error:
        raise RuntimeError(f"Could not observe the native model: {error}") from error
    if any(hasattr(module, '_hf_hook') for module in model.modules()):
        from accelerate.hooks import remove_hook_from_module
        model = remove_hook_from_module(model, recurse=True)
        # remove_hook_from_module restores an instance-bound `forward` that PyTorch 1.10 cannot unpickle on ModuleList.
        for module in model.modules():
            if 'forward' in module.__dict__ and getattr(module.__dict__['forward'], '__func__', None) is getattr(type(module), 'forward', None):
                del module.__dict__['forward']
    if program == 'surgeon' and not shared:
        total = sum(p.numel() for p in model.parameters())
        removed = sum(int(p.eq(0).sum()) for p in model.parameters())
        print('PRUNING_REMOVED_FRACTION', (removed - dense_zeros[0]) / total)
    if program == 'slicegpt' and os.environ.get('PRUNING_NATIVE_BENCHMARK') == 'opt_paper_slicegpt':
        from transformers import AutoConfig, AutoModelForCausalLM
        from pruning.paths import MODEL_CACHE
        config = AutoConfig.from_pretrained(os.environ['PRUNING_REFERENCE_MODEL'], cache_dir=MODEL_CACHE)
        with torch.device('meta'):
            original = AutoModelForCausalLM.from_config(config)
        total = sum(p.numel() for p in original.parameters())
        retained = sum(p.numel() for p in model.parameters())
        (Path(os.environ['PRUNING_NATIVE_OUTPUT']) / 'removal.json').write_text(json.dumps({
            'model_removed_fraction': 1 - retained / total, 'total_model_parameters': total,
            'retained_model_parameters': retained, 'accounting': 'unique parameters relative to the original pretrained model'}))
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
    if shared:
        from pruning.baselines.shared import report
        report(model, shared)
    if "PRUNING_INFERENCE" in os.environ:
        measurement = measure_model(model, (inputs,), {"use_cache": False}, "cuda:0",
                                    None, settings["profiling"])
        Path(os.environ["PRUNING_INFERENCE_OUTPUT"]).write_text(json.dumps(measurement))


if __name__ == "__main__":
    main()
