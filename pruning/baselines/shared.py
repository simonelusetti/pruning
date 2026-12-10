"""Shared inputs, project evaluation and checkpoint accounting around unchanged native pruning routines."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch


def prepare(cfg, directory):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from pruning.data import calibration_tokens, wikitext_test_tokens
    from pruning.paths import MODEL_CACHE

    tokenizer = AutoTokenizer.from_pretrained(cfg.benchmark.model, cache_dir=MODEL_CACHE, use_fast=False)
    samples = calibration_tokens(tokenizer, cfg.sampling.dataset, cfg.sampling.calibration_sequences,
                                 cfg.sampling.context, cfg.sampling.seed)
    tokens = wikitext_test_tokens(tokenizer, cfg.benchmark.evaluation_tokens)
    context = cfg.sampling.heldout_context
    tokens = tokens[:, :tokens.numel() // context * context].reshape(-1, context)
    torch.save(samples, directory / 'shared_calibration.pt')
    torch.save(tokens, directory / 'shared_reporting.pt')
    config = AutoConfig.from_pretrained(cfg.benchmark.model, cache_dir=MODEL_CACHE)
    with torch.device('meta'):
        reference = AutoModelForCausalLM.from_config(config)
    return {'calibration': str(directory / 'shared_calibration.pt'),
            'reporting': str(directory / 'shared_reporting.pt'),
            'context': cfg.sampling.context, 'evaluation_context': context,
            'evaluation_batch_size': cfg.sampling.evaluation_batch_size, 'dtype': cfg.benchmark.dtype,
            'total_model_parameters': sum(p.numel() for p in reference.parameters()),
            'calibration_sha256': hashlib.sha256(torch.cat(samples).numpy().tobytes()).hexdigest(),
            'reporting_sha256': hashlib.sha256(tokens.numpy().tobytes()).hexdigest()}


def install_loaders(program, settings):
    samples = torch.load(settings['calibration'], map_location='cpu')
    tokens = torch.load(settings['reporting'], map_location='cpu')
    test = SimpleNamespace(input_ids=tokens.reshape(1, -1))

    if program in {'sparsegpt', 'wanda', 'flap'}:
        module = importlib.import_module('datautils' if program == 'sparsegpt' else 'lib.data')
        pairs = []
        for value in samples:
            labels = value.clone()
            labels[:, :-1] = -100
            pairs.append((value, labels))
        module.get_loaders = lambda *args, **kwargs: (pairs, test)
    elif program == 'slicegpt':
        from slicegpt import data_utils
        datasets = {'train': torch.utils.data.TensorDataset(torch.cat(samples)),
                    'test': torch.utils.data.TensorDataset(tokens)}
        data_utils.get_dataset = lambda *args, **kwargs: datasets
        def loader(dataset, tokenizer, batch_size=1, **kwargs):
            def collate(batch):
                (ids,) = torch.utils.data.default_collate(batch)
                return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}
            return torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
        data_utils.prepare_dataloader = data_utils.prepare_test_dataloader = loader
    elif program == 'surgeon':
        import datautils
        datautils.get_c4 = datautils.get_wikitext2 = lambda *args, **kwargs: (
            [(value, value.clone()) for value in samples], test)


def report(model, settings):
    from pruning.checkpoints import load_checkpoint
    from pruning.evaluation import language_losses
    directory = Path(os.environ['PRUNING_NATIVE_OUTPUT'])
    checkpoint = Path(os.environ['PRUNING_CHECKPOINT_DIR']) / 'point_000001.pt'
    saved = load_checkpoint(checkpoint)['model']
    retained = sum(int(p.count_nonzero()) for p in saved.parameters())
    del saved
    model.to(device=os.environ['PRUNING_NATIVE_DEVICE'], dtype=getattr(torch, settings['dtype'])).eval()
    tokens = torch.load(settings['reporting'], map_location='cpu')
    losses = language_losses(model, tokens, settings['evaluation_batch_size'])
    loss = float(losses.mean())
    result = {'heldout_loss': loss, 'perplexity_wikitext2': math.exp(loss),
              'model_removed_percent': 100 * (1 - retained / settings['total_model_parameters']),
              'retained_nonzero_parameters': retained, **settings}
    (directory / 'shared.json').write_text(json.dumps(result))
    return result


def run_driver(script, program, context):
    import runpy
    if program not in {'wanda', 'flap'}:
        return runpy.run_path(script, run_name='__main__')
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location('pruning_native_driver', script)
    driver = module_from_spec(spec)
    spec.loader.exec_module(driver)
    original = driver.get_llm
    def get_llm(*args, **kwargs):
        model = original(*args, **kwargs)
        model.seqlen = context
        return model
    driver.get_llm = get_llm
    driver.main()
    return vars(driver)
