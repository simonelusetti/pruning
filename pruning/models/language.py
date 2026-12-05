from __future__ import annotations
import torch
import torch.nn as nn
import time
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from pruning.evaluation import language_losses
from pruning.models.base import TorchProblem
from pruning.paths import MODEL_CACHE
from pruning.data import calibration_tokens, selection_sequences, wikitext_test_tokens, official_test_tokens
from pruning.models.vocabulary import vocabulary_modules


def linear_layers(module: nn.Module) -> dict[str, nn.Linear]:
    return {name: child for name, child in module.named_modules()
            if isinstance(child, nn.Linear)}


def decoder_layers(model):
    return model.model.decoder.layers if model.config.model_type == "opt" else model.model.layers


def layer_prefix(model, index):
    return f"model.decoder.layers.{index}" if model.config.model_type == "opt" else f"model.layers.{index}"


def selected_names(layer, selection):
    names = tuple(linear_layers(layer))
    if selection == "all":
        return names
    requested = tuple(value.strip() for value in selection.split(",") if value.strip())
    missing = set(requested) - set(names)
    if missing:
        raise ValueError(f"unknown linear modules: {sorted(missing)}")
    return requested


def parameter_count(model, layers_count, names, *, nonzero=False):
    return sum(int(torch.count_nonzero(parameter)) if nonzero else parameter.numel()
               for layer in decoder_layers(model)[:layers_count]
               for name, module in linear_layers(layer).items() if name in names
               for parameter in (module.weight, module.bias) if parameter is not None)


def language_splits(benchmark, sampling, tokenizer, max_positions, *, validation):
    """Selection, validation, and reporting token windows shared by every method on a language benchmark."""
    for context in (sampling.context, sampling.b_context, sampling.selection_context, sampling.heldout_context):
        if not 2 <= context <= max_positions:
            raise ValueError("context length is outside the model's position limits")
    if sampling.heldout_sequences < 2 or (validation and sampling.selection_sequences < 2):
        raise ValueError("evaluation and enabled selection checks require at least two sequences")
    splits, metadata = {}, {}
    selection_data = benchmark.get("selection_dataset", sampling.dataset)
    for name, count, context, seed, dataset, offset in (
            ("validation", sampling.selection_sequences if validation else 0,
             sampling.selection_context, sampling.selection_seed, selection_data,
             benchmark.get("selection_offset", 0)),
            ("reporting", sampling.heldout_sequences, sampling.heldout_context,
             sampling.heldout_seed, benchmark.get("reporting_dataset", sampling.dataset), 0)):
        if count and dataset.endswith("_test"):
            corpus = dataset.removesuffix("_test")
            ids = (wikitext_test_tokens(tokenizer, benchmark.get("evaluation_tokens", 32768))
                   if corpus == "wikitext2" else official_test_tokens(tokenizer, corpus, context))
            count = ids.shape[1] // context
            splits[name] = list(ids[:, :count * context].reshape(count, context).unsqueeze(1))
        else:
            splits[name] = selection_sequences(tokenizer, dataset, context, offset, count, seed) if count else None
        metadata[name] = {"dataset": dataset, "seed": seed, "count": count, "seqlen": context, "offset": offset}
    return splits, metadata


class LanguageProblem(TorchProblem):
    def __init__(self, benchmark, sampling, *, device, snapshot_device=None, validation=False,
                 modules="all", accounting_modules="all", embedding_head=False):
        self.sampling = sampling
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(benchmark.model, cache_dir=MODEL_CACHE,
                                                       use_fast=benchmark.get("tokenizer_fast", False))
        super().__init__(AutoModelForCausalLM.from_pretrained(
            benchmark.model, cache_dir=MODEL_CACHE, dtype=benchmark.dtype).to(self.device).eval())
        self.model.config.use_cache = False
        if self.model.config.model_type not in {"opt", "llama"}:
            raise ValueError("Language pruning supports OPT and LLaMA models")
        if getattr(self.model.config, 'num_key_value_heads', self.model.config.num_attention_heads) != self.model.config.num_attention_heads:
            raise ValueError('Attention canonicalization needs one key/value head per query head')
        self.snapshot_device = snapshot_device
        layers = decoder_layers(self.model)
        self.layers_count = min(benchmark.max_layers, len(layers))
        self.names = selected_names(layers[0], modules)
        self.accounting_names = selected_names(layers[0], accounting_modules)
        if not set(self.names) <= set(self.accounting_names):
            raise ValueError("accounting_modules must include every pruned module")
        self.total = parameter_count(self.model, self.layers_count, self.accounting_names)
        self.initial_nonzero = parameter_count(self.model, self.layers_count, self.names, nonzero=True)
        self.vocabulary = {}
        if embedding_head:
            self.vocabulary = vocabulary_modules(self.model)
            self.total += sum(module.weight.numel() for module in self.vocabulary.values())
            self.initial_nonzero += sum(int(torch.count_nonzero(module.weight)) for module in self.vocabulary.values())
        self.splits, self.metadata = language_splits(
            benchmark, sampling, self.tokenizer, self.model.config.max_position_embeddings, validation=validation)
        self.calibration = self.b_sequences = None

    def affine_modules(self):
        return {**{f"{layer_prefix(self.model, index)}.{name}": module
                for index, layer in enumerate(decoder_layers(self.model)[:self.layers_count])
                for name, module in linear_layers(layer).items() if name in self.names}, **self.vocabulary}

    def module_group(self, name):
        """Parent module for module curvature and streamed curvature estimation."""
        if name in self.vocabulary:
            return -1 if self.vocabulary[name].embedding is not None else self.layers_count
        return int(name.removeprefix(layer_prefix(self.model, 0)[:-1]).split(".")[0])

    def fisher_data(self, count, seed):
        return torch.cat(self.calibration).to(self.device), None

    def remaining(self):
        if "pruned_coordinates" in self.extra:
            return self.masked_remaining()
        current = parameter_count(self.model, self.layers_count, self.names, nonzero=True)
        current += sum(int(torch.count_nonzero(module.weight)) for module in self.vocabulary.values())
        return self.total - (self.initial_nonzero - current)

    def inference_inputs(self, batch_size):
        loader = DataLoader(TensorDataset(torch.cat(self.splits["reporting"])), batch_size=batch_size,
                            generator=torch.Generator().manual_seed(0))
        (ids,) = next(iter(loader))
        return (ids,), {"use_cache": False}

    def losses(self, split):
        return language_losses(self.model, self.splits[split], self.sampling.evaluation_batch_size)

    def split_metadata(self, split):
        return dict(self.metadata[split])

    def prepare(self, index):
        """Load initial calibration data on first use."""
        return self.draw(0) if self.calibration is None else {}

    def draw(self, index):
        sampling, started = self.sampling, time.perf_counter()
        count = max(sampling.calibration_sequences, sampling.b_sequences)
        context = max(sampling.context, sampling.b_context)
        pool = calibration_tokens(self.tokenizer, sampling.dataset, count, context, sampling.seed + index)
        self.calibration = [value[:, :sampling.context] for value in pool[:sampling.calibration_sequences]]
        self.b_sequences = [value[:, :sampling.b_context] for value in pool[:sampling.b_sequences]]
        return {"calibration_seed": sampling.seed + index, "calibration_sampling_seconds": time.perf_counter() - started}
