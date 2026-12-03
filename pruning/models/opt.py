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
from pruning.nnprune.vocabulary import vocabulary_modules


def linear_layers(module: nn.Module) -> dict[str, nn.Linear]:
    return {name: child for name, child in module.named_modules()
            if isinstance(child, nn.Linear)}


def decoder_layers(model):
    return model.model.decoder.layers if model.config.model_type == "opt" else model.model.layers


def layer_prefix(model, index):
    return f"model.decoder.layers.{index}" if model.config.model_type == "opt" else f"model.layers.{index}"


class StopCapture(Exception):
    pass


def selected_names(layer, selection):
    names = tuple(linear_layers(layer))
    if selection == "all":
        return names
    requested = tuple(value.strip() for value in selection.split(",") if value.strip())
    missing = set(requested) - set(names)
    if missing:
        raise ValueError(f"unknown linear modules: {sorted(missing)}")
    return requested


@torch.inference_mode()
def capture_first_inputs(model, sequences):
    layers = decoder_layers(model)
    original = layers[0]
    hidden, kwargs = [], []
    device = next(model.parameters()).device

    class Catcher(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, values, **arguments):
            hidden.append(values.detach().cpu())
            kwargs.append({key: (tuple(item.detach().cpu() for item in value) if isinstance(value, tuple) else
                                 value.detach().cpu() if torch.is_tensor(value) else value)
                           for key, value in arguments.items()})
            raise StopCapture

    layers[0] = Catcher(original)
    try:
        for sequence in sequences:
            try:
                model(sequence.to(device), use_cache=False)
            except StopCapture:
                pass
    finally:
        layers[0] = original
    return torch.cat(hidden), kwargs


def forward_layer(layer, hidden, kwargs, batch_size=1):
    """Replay OPT windows with shared head masks and cache positions."""
    device = next(layer.parameters()).device
    output = torch.empty_like(hidden)
    with torch.inference_mode():
        batches = DataLoader(TensorDataset(hidden, torch.arange(len(hidden))), batch_size=batch_size)
        for values, indices in batches:
            group = [kwargs[index] for index in indices.tolist()]
            arguments = {}
            for key, value in group[0].items():
                if torch.is_tensor(value):
                    if key in {"attention_mask", "position_ids"}:
                        value = torch.cat([item[key] for item in group])
                    value = value.to(device)
                elif isinstance(value, tuple):
                    value = tuple(torch.cat([item[key][index] for item in group]).to(device) for index in range(len(value)))
                arguments[key] = value
            result = layer(values.to(device), **arguments)
            result = result[0] if isinstance(result, tuple) else result
            output[indices] = result.cpu()
    return output


def parameter_count(model, layers_count, names):
    return sum(module.weight.numel() +
               (module.bias.numel() if module.bias is not None else 0)
               for layer in decoder_layers(model)[:layers_count]
               for name, module in linear_layers(layer).items() if name in names)


def nonzero_count(model, layers_count, names):
    return sum(int(torch.count_nonzero(module.weight)) +
               (int(torch.count_nonzero(module.bias)) if module.bias is not None else 0)
               for layer in decoder_layers(model)[:layers_count]
               for name, module in linear_layers(layer).items() if name in names)


def language_splits(cfg, tokenizer, max_positions):
    """Selection, validation, and reporting token windows shared by every method on a language benchmark."""
    sampling = cfg.sampling
    for context in (sampling.context, sampling.b_context, sampling.selection_context, sampling.heldout_context):
        if not 2 <= context <= max_positions:
            raise ValueError("context length is outside the model's position limits")
    if sampling.heldout_sequences < 2 or (cfg.validation and sampling.selection_sequences < 2):
        raise ValueError("evaluation and enabled selection checks require at least two sequences")
    splits, metadata = {}, {}
    candidate_data = cfg.benchmark.get("selection_dataset", sampling.dataset)
    for name, count, context, seed, dataset, offset in (
            ("selection", sampling.candidate_sequences, sampling.selection_context,
             sampling.candidate_seed, candidate_data, cfg.benchmark.get("candidate_offset", 0)),
            ("validation", sampling.selection_sequences if cfg.validation else 0,
             sampling.selection_context, sampling.selection_seed, candidate_data,
             cfg.benchmark.get("selection_offset", sampling.candidate_sequences if cfg.branch.name == "classic" else 0)),
            ("reporting", sampling.heldout_sequences, sampling.heldout_context,
             sampling.heldout_seed, cfg.benchmark.get("reporting_dataset", sampling.dataset), 0)):
        if name == "selection" and (cfg.branch.name != "classic" or cfg.protocol.candidate_selection != "loss"):
            count = 0
        if count and dataset.endswith("_test"):
            corpus = dataset.removesuffix("_test")
            ids = (wikitext_test_tokens(tokenizer, cfg.benchmark.get("evaluation_tokens", 32768))
                   if corpus == "wikitext2" else official_test_tokens(tokenizer, corpus, context))
            count = ids.shape[1] // context
            splits[name] = list(ids[:, :count * context].reshape(count, context).unsqueeze(1))
        else:
            splits[name] = selection_sequences(tokenizer, dataset, context, offset, count, seed) if count else None
        metadata[name] = {"dataset": dataset, "seed": seed, "count": count, "seqlen": context, "offset": offset}
    return splits, metadata


class OptProblem(TorchProblem):
    def __init__(self, cfg, options):
        self.cfg, self.sampling = cfg, cfg.sampling
        self.device = torch.device(cfg.runtime.device)
        if cfg.benchmark.name == "opt_cpu" and self.device.type != "cpu":
            raise ValueError("opt_cpu retains the CPU baseline protocol")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.benchmark.model, cache_dir=MODEL_CACHE,
                                                       use_fast=cfg.benchmark.get("tokenizer_fast", False))
        super().__init__(AutoModelForCausalLM.from_pretrained(
            cfg.benchmark.model, cache_dir=MODEL_CACHE, dtype=cfg.benchmark.dtype).to(self.device).eval())
        self.model.config.use_cache = False
        if self.model.config.model_type not in {"opt", "llama"}:
            raise ValueError("Language pruning supports OPT and LLaMA models")
        self.snapshot_device = cfg.runtime.get("snapshot_device")
        layers = decoder_layers(self.model)
        self.layers_count = min(cfg.benchmark.max_layers, len(layers))
        self.names = selected_names(layers[0], options.get("modules", "all"))
        self.accounting_names = selected_names(layers[0],
                                              options.get("accounting_modules", options.get("modules", "all")))
        if not set(self.names) <= set(self.accounting_names):
            raise ValueError("accounting_modules must include every pruned module")
        self.total = parameter_count(self.model, self.layers_count, self.accounting_names)
        self.initial_nonzero = nonzero_count(self.model, self.layers_count, self.names)
        self.vocabulary = {}
        if cfg.branch.name in {"singular", "joint_submodular"} and cfg.branch.get("embedding_head", True):
            if cfg.branch.unit == "neuron":
                raise ValueError("embedding_head needs scalar candidates; disable it for unit=neuron")
            self.vocabulary = vocabulary_modules(self.model)
            self.total += sum(module.weight.numel() for module in self.vocabulary.values())
            self.initial_nonzero += sum(int(torch.count_nonzero(module.weight)) for module in self.vocabulary.values())
        self.splits, self.metadata = language_splits(cfg, self.tokenizer, self.model.config.max_position_embeddings)
        self.calibration = self.b_sequences = None
        self.draws = self.estimates = 0

    def linear_chains(self):
        from pruning.nnprune.network import LinearChain
        if self.model.config.model_type == "llama":
            return []
        return [LinearChain((f"model.decoder.layers.{index}.fc1.weight", f"model.decoder.layers.{index}.fc2.weight"),
                            (f"model.decoder.layers.{index}.fc1.bias", f"model.decoder.layers.{index}.fc2.bias"),
                            (layer.activation_fn,))
                for index, layer in enumerate(self.model.model.decoder.layers[:self.layers_count])]

    def gated_groups(self):
        from pruning.nnprune.canonicalize.gated import GatedGroup
        if self.model.config.model_type != "llama":
            return []
        for layer in decoder_layers(self.model)[:self.layers_count]:
            if not bool(layer.mlp.act_fn(layer.mlp.gate_proj.weight.new_zeros(1)).eq(0).all()):
                raise ValueError("Gated canonicalization requires activation(0)=0")
        return [GatedGroup(*(f"model.layers.{index}.mlp.{name}" for name in ("gate_proj", "up_proj", "down_proj")))
                for index in range(self.layers_count)]

    def attention_groups(self):
        from pruning.nnprune.canonicalize.attention import AttentionGroup
        config, llama = self.model.config, self.model.config.model_type == "llama"
        if getattr(config, "num_key_value_heads", config.num_attention_heads) != config.num_attention_heads:
            raise ValueError("Attention canonicalization needs one key/value head per query head")
        names = ("q_proj", "k_proj", "v_proj", "o_proj" if llama else "out_proj")
        return [AttentionGroup(*(f"{layer_prefix(self.model, index)}.self_attn.{name}" for name in names),
                               config.num_attention_heads, llama) for index in range(self.layers_count)]

    def attention_constants(self, group):
        layer = decoder_layers(self.model)[self.module_group(group.q)]
        if not group.rotary and not layer.do_layer_norm_before:
            return None
        norm = layer.input_layernorm if group.rotary else layer.self_attn_layer_norm
        index = norm.weight.detach().eq(0).nonzero().flatten()
        bias = getattr(norm, "bias", None)
        return index, norm.weight.detach().new_zeros(len(index)) if bias is None else bias.detach()[index]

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
        """Calibration for one curvature estimate: the whole sample, redrawn per estimate with sampling.refresh=estimate
        (the first estimate keeps the first draw). `count` and `seed` belong to supervised problems."""
        if self.sampling.refresh == "estimate":
            if self.estimates:
                self.draw(self.draws)
            self.estimates += 1
        return torch.cat(self.calibration).to(self.device), None

    def remaining(self):
        if "pruned_coordinates" in self.extra:
            if self.extra.get("pruned_coordinate_convention") == "live":
                return self.masked_remaining()
            return self.total - sum(int(mask.sum()) for mask in self.extra["pruned_coordinates"].values())
        current = nonzero_count(self.model, self.layers_count, self.names)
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
        """The first calibration draw; later draws belong to curvature estimates (see `fisher_data`)."""
        return self.draw(0) if self.calibration is None else {}

    def draw(self, index):
        sampling, started = self.sampling, time.perf_counter()
        needs_b = self.cfg.branch.get("curvature") == "kfac"
        count = max(sampling.calibration_sequences, sampling.b_sequences) if needs_b else sampling.calibration_sequences
        context = max(sampling.context, sampling.b_context) if needs_b else sampling.context
        pool = calibration_tokens(self.tokenizer, sampling.dataset, count, context, sampling.seed + index)
        self.calibration = [value[:, :sampling.context] for value in pool[:sampling.calibration_sequences]]
        self.b_sequences = [value[:, :sampling.b_context] for value in pool[:sampling.b_sequences]]
        self.draws = index + 1
        return {"calibration_seed": sampling.seed + index, "calibration_sampling_seconds": time.perf_counter() - started}
