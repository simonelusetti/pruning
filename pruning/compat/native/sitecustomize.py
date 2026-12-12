"""Resolve the requested corpus explicitly for legacy dataset libraries against the current Hub layout."""
import functools
import json
import os

import datasets

_load_dataset = datasets.load_dataset
_sources = json.loads(os.environ.get("PRUNING_NATIVE_DATA_SOURCES", "{}"))


@functools.wraps(_load_dataset)
def load_dataset(path, *args, **kwargs):
    # Legacy auto-parquet discovery can silently combine WikiText configurations and pick WikiText-103.
    if path in {"wikitext", "Salesforce/wikitext"} and "wikitext" in _sources:
        name = args[0] if args else kwargs.pop("name", None)
        if name != "wikitext-2-raw-v1":
            raise ValueError(f"Native baselines require wikitext-2-raw-v1, got {name!r}")
        source = _sources["wikitext"]
        base = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
        files = {split: f"{base}/{split}-00000-of-00001.parquet" for split in ("train", "test", "validation")}
        kwargs.pop("revision", None)
        kwargs["data_files"] = files
        return _load_dataset("parquet", name=name, **kwargs)
    if path in _sources:
        source = _sources[path]
        path = source["repo"]
        kwargs.setdefault("revision", source["revision"])
    # C4's Hub metadata lists other splits even when the original program requests one explicit shard.
    kwargs.setdefault("verification_mode", "no_checks")
    return _load_dataset(path, *args, **kwargs)


datasets.load_dataset = load_dataset

if os.environ.get("PRUNING_NATIVE_PROGRAM") == "osscar":
    from transformers import AutoTokenizer
    _load_tokenizer = AutoTokenizer.from_pretrained

    @functools.wraps(_load_tokenizer)
    def load_tokenizer(*args, **kwargs):
        kwargs["cache_dir"] = os.environ["TRANSFORMERS_CACHE"]
        return _load_tokenizer(*args, **kwargs)

    AutoTokenizer.from_pretrained = load_tokenizer

if os.environ.get("PRUNING_NATIVE_PROGRAM") == "sparsegpt":
    import torch
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    _llama_layer_forward = LlamaDecoderLayer.forward

    @functools.wraps(_llama_layer_forward)
    def llama_layer_forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, *args, **kwargs):
        if position_ids is None:
            offset = past_key_value[0].shape[-2] if past_key_value is not None else 0
            position_ids = torch.arange(offset, offset + hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        return _llama_layer_forward(self, hidden_states, attention_mask=attention_mask,
                                    position_ids=position_ids, past_key_value=past_key_value, *args, **kwargs)

    LlamaDecoderLayer.forward = llama_layer_forward
