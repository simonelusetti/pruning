"""Attention calling conventions in the pinned Transformers environments."""
from __future__ import annotations

import inspect
from pathlib import Path
import hashlib
import torch

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def output_arity(module):
    return 3 if "past_key_value" in inspect.signature(module.forward).parameters else 2


def attention_output(value, arity):
    return (value, None, None) if arity == 3 else (value, None)


def check_uncached(past_key_values, options):
    if past_key_values is not None or options.get("past_key_value") is not None or options.get("use_cache", False):
        raise ValueError("Compacted attention requires use_cache=False and no past key/value cache")
    if options.get("key_value_states") is not None:
        raise ValueError("Compacted attention supports self-attention only")


def rotary_embeddings(rotary, hidden, position_ids):
    if position_ids is None:
        position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
    if "seq_len" in inspect.signature(rotary.forward).parameters:
        cos, sin = rotary(hidden, seq_len=int(position_ids.max()) + 1)
        while cos.ndim > 2:
            cos, sin = cos.squeeze(0), sin.squeeze(0)
        return cos[position_ids], sin[position_ids]
    return rotary(hidden, position_ids)
