"""Measure the untouched pretrained model in the same environment as a native baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from pruning.paths import MODEL_CACHE
from pruning.profiling import measure_model


def measure_reference(model_name, inputs, settings, device="cuda:0", attention_backend=None):
    options = {"attn_implementation": attention_backend} if attention_backend is not None else {}
    device = torch.device(device)
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=MODEL_CACHE, torch_dtype=getattr(torch, settings["profiling"]["dtype"]), **options).eval()
        result = measure_model(model, (inputs,), {"use_cache": False}, device,
                               settings["compaction"], settings["profiling"])
    result.update(reference_kind="bare_model", model=model_name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "inputs", "settings", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attention-backend")
    args = parser.parse_args()
    inputs = torch.load(args.inputs, map_location="cpu")
    result = measure_reference(args.model, inputs, json.loads(args.settings), args.device, args.attention_backend)
    Path(args.output).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
