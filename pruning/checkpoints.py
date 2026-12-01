"""Model artifacts independent of the inference compaction backend."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch


def save_model(model, directory, point, *, metadata=None, structure=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"point_{point:06d}.pt"
    temporary = path.with_suffix(".pt.tmp")
    try:
        # Saving the module preserves resized layers, tied weights and native custom modules.
        torch.save({"format_version": 1, "torch_version": str(torch.__version__),
                    "model": model, "structure": structure, "metadata": metadata or {}}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_checkpoint(path, map_location="cpu"):
    """Load a trusted project checkpoint in the environment that defines its model classes."""
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location=map_location, **options)
