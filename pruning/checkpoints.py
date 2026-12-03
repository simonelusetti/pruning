"""Bare pruning-state artifacts; inference compaction never replaces the saved model."""
from __future__ import annotations

from pathlib import Path

import torch
from pruning.compat.pytorch import load_checkpoint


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
