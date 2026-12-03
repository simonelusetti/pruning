"""Checkpoint loading across the pinned PyTorch environments."""
from __future__ import annotations

import inspect
import torch


def load_checkpoint(path, map_location="cpu"):
    """Load a trusted checkpoint in the environment defining its model classes."""
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location=map_location, **options)
