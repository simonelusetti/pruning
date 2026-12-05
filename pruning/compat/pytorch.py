"""Checkpoint loading across the pinned PyTorch environments."""
from __future__ import annotations

import inspect
import pickle
import types
import torch


MODULES = {
    'pruning.sharing': 'pruning.constraints',
    'pruning.structures': 'pruning.candidates.structures',
    'pruning.nnprune.sharing': 'pruning.constraints',
    'pruning.nnprune.structures': 'pruning.candidates.structures',
}


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(MODULES.get(module, module), name)


checkpoint_pickle = types.ModuleType('pickle')
checkpoint_pickle.__dict__.update(pickle.__dict__)
checkpoint_pickle.Unpickler = CheckpointUnpickler


def load_checkpoint(path, map_location="cpu"):
    """Load a trusted checkpoint in the environment defining its model classes."""
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location=map_location, pickle_module=checkpoint_pickle, **options)
