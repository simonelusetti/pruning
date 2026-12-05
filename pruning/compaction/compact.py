"""Physical inference-copy compaction and lifetime management."""
from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
from pathlib import Path
import torch
from torch import nn
from pruning.models.structure import discover
from pruning.models import structure as model_structure
from pruning.compaction import attention, sharing, sparse
from pruning.compaction.attention import slice_linear

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes() + Path(model_structure.__file__).read_bytes()
                                + Path(sharing.__file__).read_bytes() + Path(sparse.__file__).read_bytes()
                                + attention.IMPLEMENTATION.encode()).hexdigest()[:16]
BACKENDS = {"csr": sparse.csr, "dense": lambda model, device: (model, {})}


def replace_module(model, name, replacement):
    if not name:
        return replacement
    parent, _, child = name.rpartition('.')
    model.get_submodule(parent).add_module(child, replacement)
    return model


@torch.no_grad()
def slim(model):
    """Shrink canonicalized groups discovered by the same adapter used during pruning."""
    chains, gated, attention_groups = discover(model)
    for names, _ in chains:
        for first, second in zip(names, names[1:]):
            incoming, outgoing = model.get_submodule(first), model.get_submodule(second)
            keep = outgoing.weight.ne(0).any(0)
            if not keep.all():
                replace_module(model, first, slice_linear(incoming, keep))
                replace_module(model, second, slice_linear(outgoing, keep, 1))
    for group in gated:
        gate, up, down = (model.get_submodule(name) for name in group.names)
        keep = down.weight.ne(0).any(0)
        if not keep.all():
            replace_module(model, group.gate, slice_linear(gate, keep))
            replace_module(model, group.up, slice_linear(up, keep))
            replace_module(model, group.down, slice_linear(down, keep, 1))
    for group in attention_groups:
        name = group.q.rpartition('.')[0]
        model = replace_module(model, name, attention.compact_attention(model.get_submodule(name), group))
    return model


@contextmanager
def inference_copy(model, device=None):
    """Offload the pruning model before allocating an inference copy; restore its devices and RNG states."""
    locations = [(module, kind, name, value.device)
                 for module in model.modules() for kind in ("_parameters", "_buffers")
                 for name, value in getattr(module, kind).items() if value is not None]
    inference = None
    devices = {value.index or 0 for _, _, _, value in locations if value.type == "cuda"}
    if device is not None and torch.device(device).type == "cuda":
        devices.add(torch.device(device).index or 0)
    try:
        model.cpu()
        with torch.random.fork_rng(devices=sorted(devices)):
            inference = copy.deepcopy(model).eval().requires_grad_(False)
            for parameter in inference.parameters():
                parameter.grad = None
            yield inference
    finally:
        if inference is not None:
            inference.cpu()
        for module, kind, name, device in locations:
            value = getattr(module, kind)[name]
            if isinstance(value, nn.Parameter):
                value.data = value.data.to(device)
                if value.grad is not None:
                    value.grad.data = value.grad.data.to(device)
            else:
                getattr(module, kind)[name] = value.to(device)


def compact(model, settings, device):
    """Lower a prepared inference copy into smaller modules and the selected weight storage format."""
    if settings.get("structural", True):
        model = slim(model)
    model, shared = sharing.compact_sharing(model, sparse=settings['backend'] == 'csr')
    model, metadata = BACKENDS[settings["backend"]](model, device)
    return model.eval().requires_grad_(False), {"backend": settings["backend"],
                                               "structural": settings.get("structural", True),
                                               **attention.metadata(model), **shared, **metadata}
