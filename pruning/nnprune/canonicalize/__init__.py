"""Function-preserving parameter rewrites. Tensor shapes and model execution graphs stay fixed."""
import hashlib
from pathlib import Path
import torch

from . import mlp, gated
from .mlp import canonicalize_linear_chain, canonicalize_mlp_tensors
from .gated import canonicalize_gated
from pruning.nnprune import network, structures
from pruning.nnprune.network import independent_linears, linear_pairs

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes() + b"".join(
    Path(module.__file__).read_bytes() for module in (mlp, gated, network, structures))).hexdigest()[:16]

__all__ = ("canonicalize_linear_chain", "canonicalize_mlp_tensors", "canonicalize_model")


@torch.no_grad()
def canonicalize_model(model):
    """Prepare an inference copy algebraically, before any module or dimension is removed."""
    pairs = list(linear_pairs(model))
    while True:
        changed = False
        for modules, names, activations in pairs:
            changed |= canonicalize_linear_chain([modules[name] for name in names], activations)
        if not changed:
            break
    independent = independent_linears(model)
    for block in model.modules():
        if all(hasattr(block, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn")):
            gate, up, down = block.gate_proj, block.up_proj, block.down_proj
            if (independent(gate, up, down) and all(layer.bias is None for layer in (gate, up, down))
                    and bool(block.act_fn(gate.weight.new_zeros(1)).eq(0).all())):
                canonicalize_gated(gate.weight, up.weight, down.weight)
