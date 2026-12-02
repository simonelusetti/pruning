"""Inference representations. Backends change storage and execution, never the pruning decisions."""
from __future__ import annotations

import copy
import hashlib
from collections import Counter
from contextlib import contextmanager
import math
from pathlib import Path

import torch
from torch import nn

from pruning.nnprune.canonicalize.mlp import canonicalize_linear_chain

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def tensor_storage(tensor):
    if tensor.layout == torch.sparse_coo:
        return (tensor._values(), tensor._indices())
    if tensor.layout in (torch.sparse_csr, getattr(torch, "sparse_bsr", None)):
        return (tensor.values(), tensor.crow_indices(), tensor.col_indices())
    if tensor.layout in (getattr(torch, "sparse_csc", None), getattr(torch, "sparse_bsc", None)):
        return (tensor.values(), tensor.ccol_indices(), tensor.row_indices())
    if tensor.layout != torch.strided:
        raise ValueError(f"Storage accounting unavailable for {tensor.layout}")
    return (tensor,)


def storage_bytes(tensors):
    seen, size = set(), 0
    for tensor in tensors:
        if not torch.is_tensor(tensor):
            continue
        for part in tensor_storage(tensor):
            storage = part.untyped_storage() if hasattr(part, "untyped_storage") else part.storage()
            key = (str(part.device), storage.data_ptr())
            if key not in seen:
                seen.add(key)
                size += storage.nbytes() if hasattr(storage, "nbytes") else storage.size() * part.element_size()
    return size


def model_bytes(model):
    return storage_bytes([*model.parameters(), *model.buffers()])


def silent(module):
    return module.weight.eq(0).all(1) & (module.bias.eq(0) if module.bias is not None else True)


@torch.no_grad()
def shrink_linear(module, keep, dim):
    keep = keep.cpu()
    weight = module.weight.cpu()
    weight = weight[keep] if dim == 0 else weight[:, keep]
    bias = module.bias if module.bias is None or dim == 1 else module.bias.cpu()[keep]
    smaller = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, dtype=weight.dtype)
    smaller.weight.copy_(weight)
    if bias is not None:
        smaller.bias.copy_(bias)
    return smaller


@torch.no_grad()
def compact_chain(container, indices, activations=None):
    activations = activations or [torch.relu] * (len(indices) - 1)
    canonicalize_linear_chain([container[index] for index in indices], activations)
    for first, second in zip(indices, indices[1:]):
        keep = ~container[second].weight.eq(0).all(0)
        if not keep.all():
            device = keep.device
            container[first] = shrink_linear(container[first], keep, 0)
            container[second] = shrink_linear(container[second], keep, 1)
            container[first].to(device)
            container[second].to(device)


@torch.no_grad()
def _slim_pass(model):
    activations = (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU, nn.LeakyReLU, nn.Identity)
    owners = Counter(id(parameter) for module in model.modules() for parameter in module.parameters(recurse=False))
    uses = Counter(id(child) for module in model.modules() for child in module._modules.values() if child is not None)

    def independent(*layers):
        return all(type(layer) is nn.Linear and uses[id(layer)] <= 1 and
                   all(owners[id(parameter)] == 1 for parameter in layer.parameters()) for layer in layers)

    for block in list(model.modules()):
        if isinstance(block, nn.Sequential):
            layers = block._modules
            keys = list(layers)
            for left, middle, right in zip(keys, keys[1:], keys[2:]):
                if independent(layers[left], layers[right]) and isinstance(layers[middle], activations):
                    compact_chain(layers, [left, right], [layers[middle]])
        elif all(hasattr(block, key) for key in ("fc1", "fc2", "activation_fn")):
            if independent(block.fc1, block.fc2):
                compact_chain(block._modules, ["fc1", "fc2"], [block.activation_fn])
        elif all(hasattr(block, key) for key in ("gate_proj", "up_proj", "down_proj", "act_fn")):
            gate, up, down = block.gate_proj, block.up_proj, block.down_proj
            if not independent(gate, up, down):
                continue
            dead = down.weight.eq(0).all(0) | silent(up)
            if bool(block.act_fn(gate.weight.new_zeros(1)).eq(0).all()):
                dead |= silent(gate)
            if dead.any():
                block.gate_proj = shrink_linear(gate, ~dead, 0)
                block.up_proj = shrink_linear(up, ~dead, 0)
                block.down_proj = shrink_linear(down, ~dead, 1)
    return model


def slim(model):
    """Conservative MLP surgery to a fixed point; residual widths and attention coordinates are preserved."""
    while True:
        before = sum(parameter.numel() for parameter in model.parameters())
        _slim_pass(model)
        if sum(parameter.numel() for parameter in model.parameters()) == before:
            return model


class CSRWeight(nn.Module):
    def __init__(self, tensor):
        super().__init__()
        weight = tensor.detach().to_sparse_csr()
        index_dtype = torch.int32 if max(*weight.shape, weight._nnz()) < 2 ** 31 else torch.int64
        self.register_buffer("weight", torch.sparse_csr_tensor(
            weight.crow_indices().to(index_dtype), weight.col_indices().to(index_dtype),
            weight.values(), size=weight.shape))

    def _apply(self, function, recurse=True):
        # The shared module preserves aliases; old native runtimes need component-wise transfers.
        weight = self.weight
        self.weight = torch.sparse_csr_tensor(function(weight.crow_indices()), function(weight.col_indices()),
                                              function(weight.values()), size=weight.shape)
        return self


class CSRLinear(nn.Module):
    def __init__(self, linear, storage=None):
        super().__init__()
        self.storage = storage if storage is not None else CSRWeight(linear.weight)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.nnz = self.weight._nnz()

    @property
    def weight(self):
        return self.storage.weight

    def forward(self, inputs):
        shape = (*inputs.shape[:-1], self.out_features)
        if not self.nnz:
            output = inputs.new_zeros(shape)
        else:
            flat = inputs.reshape(math.prod(inputs.shape[:-1]), self.in_features)
            # Match dense Linear's layout so downstream fused attention kernels remain eligible.
            output = torch.sparse.mm(self.weight, flat.t()).t().contiguous().reshape(shape)
        return output if self.bias is None else output + self.bias

    def inference_flops(self, inputs):
        return 2 * math.prod(inputs.shape[:-1]) * self.nnz


class CSREmbedding(nn.Module):
    def __init__(self, embedding, storage):
        super().__init__()
        self.storage = storage
        self.num_embeddings, self.embedding_dim = embedding.num_embeddings, embedding.embedding_dim
        self.padding_idx = embedding.padding_idx

    @property
    def weight(self):
        return self.storage.weight

    def forward(self, inputs):
        ids = inputs.reshape(-1)
        crow = self.weight.crow_indices()
        starts = crow[ids].long()
        lengths = (crow[ids + 1] - crow[ids]).long()
        rows = torch.arange(len(ids), device=ids.device).repeat_interleave(lengths)
        offsets = torch.arange(len(rows), device=ids.device) - (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
        positions = starts[rows] + offsets
        columns = self.weight.col_indices()[positions].long()
        output = self.weight.values().new_zeros((len(ids), self.embedding_dim))
        output[rows, columns] = self.weight.values()[positions]
        return output.reshape(*inputs.shape, self.embedding_dim)

    def inference_flops(self, inputs):
        return 0


@torch.no_grad()
def csr(model, device):
    owners = {}
    for module in model.modules():
        for parameter in module.parameters(recurse=False):
            owners.setdefault(id(parameter), []).append(module)
    uses = Counter(id(child) for module in model.modules() for child in module._modules.values() if child is not None)
    supported, converted, fallback, storage = {}, 0, {}, {}

    def convert(module):
        nonlocal converted
        candidate = type(module) in (nn.Linear, nn.Embedding) and uses[id(module)] <= 1
        candidate &= not isinstance(module, nn.Embedding) or module.max_norm is None
        if candidate:
            siblings = owners[id(module.weight)]
            candidate = len(siblings) == 1 or (len(siblings) == 2 and
                         {type(sibling) for sibling in siblings} == {nn.Linear, nn.Embedding} and
                         all(uses[id(sibling)] <= 1 and (not isinstance(sibling, nn.Embedding) or sibling.max_norm is None)
                             for sibling in siblings))
        if candidate:
            dtype = module.weight.dtype
            if dtype not in supported:
                try:
                    sample = torch.sparse_csr_tensor(torch.tensor([0, 1], device=device, dtype=torch.int32),
                                                     torch.tensor([0], device=device, dtype=torch.int32),
                                                     torch.ones(1, device=device, dtype=dtype), size=(1, 1))
                    torch.sparse.mm(sample, torch.ones((1, 1), device=device, dtype=dtype))
                    supported[dtype] = True
                except (RuntimeError, NotImplementedError) as error:
                    supported[dtype] = False
                    fallback[str(dtype)] = str(error).splitlines()[0]
            if supported[dtype]:
                key = id(module.weight)
                if key not in storage:
                    sparse = CSRWeight(module.weight)
                    storage[key] = sparse if model_bytes(sparse) < storage_bytes([module.weight]) else None
                if storage[key] is not None:
                    converted += 1
                    return (CSRLinear(module, storage[key]) if type(module) is nn.Linear else
                            CSREmbedding(module, storage[key]))
        for name, child in list(module.named_children()):
            module.add_module(name, convert(child))
        return module

    return convert(model), {"csr_layers": converted, "dense_fallback": fallback}


# A backend accepts a CPU model and its explicit inference device and returns (model, representation metadata).
BACKENDS = {"csr": csr, "dense": lambda model, device: (model, {})}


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
    if settings.get("structural", True):
        model = slim(model)
    model, metadata = BACKENDS[settings["backend"]](model, device)
    return model.eval().requires_grad_(False), {"backend": settings["backend"],
                                               "structural": settings.get("structural", True), **metadata}
