"""Dense/sparse tensor storage accounting and CSR execution."""
from __future__ import annotations

from collections import Counter
import math
import torch
from torch import nn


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
    def __init__(self, linear, storage=None, *, direct_output=True):
        super().__init__()
        self.storage = storage if storage is not None else CSRWeight(linear.weight)
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.nnz = self.weight._nnz()
        self.direct_output = direct_output

    @property
    def weight(self):
        return self.storage.weight

    def forward(self, inputs):
        shape = (*inputs.shape[:-1], self.out_features)
        if not self.nnz:
            output = inputs.new_zeros(shape)
        else:
            flat = inputs.reshape(math.prod(inputs.shape[:-1]), self.in_features)
            if self.direct_output:
                output = inputs.new_empty((len(flat), self.out_features))
                # Write through a transposed view: materializing then transposing duplicates full vocabulary logits.
                target = output.t()
                torch.addmm(target, self.weight, flat.t(), beta=0, out=target)
                output = output.reshape(shape)
            else:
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
    supported, direct, converted, fallback, storage = {}, {}, 0, {}, {}

    def convert(module):
        nonlocal converted
        candidate = type(module) in (nn.Linear, nn.Embedding) and uses[id(module)] <= 1
        candidate &= not isinstance(module, nn.Embedding) or module.max_norm is None
        if candidate:
            siblings = owners[id(module.weight)]
            candidate = len(siblings) == 1 or (
                         all(type(sibling) in (nn.Linear, nn.Embedding) for sibling in siblings) and
                         all(uses[id(sibling)] <= 1 and (not isinstance(sibling, nn.Embedding) or sibling.max_norm is None)
                             for sibling in siblings))
        if candidate:
            dtype = module.weight.dtype
            if dtype not in supported:
                try:
                    sample = torch.eye(2, device=device, dtype=dtype).to_sparse_csr()
                    values = torch.ones((2, 2), device=device, dtype=dtype)
                    torch.sparse.mm(sample, values)
                    supported[dtype] = True
                    try:
                        target = torch.empty_like(values).t()
                        torch.addmm(target, sample, values, beta=0, out=target)
                        direct[dtype] = True
                    except (RuntimeError, NotImplementedError):
                        direct[dtype] = False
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
                    return (CSRLinear(module, storage[key], direct_output=direct[dtype]) if type(module) is nn.Linear else
                            CSREmbedding(module, storage[key]))
        for name, child in list(module.named_children()):
            module.add_module(name, convert(child))
        return module

    result = convert(model)
    return result, {"csr_layers": converted, "dense_fallback": fallback,
                    'csr_output_layout': {str(dtype): 'direct' if value else 'transposed-copy' for dtype, value in direct.items()}}
