"""Dictionary storage for equal affine blocks; inference indices and dictionaries count toward memory."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import torch
from torch import nn
from torch.nn import functional as F


def index_dtype(count):
    return torch.uint8 if count <= 256 else torch.int16 if count <= 32768 else torch.int32 if count <= 2 ** 31 else torch.int64


class Dictionary(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer('values', values)


class SharedMatrix(nn.Module):
    def __init__(self, module, dictionary, index, shape, transpose):
        super().__init__()
        self.dictionary, self.shape, self.transpose = dictionary, shape, transpose
        dtype = index_dtype(len(dictionary.values))
        self.register_buffer('index', index.to(dtype))
        self.single = int(index[0]) if index.numel() == 1 else None
        self.rows = not transpose and dictionary.values.shape[1] == shape[1]
        self.embedding = isinstance(module, nn.Embedding)
        if self.embedding:
            self.num_embeddings, self.embedding_dim, self.padding_idx = module.num_embeddings, module.embedding_dim, module.padding_idx
        else:
            self.in_features, self.out_features = module.in_features, module.out_features
            self.has_bias = module.bias is not None

    def matrix(self):
        values = (self.dictionary.values[self.single] if self.single is not None else
                  self.dictionary.values.index_select(0, self.index.long()))
        values = values.reshape(self.shape)
        return values.T if self.transpose else values

    @property
    def weight(self):
        matrix = self.matrix()
        return matrix if self.embedding else matrix[:, :self.in_features]

    @property
    def bias(self):
        return self.matrix()[:, -1] if not self.embedding and self.has_bias else None

    def forward(self, inputs):
        if self.embedding:
            if self.rows:
                return self.dictionary.values[self.index[inputs].long()]
            if self.transpose:
                return self.dictionary.values[self.index.long()[:, None], inputs.reshape(1, -1)].T.reshape(
                    *inputs.shape, self.embedding_dim)
            if self.single is None:
                position = inputs[..., None] * self.embedding_dim + torch.arange(self.embedding_dim, device=inputs.device)
                return self.dictionary.values[self.index[position].long(), 0]
            return F.embedding(inputs, self.matrix(), self.padding_idx)
        if self.rows or self.transpose:
            index = self.index[:-1] if self.transpose and self.has_bias else self.index
            used, inverse = index.unique(sorted=True, return_inverse=True)
            matrix = self.dictionary.values.index_select(0, used.long())
            if self.rows:
                output = F.linear(inputs, matrix[:, :self.in_features], matrix[:, -1] if self.has_bias else None)
                return output.index_select(-1, inverse)
            values = inputs.float() if inputs.dtype in (torch.float16, torch.bfloat16) else inputs
            summed = values.new_zeros((*values.shape[:-1], len(used)))
            summed.scatter_add_(-1, inverse.expand_as(values), values)
            output = summed @ matrix.to(values.dtype)
            if self.has_bias:
                output += self.dictionary.values.index_select(0, self.index[-1:].long())[0].to(values.dtype)
            return output.to(inputs.dtype)
        matrix = self.matrix()
        return F.linear(inputs, matrix[:, :self.in_features], matrix[:, -1] if self.has_bias else None)


@torch.no_grad()
def compact_sharing(model, *, sparse):
    policy = getattr(model, '_pruning_sharing', {})
    if not policy.get('edges'):
        return model, {}
    from pruning.compaction.sparse import CSRWeight, model_bytes, storage_bytes
    from pruning.models.structure import full
    def affine(module):
        return full(module) if isinstance(module, nn.Linear) else module.weight.detach()
    named = dict(model.named_modules())
    affected = {part.name for edge in policy['edges'] for part in edge}
    rewritten = {name.rpartition('.')[0] for name in affected if name not in named and '.' in name}
    weights = {id(module._parameters['weight']) for name, module in named.items()
               if module._parameters.get('weight') is not None and
               (name in affected or any(name.startswith(prefix + '.') for prefix in rewritten))}
    owners = defaultdict(list)
    uses = Counter(id(child) for parent in model.modules() for child in parent._modules.values() if child is not None)
    modules = {}
    for name, module in model.named_modules():
        for parameter in module.parameters(recurse=False):
            owners[id(parameter)].append(name)
        if (type(module) in (nn.Linear, nn.Embedding) and id(module.weight) in weights and uses[id(module)] <= 1 and
                not (isinstance(module, nn.Embedding) and module.max_norm is not None)):
            modules[name] = module
    converted, dictionaries = 0, 0
    for layout in ('matrix', 'row', 'column', 'parameter'):
        pools = defaultdict(list)
        for name, module in modules.items():
            shape = tuple(affine(module).shape)
            if not math.prod(shape):
                continue
            key = shape if layout == 'matrix' else shape[1] if layout == 'row' else shape[0] if layout == 'column' else None
            pools[key].append(name)
        for names in pools.values():
            if any(not set(owners[id(parameter)]) <= set(names) for name in names
                   for parameter in modules[name].parameters(recurse=False)):
                continue
            matrices = [affine(modules[name]) for name in names]
            transpose = layout == 'column'
            shaped = [matrix.T.contiguous() if transpose else matrix for matrix in matrices]
            width = math.prod(shaped[0].shape) if layout == 'matrix' else 1 if layout == 'parameter' else shaped[0].shape[1]
            blocks = [value.reshape(-1, width) for value in shaped]
            values, index = torch.cat(blocks).unique(dim=0, sorted=True, return_inverse=True)
            index_bytes = torch.iinfo(index_dtype(len(values))).bits // 8
            size = values.numel() * values.element_size() + index.numel() * index_bytes
            dense = storage_bytes(parameter for name in names for parameter in modules[name].parameters())
            if sparse:
                seen, csr_size = set(), 0
                for name in names:
                    module = modules[name]
                    if id(module.weight) not in seen:
                        seen.add(id(module.weight))
                        csr_size += min(storage_bytes([module.weight]), model_bytes(CSRWeight(module.weight)))
                    if isinstance(module, nn.Linear) and module.bias is not None:
                        csr_size += storage_bytes([module.bias])
                dense = min(dense, csr_size)
            if size >= dense:
                continue
            dictionary, offset = Dictionary(values), 0
            for name, matrix, block in zip(names, shaped, blocks):
                original = modules.pop(name)
                replacement = SharedMatrix(original, dictionary, index[offset:offset + len(block)].clone(), matrix.shape, transpose)
                offset += len(block)
                parent, _, child = name.rpartition('.')
                if name:
                    model.get_submodule(parent).add_module(child, replacement)
                else:
                    model = replacement
                converted += 1
            dictionaries += 1
    return model, {'sharing_matrices': converted, 'sharing_dictionaries': dictionaries}
