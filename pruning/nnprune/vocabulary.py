"""Diagonal vocabulary factors with dense hidden factors; shared lookup/head weights form one block."""
from __future__ import annotations

import torch
from torch import nn


class VocabularyModule(nn.Module):
    def __init__(self, embedding=None, head=None):
        super().__init__()
        if head is not None and head.bias is not None:
            raise ValueError("Vocabulary curvature currently requires a bias-free output head")
        self.embedding, self.head = embedding, head
        if embedding is not None and head is not None and embedding.weight is not head.weight:
            raise ValueError("A shared vocabulary block needs the same parameter object")
        self.bias = None
        self.out_features, self.in_features = self.weight.shape

    @property
    def weight(self):
        return (self.embedding if self.embedding is not None else self.head).weight

    def roles(self):
        return [(role, module) for role, module in (("embedding", self.embedding), ("head", self.head)) if module is not None]


def vocabulary_modules(model):
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    names = {id(module): name for name, module in model.named_modules()}
    if embedding.weight is head.weight:
        return {names[id(embedding)]: VocabularyModule(embedding, head)}
    return {names[id(embedding)]: VocabularyModule(embedding=embedding),
            names[id(head)]: VocabularyModule(head=head)}


def damp(factor, amount):
    diagonal = factor if factor.ndim == 1 else factor.diagonal()
    diagonal.add_(amount * diagonal.mean().clamp_min(torch.finfo(factor.dtype).eps))
    return factor


class VocabularyStatistics:
    def __init__(self, module, dtype):
        self.module, self.dtype = module, dtype
        self.data = {}
        for role, _ in module.roles():
            hidden = module.weight.new_zeros((module.in_features,) * 2, dtype=dtype)
            vocabulary = module.weight.new_zeros(module.out_features, dtype=dtype)
            self.data[role] = [hidden, vocabulary, 0, 0]

    def input(self, role, value, scale):
        hidden, vocabulary, _, _ = self.data[role]
        if role == "embedding":
            indices = value.reshape(-1)
            weights = scale.square().reshape(-1, *([1] * (value.ndim - 1))).expand_as(value).reshape(-1).to(self.dtype)
            padding = self.module.embedding.padding_idx
            keep = indices.ne(padding) if padding is not None else torch.ones_like(indices, dtype=torch.bool)
            vocabulary.add_(torch.bincount(indices[keep], weights=weights[keep], minlength=len(vocabulary)))
            self.data[role][2] += len(indices)
        else:
            value = (value.detach() * scale.reshape(-1, *([1] * (value.ndim - 1)))).reshape(-1, value.shape[-1]).to(self.dtype)
            hidden.addmm_(value.T, value)
            self.data[role][2] += len(value)

    def gradient(self, role, value):
        hidden, vocabulary, _, _ = self.data[role]
        if role == "embedding":
            hidden.addmm_(value.T, value)
        else:
            vocabulary.add_(value.square().sum(0))
        self.data[role][3] += len(value)

    def factors(self, settings):
        result = []
        for role, _ in self.module.roles():
            hidden, vocabulary, count_a, count_b = self.data[role]
            if not count_a or not count_b:
                raise ValueError(f"No vocabulary curvature observations for {role}")
            hidden.div_(count_b if role == "embedding" else count_a)
            vocabulary.div_(count_a if role == "embedding" else count_b)
            result.extend((damp(hidden, settings.b_damping if role == "embedding" else settings.a_damping),
                           damp(vocabulary, settings.a_damping if role == "embedding" else settings.b_damping)))
        return tuple(result)


class VocabularyCurvature:
    """Sum_v 0.5 delta_v' (sum_k b_k[v] A_k) delta_v, with no vocabulary-square storage."""
    def __init__(self, factors, live=None, inverses=False):
        self.factors = factors
        self.basis = self.eigenvalues = self.weights = self.keep_rows = None
        if not inverses:
            return
        keep = torch.ones(factors[0].shape[0], dtype=torch.bool, device=factors[0].device) if live is None else live.any(0)
        index = keep.nonzero().flatten()
        self.keep_rows = None if live is None else live.any(1)
        self.basis = factors[0].new_zeros((len(keep), len(index)))
        if not len(index):
            self.eigenvalues = factors[0].new_empty(0)
            return
        first = factors[0][index][:, index]
        chol = torch.linalg.cholesky(first)
        if len(factors) == 4:
            other = factors[2][index][:, index]
            whitened = torch.linalg.solve_triangular(chol, other, upper=False)
            whitened = torch.linalg.solve_triangular(chol, whitened.T, upper=False).T
            self.eigenvalues, vectors = torch.linalg.eigh((whitened + whitened.T) / 2)
            self.eigenvalues.clamp_min_(0)
        else:
            self.eigenvalues = first.new_zeros(len(index))
            vectors = torch.eye(len(index), dtype=first.dtype, device=first.device)
        self.basis[index] = torch.linalg.solve_triangular(chol.T, vectors, upper=True)

    def product(self, value):
        return sum((value @ a) * b[:, None] for a, b in zip(self.factors[::2], self.factors[1::2]))

    def diagonal(self):
        return sum(b[:, None] * a.diagonal()[None] for a, b in zip(self.factors[::2], self.factors[1::2]))

    def inverse_weights(self):
        if self.weights is None:
            denominator = self.factors[1][:, None].expand(-1, len(self.eigenvalues))
            if len(self.factors) == 4:
                denominator = denominator + self.factors[3][:, None] * self.eigenvalues[None]
            self.weights = denominator.reciprocal()
            if self.keep_rows is not None:
                self.weights.masked_fill_(~self.keep_rows[:, None], 0)
        return self.weights

    def inverse_diagonal(self):
        return self.inverse_weights() @ self.basis.square().T

    def precondition(self, value):
        return ((value @ self.basis) * self.inverse_weights()) @ self.basis.T
