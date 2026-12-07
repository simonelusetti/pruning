"""Finite parameter identities and their function-preserving attention rewrites."""
from __future__ import annotations

import torch
from pruning.candidates.structures import Assignment, FixedCondition, Rewrite, Bilinear, QueryBias


def _basis(value):
    _, vectors = torch.linalg.eigh(value.double() @ value.double().T)
    return vectors.to(value)


def _split(left, right):
    difference = left.double() @ left.double().T - right.double() @ right.double().T
    values, vectors = torch.linalg.eigh(difference)
    count = int(values.gt(0).sum().clamp(1, len(values) - 1))
    return vectors.to(left), count


def attention_rewrites(parameters, group, assign):
    """Choose certificate subspaces; scoring realizes their minimum-metric assignments."""
    q, k, v, o = names = group.names
    fan, width = parameters[o].shape[0], parameters[q].shape[0]
    rows = torch.arange(width, device=parameters[q].device).view(group.heads, -1)

    def make(kind, index, assignments, *, left=None, right=None):
        empty = parameters[q].new_empty((len(index), 0)).cpu()
        effect = (QueryBias(names, index.cpu()) if kind == 'query_bias' else
                  Bilinear(names, index.cpu(), 'value' if kind.startswith('value') else 'score',
                           empty if left is None else left.cpu(), empty if right is None else right.cpu()))
        return Rewrite(kind, FixedCondition(tuple(assignments)), effect)

    for index in rows:
        value, output = parameters[v][index], parameters[o][:, index]
        if len(index) > 1:
            # A null product can preserve nonzero factors by assigning them complementary feature subspaces.
            vectors, count = _split(value[:, :fan], output.T)
            yield make("value_null", index, (assign(v, 0, index, vectors[:, :-count], fan=fan),
                       assign(o, 1, index, vectors[:, -count:])),
                       left=vectors[:, -count:], right=vectors[:, :-count])
            basis = _basis(value[:, :fan])
            direction = basis[:, :1]
            yield make("value_rank", index, (assign(v, 0, index, direction, fan=fan),), right=direction)
            basis = _basis(output.T)
            direction = basis[:, :1]
            yield make("value_rank", index, (assign(o, 1, index, direction),), left=direction)
        if group.rotary:
            continue
        query, key = parameters[q][index], parameters[k][index]
        if len(index) > 1:
            vectors, count = _split(query, key[:, :fan])
            yield make("query_key_null", index, (assign(q, 0, index, vectors[:, :-count]),
                       assign(k, 0, index, vectors[:, -count:], fan=fan)), left=vectors[:, :-count], right=vectors[:, -count:])
            basis = _basis(query)
            direction = basis[:, :1]
            yield make("query_key_rank", index, (assign(q, 0, index, direction),), left=direction)
            basis = _basis(key[:, :fan])
            direction = basis[:, :1]
            yield make("query_key_rank", index, (assign(k, 0, index, direction, fan=fan),), right=direction)
        if query.shape[1] > fan:
            target = query.clone()
            target[:, :fan] = 0
            bias = query[:, fan:]
            null = (torch.linalg.qr(bias, mode='complete').Q[:, 1:] if bias.ne(0).any() else
                    torch.eye(len(index), device=query.device, dtype=query.dtype))
            yield make("query_only", index, (Assignment(q, 0, index, target),), left=null)
            if bias.ne(0).any():
                preserved = Assignment(q, 2, index * query.shape[1] + fan, bias.flatten())
                yield make("query_bias", index, (assign(k, 0, index, bias, fan=fan), preserved))
