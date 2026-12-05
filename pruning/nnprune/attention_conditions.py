"""Finite parameter identities and their function-preserving attention rewrites."""
from __future__ import annotations

import torch
from pruning.nnprune.structures import Assignment, FixedCondition, CanonicalRewrite, Bilinear, QueryBias


def _basis(value):
    _, vectors = torch.linalg.eigh(value.double() @ value.double().T)
    return vectors.to(value)


def _split(left, right):
    difference = left.double() @ left.double().T - right.double() @ right.double().T
    values, vectors = torch.linalg.eigh(difference)
    count = int(values.gt(0).sum().clamp(1, len(values) - 1))
    return vectors.to(left), count


def attention_rewrites(parameters, group):
    """Construct sufficient realizations; these are not global solutions of the nonlinear nearest-point problem."""
    q, k, v, o = names = group.names
    fan, width = parameters[o].shape[0], parameters[q].shape[0]
    rows = torch.arange(width, device=parameters[q].device).view(group.heads, -1)

    def make(kind, index, assignments, *, left=None, right=None):
        empty = parameters[q].new_empty((len(index), 0)).cpu()
        effect = (QueryBias(names, index.cpu()) if kind == 'query_bias' else
                  Bilinear(names, index.cpu(), 'value' if kind.startswith('value') else 'score',
                           empty if left is None else left.cpu(), empty if right is None else right.cpu()))
        return CanonicalRewrite(kind, (FixedCondition(tuple(assignments)),), effect)

    for index in rows:
        value, output = parameters[v][index], parameters[o][:, index]
        if len(index) > 1:
            # A null product can preserve nonzero factors by assigning them complementary feature subspaces.
            vectors, count = _split(value[:, :fan], output.T)
            projection = vectors[:, -count:] @ vectors[:, -count:].T
            target = value.clone()
            target[:, :fan] = projection @ value[:, :fan]
            yield make("value_null", index, (Assignment(v, 0, index, target),
                       Assignment(o, 1, index, output @ (torch.eye(len(index), device=output.device, dtype=output.dtype) - projection))),
                       left=vectors[:, -count:], right=vectors[:, :-count])
            basis = _basis(value[:, :fan])
            direction = basis[:, :1]
            target = value.clone()
            target[:, :fan] -= direction @ (direction.T @ value[:, :fan])
            yield make("value_rank", index, (Assignment(v, 0, index, target),), right=direction)
            basis = _basis(output.T)
            direction = basis[:, :1]
            target = output - (output @ direction) @ direction.T
            yield make("value_rank", index, (Assignment(o, 1, index, target),), left=direction)
        if group.rotary:
            continue
        query, key = parameters[q][index], parameters[k][index]
        if len(index) > 1:
            vectors, count = _split(query, key[:, :fan])
            projection = vectors[:, -count:] @ vectors[:, -count:].T
            target = key.clone()
            target[:, :fan] -= projection @ key[:, :fan]
            yield make("query_key_null", index, (Assignment(q, 0, index, projection @ query),
                       Assignment(k, 0, index, target)), left=vectors[:, :-count], right=vectors[:, -count:])
            basis = _basis(query)
            direction = basis[:, :1]
            target = query - direction @ (direction.T @ query)
            yield make("query_key_rank", index, (Assignment(q, 0, index, target),), left=direction)
            basis = _basis(key[:, :fan])
            direction = basis[:, :1]
            target = key.clone()
            target[:, :fan] -= direction @ (direction.T @ key[:, :fan])
            yield make("query_key_rank", index, (Assignment(k, 0, index, target),), right=direction)
        if query.shape[1] > fan:
            target = query.clone()
            target[:, :fan] = 0
            bias = query[:, fan:]
            null = (torch.linalg.qr(bias, mode='complete').Q[:, 1:] if bias.ne(0).any() else
                    torch.eye(len(index), device=query.device, dtype=query.dtype))
            yield make("query_only", index, (Assignment(q, 0, index, target),), left=null)
            if bias.ne(0).any():
                target = key.clone()
                target[:, :fan] -= bias @ ((bias.T @ key[:, :fan]) / bias.square().sum())
                preserved = Assignment(q, 2, index * query.shape[1] + fan, bias.flatten())
                yield make("query_bias", index, (Assignment(k, 0, index, target), preserved))
