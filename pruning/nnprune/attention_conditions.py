"""Finite parameter identities and their function-preserving attention rewrites."""
from __future__ import annotations

from functools import partial
import itertools
import torch
from pruning.nnprune.structures import Assignment, FixedCondition, CanonicalRewrite


def fold_constants(parameters, names, constant_inputs=None):
    q, k, v, o = names
    fan, width = parameters[o].shape[0], parameters[q].shape[0]
    if constant_inputs is not None:
        index, offset = constant_inputs
        for name in (q, k, v):
            value = parameters[name]
            index, offset = index.to(value.device), offset.to(value)
            if value.shape[1] > fan:
                value[:, fan].add_(value[:, index] @ offset)
                value[:, index] = 0
            elif not offset.ne(0).any():
                value[:, index] = 0
    if parameters[v].shape[1] > fan and parameters[o].shape[1] > width:
        parameters[o][:, width].add_(parameters[o][:, :width] @ parameters[v][:, fan])
        parameters[v][:, fan] = 0


def _apply(kind, names, index, parameters, basis=None):
    q, k, v, o = names
    index = index.to(parameters[q].device)
    fan, width = parameters[o].shape[0], parameters[q].shape[0]
    if kind in {"value_null", "head_cancel"}:
        if parameters[v].shape[1] > fan and parameters[o].shape[1] > width:
            parameters[o][:, width].add_(parameters[o][:, index] @ parameters[v][index, fan])
        for name in (q, k, v):
            parameters[name][index] = 0
        parameters[o][:, index] = 0
    elif kind in {"value_rank", "query_key_rank"}:
        rotation = basis.to(parameters[q])
        first, second = (v, o) if kind == "value_rank" else (q, k)
        parameters[first][index] = rotation.T @ parameters[first][index]
        if kind == "value_rank":
            parameters[second][:, index] = parameters[second][:, index] @ rotation
            last = index[-1]
            if parameters[v].shape[1] > fan and parameters[o].shape[1] > width:
                parameters[o][:, width].add_(parameters[o][:, last] * parameters[v][last, fan])
            parameters[v][last] = 0
            parameters[o][:, last] = 0
        else:
            parameters[k][index] = rotation.T @ parameters[k][index]
            parameters[q][index[-1]] = 0
            parameters[k][index[-1]] = 0
    elif kind == "head_merge":
        left, right = index.chunk(2)
        parameters[o][:, left] += parameters[o][:, right]
        parameters[o][:, right] = 0
        for name in (q, k, v):
            parameters[name][right] = 0
    elif kind == "query_key_null":
        parameters[q][index] = 0
        parameters[k][index] = 0
    elif kind == "query_only":
        score = parameters[k][index, :fan].T @ parameters[q][index, fan]
        parameters[q][index] = 0
        parameters[k][index] = 0
        if score.ne(0).any():
            scale = score.norm().sqrt()
            parameters[q][index[0], fan] = scale
            parameters[k][index[0], :fan] = score / scale
    elif kind == "query_bias":
        parameters[q][index, fan] = 0
    else:
        raise ValueError(f"Unknown attention rewrite {kind}")


def _basis(value):
    _, vectors = torch.linalg.eigh(value.double() @ value.double().T)
    return vectors.to(value)


def _split(left, right):
    difference = left.double() @ left.double().T - right.double() @ right.double().T
    values, vectors = torch.linalg.eigh(difference)
    count = int(values.gt(0).sum().clamp(1, len(values) - 1))
    vectors = vectors[:, -count:].to(left)
    return vectors @ vectors.T


def attention_rewrites(parameters, group):
    """Construct sufficient realizations; these are not global solutions of the nonlinear nearest-point problem."""
    q, k, v, o = names = group.names
    fan, width = parameters[o].shape[0], parameters[q].shape[0]
    rows = torch.arange(width, device=parameters[q].device).view(group.heads, -1)

    def make(kind, index, assignments, basis=None):
        application = partial(_apply, kind, names, index.cpu(), basis=None if basis is None else basis.cpu())
        return CanonicalRewrite(kind, (FixedCondition(tuple(assignments)),), application)

    for index in rows:
        value, output = parameters[v][index], parameters[o][:, index]
        if len(index) > 1:
            # A null product can preserve nonzero factors by assigning them complementary feature subspaces.
            projection = _split(value[:, :fan], output.T)
            target = value.clone()
            target[:, :fan] = projection @ value[:, :fan]
            yield make("value_null", index, (Assignment(v, 0, index, target),
                       Assignment(o, 1, index, output @ (torch.eye(len(index), device=output.device, dtype=output.dtype) - projection))))
            basis = _basis(value[:, :fan])
            direction = basis[:, :1]
            target = value.clone()
            target[:, :fan] -= direction @ (direction.T @ value[:, :fan])
            rotation = torch.cat((basis[:, 1:], basis[:, :1]), 1)
            yield make("value_rank", index, (Assignment(v, 0, index, target),), rotation)
            basis = _basis(output.T)
            direction = basis[:, :1]
            target = output - (output @ direction) @ direction.T
            rotation = torch.cat((basis[:, 1:], basis[:, :1]), 1)
            yield make("value_rank", index, (Assignment(o, 1, index, target),), rotation)
        if group.rotary:
            continue
        query, key = parameters[q][index], parameters[k][index]
        if len(index) > 1:
            projection = _split(query, key[:, :fan])
            target = key.clone()
            target[:, :fan] -= projection @ key[:, :fan]
            yield make("query_key_null", index, (Assignment(q, 0, index, projection @ query),
                       Assignment(k, 0, index, target)))
            basis = _basis(query)
            direction = basis[:, :1]
            target = query - direction @ (direction.T @ query)
            rotation = torch.cat((basis[:, 1:], basis[:, :1]), 1)
            yield make("query_key_rank", index, (Assignment(q, 0, index, target),), rotation)
            basis = _basis(key[:, :fan])
            direction = basis[:, :1]
            target = key.clone()
            target[:, :fan] -= direction @ (direction.T @ key[:, :fan])
            rotation = torch.cat((basis[:, 1:], basis[:, :1]), 1)
            yield make("query_key_rank", index, (Assignment(k, 0, index, target),), rotation)
        if query.shape[1] > fan:
            target = query.clone()
            target[:, :fan] = 0
            yield make("query_only", index, (Assignment(q, 0, index, target),))
            bias = query[:, fan:]
            if bias.ne(0).any():
                target = key.clone()
                target[:, :fan] -= bias @ ((bias.T @ key[:, :fan]) / bias.square().sum())
                yield make("query_bias", index, (Assignment(k, 0, index, target),))
    for left, right in itertools.combinations(rows, 2):
        index = torch.cat((left, right))
        assignments = tuple(Assignment(name, 0, index, ((parameters[name][left] + parameters[name][right]) / 2).repeat(2, 1))
                            for name in (q, k, v))
        yield make("head_merge", index, assignments)
        output = (parameters[o][:, left] - parameters[o][:, right]) / 2
        yield make("head_cancel", index, (*assignments, Assignment(o, 1, index, torch.cat((output, -output), 1))))
