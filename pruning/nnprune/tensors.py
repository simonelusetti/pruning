"""Packing and ranking named tensors in their insertion order."""
from __future__ import annotations

import torch


def flatten(tensors):
    return torch.cat([value.reshape(-1) for value in tensors.values()])


def unflatten(vector, like):
    parts = vector.split([value.numel() for value in like.values()])
    return {name: part.view_as(like[name]) for name, part in zip(like, parts)}


def lowest_masks(scores, count):
    """Top-k masks without changing tensor order or the caller's eligibility and tie semantics."""
    values = flatten(scores)
    selected = torch.zeros_like(values, dtype=torch.bool)
    if count > 0:
        selected[values.topk(min(int(count), values.numel()), largest=False).indices] = True
    return unflatten(selected, scores)
