"""Exact cleanup of a multi-head attention block from zeros alone (no approximation).

Matrices are full: the bias, when the module has one, is the last column. With d inputs and width = heads x head_dim:
* a value/output dimension is an identity-activation hidden unit between v and o: attention rows sum to one, so a value
  with zero weights is the constant v-bias, folded into the o-bias, and a dimension without outputs frees its v-row;
* the key bias only shifts every score of a query equally, so softmax ignores it;
* a query/key dimension (a rotary pair i, i + head_dim/2 under rotary embeddings) with zero query row (weights and bias)
  or zero key weights scores zero, freeing its partner;
* a head whose output columns are all zero frees its query and key rows."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from .mlp import canonicalize_mlp_tensors


@dataclass(frozen=True)
class AttentionGroup:
    q: str
    k: str
    v: str
    o: str
    heads: int
    rotary: bool

    @property
    def names(self):
        return self.q, self.k, self.v, self.o


def score_dims(heads, width, rotary):
    """Query/key rows that only act together: one per dimension, or each rotary pair."""
    rows = torch.arange(width).view(heads, -1)
    if rotary:
        half = rows.shape[1] // 2
        return torch.stack((rows[:, :half], rows[:, half:]), -1).reshape(-1, 2)
    return rows.reshape(-1, 1)


def head_rows(heads, width):
    return torch.arange(width).view(heads, -1)


@torch.no_grad()
def canonicalize_attention(q, k, v, o, heads, rotary):
    d, width = o.shape[0], q.shape[0]
    canonicalize_mlp_tensors([v[:, :d], o[:, :width]], [v[:, d] if v.shape[1] > d else None,
                                                       o[:, width] if o.shape[1] > width else None], (lambda x: x,))
    dead = o[:, :width].eq(0).all(0).view(heads, -1).all(1)
    rows = head_rows(heads, width)[dead.cpu()].flatten().to(q.device)
    q[rows], k[rows], v[rows] = 0, 0, 0
    if k.shape[1] > d:
        k[:, d] = 0
    dims = score_dims(heads, width, rotary).to(q.device)
    silent = q[dims].eq(0).flatten(1).all(1) | k[dims][..., :d].eq(0).flatten(1).all(1)
    q[dims[silent].flatten()], k[dims[silent].flatten()] = 0, 0
