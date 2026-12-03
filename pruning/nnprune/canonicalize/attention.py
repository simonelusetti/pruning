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
from pruning.nnprune.structures import attention_structures, canonicalize, head_rows, score_dims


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


@torch.no_grad()
def canonicalize_attention(q, k, v, o, heads, rotary, *, extended=False, constant_inputs=None):
    if extended:
        from pruning.nnprune.attention_conditions import fold_constants
        fold_constants(dict(zip(("q", "k", "v", "o"), (q, k, v, o))), ("q", "k", "v", "o"), constant_inputs)
    d, width = o.shape[0], q.shape[0]
    parameters = {name: (matrix[:, :fan], matrix[:, fan] if matrix.shape[1] > fan else None)
                  for name, matrix, fan in (("q", q, d), ("k", k, d), ("v", v, d), ("o", o, width))}
    structures = {structure.name: structure for structure in
                  attention_structures(parameters, tuple(parameters), heads, rotary, nested=True)}
    order = ("value_out", "value_in", "head_out", "head_in", "key_bias", "query_key")
    canonicalize([structures[name] for name in order if name in structures], parameters)
