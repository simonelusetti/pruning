"""Inference attention with physically removed heads and independent Q/K and V widths."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pruning.compat import attention as api

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes() + api.IMPLEMENTATION.encode()).hexdigest()[:16]


def projection(module, rows, *, bias=True):
    result = nn.Linear(module.in_features, len(rows), bias=bias and module.bias is not None,
                       device=module.weight.device, dtype=module.weight.dtype)
    result.weight.copy_(module.weight[rows])
    if result.bias is not None:
        result.bias.copy_(module.bias[rows])
    return result


class HeadGroup(nn.Module):
    def __init__(self, module, heads, queries, values, kind, rotary, head_dim):
        super().__init__()
        self.kind, self.rotary, self.heads = kind, rotary, len(heads)
        self.q_width, self.v_width = len(queries[0]), len(values[0])
        self.register_buffer("head_indices", torch.tensor(heads, device=module.q_proj.weight.device))
        q_rows, v_rows = torch.cat(queries), torch.cat(values)
        self.v_proj = projection(module.v_proj, v_rows)
        self.q_proj = self.k_proj = None
        if kind == "constant_value":
            output = getattr(module, "o_proj", getattr(module, "out_proj", None))
            constant = (output.weight[:, v_rows].reshape(output.out_features, self.heads, self.v_width)
                        * self.v_proj.bias.reshape(1, self.heads, self.v_width)).sum(-1).T.contiguous()
            self.register_buffer("constant", constant.detach())
            self.v_proj = None
        elif kind == "constant_query":
            self.k_proj = nn.Linear(module.k_proj.in_features, self.heads, bias=False,
                                    device=module.k_proj.weight.device, dtype=module.k_proj.weight.dtype)
            weight = module.k_proj.weight[q_rows].reshape(self.heads, self.q_width, -1)
            bias = module.q_proj.bias[q_rows].reshape(self.heads, self.q_width)
            self.k_proj.weight.copy_((bias.unsqueeze(-1) * weight).sum(1))
        elif kind == "standard":
            self.q_proj = projection(module.q_proj, q_rows)
            self.k_proj = projection(module.k_proj, q_rows)
            if rotary:
                self.register_buffer("rotary_indices", torch.stack(queries).remainder(head_dim))

    def forward(self, hidden, mask, positions, scaling, head_mask=None):
        batch, length, _ = hidden.shape
        if self.kind == "constant_value":
            values = self.constant if head_mask is None else self.constant * head_mask[self.head_indices, None]
            if mask is not None:
                valid = mask.any(-1) if mask.dtype == torch.bool else ~mask.isneginf().all(-1)
                return (valid[..., None] * values[None, :, None, :]).sum(1)
            return values.sum(0)
        else:
            value = self.v_proj(hidden).view(batch, length, self.heads, self.v_width).transpose(1, 2)
            if self.kind == "uniform" and mask is None:
                counts = torch.arange(1, length + 1, device=value.device, dtype=torch.float32)
                accumulated = value.to(torch.float32) if value.dtype in (torch.float16, torch.bfloat16) else value
                output = (accumulated.cumsum(2) / counts[None, None, :, None]).to(value.dtype)
            else:
                if self.kind == "standard":
                    query = self.q_proj(hidden).view(batch, length, self.heads, self.q_width).transpose(1, 2)
                    key = self.k_proj(hidden).view(batch, length, self.heads, self.q_width).transpose(1, 2)
                    if self.rotary:
                        cos, sin = (part[..., self.rotary_indices].movedim(-2, 1) for part in positions)
                        def rotate(tensor):
                            left, right = tensor.chunk(2, -1)
                            return tensor * cos + torch.cat((-right, left), -1) * sin
                        query, key = rotate(query), rotate(key)
                    # Preserve the original head scaling after deleting score coordinates.
                    query = query * scaling
                    if hasattr(F, "scaled_dot_product_attention"):
                        # Equal temporary widths keep fused SDPA eligible; stored projections stay compact.
                        width = max(self.q_width, self.v_width)
                        query, key = (F.pad(tensor, (0, width - self.q_width)) for tensor in (query, key))
                        value = F.pad(value, (0, width - self.v_width))
                        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                                               is_causal=mask is None, scale=1.)[..., :self.v_width]
                    else:
                        output = self.aggregate(query @ key.transpose(-1, -2), value, mask)
                else:
                    scores = hidden.new_zeros((batch, self.heads, 1, length))
                    if self.kind == "constant_query":
                        scores = self.k_proj(hidden).transpose(1, 2).unsqueeze(2) * scaling
                    output = self.aggregate(scores.expand(-1, -1, length, -1), value, mask)
        if head_mask is not None:
            output = output * head_mask[self.head_indices][None, :, None, None]
        return output.transpose(1, 2).reshape(batch, length, -1)

    @staticmethod
    def aggregate(scores, value, mask):
        if mask is None:
            length = scores.shape[-1]
            forbidden = torch.ones((length, length), device=scores.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(forbidden, -torch.inf)
        elif mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -torch.inf)
        else:
            scores = scores + mask
        weights = scores.float().softmax(-1).nan_to_num(0.).to(value.dtype)
        return weights @ value


class CompactAttention(nn.Module):
    def __init__(self, module, groups, output, rotary, head_dim):
        super().__init__()
        self.groups = nn.ModuleList(groups)
        self.out_proj = output
        self.rotary = rotary and any(group.kind == "standard" for group in groups)
        self.rotary_emb = getattr(module, "rotary_emb", None) if self.rotary else None
        self.scaling = getattr(module, "scaling", head_dim ** -.5)
        self.output_arity = api.output_arity(module)
        self.original_heads = module.q_proj.out_features // head_dim
        self.original_head_dim = head_dim

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None,
                past_key_values=None, output_attentions=False, layer_head_mask=None, position_ids=None, **kwargs):
        api.check_uncached(past_key_values, kwargs)
        if self.training:
            raise ValueError("Compacted attention is an inference representation; call eval()")
        if output_attentions:
            raise ValueError("Compacted attention does not reconstruct attention maps for removed heads")
        positions = position_embeddings
        if self.rotary and positions is None and self.groups:
            positions = api.rotary_embeddings(self.rotary_emb, hidden_states, position_ids)
        outputs, offsets = [], []
        for group in self.groups:
            mask = attention_mask
            if mask is not None and mask.ndim == 4 and mask.shape[1] > 1:
                mask = mask[:, group.head_indices]
            result = group(hidden_states, mask, positions, self.scaling, layer_head_mask)
            (offsets if group.kind == "constant_value" else outputs).append(result)
        if outputs:
            result = self.out_proj(outputs[0] if len(outputs) == 1 else torch.cat(outputs, -1))
        else:
            result = hidden_states.new_zeros((*hidden_states.shape[:-1], self.out_proj.out_features))
            if self.out_proj.bias is not None:
                result = result + self.out_proj.bias
        for offset in offsets:
            result = result + offset
        return api.attention_output(result, self.output_arity)


@torch.no_grad()
def compact_attention(module):
    if not type(module).__module__.startswith(("transformers.models.opt.", "transformers.models.llama.")):
        return module
    rotary = hasattr(module, "o_proj")
    output = getattr(module, "o_proj" if rotary else "out_proj", None)
    projections = [getattr(module, name, None) for name in ("q_proj", "k_proj", "v_proj")]
    if not all(type(layer) is nn.Linear for layer in [*projections, output]):
        return module
    query, key, value = projections
    head_dim = module.head_dim
    parameters = [parameter for layer in [*projections, output] for parameter in layer.parameters()]
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        return module
    if (query.out_features % head_dim or query.out_features != key.out_features or
            query.out_features != value.out_features or output.in_features != query.out_features):
        return module
    grouped = defaultdict(list)
    changed = False
    for head, rows in enumerate(torch.arange(query.out_features, device=query.weight.device).view(-1, head_dim)):
        v_live = value.weight[rows].ne(0).any(1)
        if value.bias is not None:
            v_live |= value.bias[rows].ne(0)
        v_rows = rows[v_live & output.weight[:, rows].ne(0).any(0)]
        if not len(v_rows):
            changed = True
            continue
        q_live, k_live = query.weight[rows].ne(0).any(1), key.weight[rows].ne(0).any(1)
        if query.bias is not None:
            q_live |= query.bias[rows].ne(0)
        if rotary and key.bias is not None:
            k_live |= key.bias[rows].ne(0)
        if rotary:
            half = head_dim // 2
            keep = (q_live[:half] | q_live[half:]) & (k_live[:half] | k_live[half:])
            q_live = torch.cat((keep, keep))
        else:
            q_live &= k_live
        q_rows = rows[q_live]
        kind = "standard"
        if not len(q_rows):
            kind = "uniform"
        elif not rotary and not query.weight[q_rows].ne(0).any():
            kind = "constant_query"
        if not value.weight[v_rows].ne(0).any():
            kind = "constant_value"
        changed |= len(q_rows) != head_dim or len(v_rows) != head_dim or kind != "standard"
        grouped[kind, len(q_rows), len(v_rows)].append((head, q_rows, v_rows))
    if not changed:
        return module
    groups, columns = [], []
    for (kind, _, _), members in grouped.items():
        heads, queries, values = zip(*members)
        groups.append(HeadGroup(module, heads, queries, values, kind, rotary, head_dim))
        if kind != "constant_value":
            columns.extend(values)
    keep = torch.cat(columns) if columns else torch.empty(0, device=query.weight.device, dtype=torch.long)
    smaller_output = nn.Linear(len(keep), output.out_features, bias=output.bias is not None,
                               device=output.weight.device, dtype=output.weight.dtype)
    smaller_output.weight.copy_(output.weight[:, keep])
    if output.bias is not None:
        smaller_output.bias.copy_(output.bias)
    return CompactAttention(module, groups, smaller_output, rotary, head_dim).eval()


def metadata(model):
    layers = [module for module in model.modules() if isinstance(module, CompactAttention)]
    original = sum(layer.original_heads * layer.original_head_dim for layer in layers)
    score_width = sum(group.heads * (group.q_width if group.kind == "standard" else int(group.kind == "constant_query"))
                      for layer in layers for group in layer.groups)
    value_width = sum(group.heads * group.v_width for layer in layers for group in layer.groups if group.kind != "constant_value")
    return {**({"attention_backend": "compacted"} if layers else {}),
            "attention_layers_compacted": len(layers),
            "attention_heads_removed": sum(layer.original_heads - sum(group.heads for group in layer.groups
                                                                      if group.kind != "constant_value") for layer in layers),
            "attention_qk_coordinates_removed": original - score_width,
            "attention_value_coordinates_removed": original - value_width,
            "attention_uniform_heads": sum(group.heads for layer in layers for group in layer.groups if group.kind == "uniform"),
            "attention_constant_query_heads": sum(group.heads for layer in layers for group in layer.groups if group.kind == "constant_query"),
            "attention_constant_value_heads": sum(group.heads for layer in layers for group in layer.groups if group.kind == "constant_value")}
