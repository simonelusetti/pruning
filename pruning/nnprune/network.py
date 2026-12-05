from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial
import warnings
import torch
from torch import nn
from torch.fx import symbolic_trace

ACTIVATIONS = (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU, nn.LeakyReLU, nn.Identity)


def parameter_name(module, suffix):
    return f"{module}.{suffix}" if module else suffix


def independent_linears(model):
    """Sharing guard for transformations that require exclusive use of each linear module."""
    owners = Counter(id(parameter) for module in model.modules() for parameter in module.parameters(recurse=False))
    uses = Counter(id(child) for module in model.modules() for child in module._modules.values() if child is not None)

    def independent(*layers):
        return all(type(layer) is nn.Linear and uses[id(layer)] <= 1 and
                   all(owners[id(parameter)] == 1 for parameter in layer.parameters()) for layer in layers)
    return independent


def _traced_pairs(model, independent):
    try:
        graph = symbolic_trace(model).graph
    except (RuntimeError, TypeError, ValueError, torch.fx.proxy.TraceError) as error:
        warnings.warn(f"Automatic canonicalization unavailable: {error}")
        return {}
    modules = dict(model.named_modules())
    calls = Counter(node.target for node in graph.nodes if node.op == 'call_module')
    functions = {torch.relu, torch.sigmoid, torch.tanh, torch.nn.functional.relu,
                 torch.nn.functional.gelu, torch.nn.functional.silu,
                 torch.nn.functional.leaky_relu}
    pairs = {}
    for first in graph.nodes:
        if first.op != "call_module" or type(modules[first.target]) is not nn.Linear:
            continue
        if len(first.users) != 1:
            continue
        activation = next(iter(first.users))
        if activation.op == "call_module" and isinstance(modules[activation.target], ACTIVATIONS):
            function = modules[activation.target]
        elif activation.op == "call_function" and activation.target in functions:
            function = partial(activation.target, **activation.kwargs)
        elif activation.op == "call_method" and activation.target in {"relu", "sigmoid", "tanh"}:
            function = getattr(torch, activation.target)
        else:
            continue
        if len(activation.users) != 1:
            continue
        second = next(iter(activation.users))
        if second.op != "call_module" or type(modules[second.target]) is not nn.Linear:
            continue
        left, right = modules[first.target], modules[second.target]
        foldable = right.bias is not None or (left.bias is None and
                    bool(function(left.weight.new_zeros(1)).eq(0).all()))
        if (not foldable or left.out_features != right.in_features or
                not independent(left, right) or
                any(calls[node.target] != 1 for node in (first, second))):
            continue
        pairs[first.target] = second.target, function
    return pairs


@dataclass(frozen=True)
class GatedGroup:
    gate: str
    up: str
    down: str

    @property
    def names(self):
        return self.gate, self.up, self.down


@dataclass(frozen=True)
class AttentionGroup:
    q: str
    k: str
    v: str
    o: str
    heads: int
    rotary: bool
    constant_inputs: tuple | None = None

    @property
    def names(self):
        return self.q, self.k, self.v, self.o


def full(module):
    return (torch.cat((module.weight.detach(), module.bias.detach()[:, None]), 1)
            if module.bias is not None else module.weight.detach().clone())


@torch.no_grad()
def write(module, values):
    module.weight.copy_(values[:, :module.in_features].to(module.weight))
    if module.bias is not None:
        module.bias.copy_(values[:, -1].to(module.bias))


def discover(model, available=None):
    """One structural view for fixed-shape cleanup and physical shrinking; aliases are excluded."""
    independent = independent_linears(model)
    pairs, gated, attention = {}, [], []
    def path(prefix, name):
        return prefix + '.' + name if prefix else name
    for prefix, block in model.named_modules():
        edges = []
        if isinstance(block, nn.Sequential):
            keys = list(block._modules)
            edges = [(left, right, block._modules[middle]) for left, middle, right in zip(keys, keys[1:], keys[2:])
                     if isinstance(block._modules[middle], ACTIVATIONS)]
        elif all(hasattr(block, key) for key in ('fc1', 'fc2', 'activation_fn')):
            edges = [('fc1', 'fc2', block.activation_fn)]
        for left, right, activation in edges:
            first, second = block._modules[left], block._modules[right]
            if independent(first, second):
                foldable = second.bias is not None or (first.bias is None and bool(activation(first.weight.new_zeros(1)).eq(0).all()))
                if foldable:
                    pairs[path(prefix, left)] = path(prefix, right), activation
        if all(hasattr(block, key) for key in ('gate_proj', 'up_proj', 'down_proj', 'act_fn')):
            layers = block.gate_proj, block.up_proj, block.down_proj
            if (independent(*layers) and all(layer.bias is None for layer in layers) and
                    bool(block.act_fn(layers[0].weight.new_zeros(1)).eq(0).all())):
                gated.append(GatedGroup(*(path(prefix, key) for key in ('gate_proj', 'up_proj', 'down_proj'))))
        if not type(block).__module__.startswith(('transformers.models.opt.', 'transformers.models.llama.')):
            continue
        rotary = hasattr(block, 'o_proj')
        keys = 'q_proj', 'k_proj', 'v_proj', 'o_proj' if rotary else 'out_proj'
        layers = tuple(getattr(block, key, None) for key in keys)
        if not independent(*layers) or not hasattr(block, 'head_dim'):
            continue
        query, key, value, output = layers
        width = query.out_features
        if width % block.head_dim or key.out_features != width or value.out_features != width or output.in_features != width:
            continue
        parent = model.get_submodule(prefix.rpartition('.')[0]) if prefix else model
        norm = getattr(parent, 'input_layernorm' if rotary else 'self_attn_layer_norm', None)
        constants = None
        if norm is not None and (rotary or getattr(parent, 'do_layer_norm_before', False)):
            index = norm.weight.detach().eq(0).nonzero().flatten()
            bias = getattr(norm, 'bias', None)
            constants = index, norm.weight.detach().new_zeros(len(index)) if bias is None else bias.detach()[index]
        attention.append(AttentionGroup(*(path(prefix, key) for key in keys), width // block.head_dim, rotary, constants))
    if not pairs and not gated and not attention:
        pairs = _traced_pairs(model, independent)
    chains = []
    successors = {name for name, _ in pairs.values()}
    for name in pairs:
        if name in successors:
            continue
        names, functions = [], []
        while True:
            names.append(name)
            if name not in pairs:
                break
            name, function = pairs[name]
            functions.append(function)
        chains.append((tuple(names), tuple(functions)))
    if available is not None:
        chains = [item for item in chains if set(item[0]) <= available.keys()]
        gated = [item for item in gated if set(item.names) <= available.keys()]
        attention = [item for item in attention if set(item.names) <= available.keys()]
    return chains, gated, attention
