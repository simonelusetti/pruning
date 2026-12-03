from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial
import warnings
import torch
from torch import nn
from torch.fx import symbolic_trace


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


def linear_pairs(model, independent=None):
    """Recognized MLP edges, shared by fixed-shape canonicalization and physical compaction."""
    independent = independent or independent_linears(model)
    activations = (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU, nn.LeakyReLU, nn.Identity)
    for block in model.modules():
        if isinstance(block, nn.Sequential):
            layers, keys = block._modules, list(block._modules)
            for left, middle, right in zip(keys, keys[1:], keys[2:]):
                if independent(layers[left], layers[right]) and isinstance(layers[middle], activations):
                    yield block._modules, (left, right), (layers[middle],)
        elif all(hasattr(block, key) for key in ("fc1", "fc2", "activation_fn")):
            if independent(block.fc1, block.fc2):
                yield block._modules, ("fc1", "fc2"), (block.activation_fn,)


@dataclass
class LinearChain:
    weights: tuple[str, ...]
    biases: tuple[str | None, ...]
    activations: tuple


def linear_chains(model):
    try:
        graph = symbolic_trace(model).graph
    except (RuntimeError, TypeError, ValueError, torch.fx.proxy.TraceError) as error:
        warnings.warn(f"Automatic canonicalization unavailable: {error}")
        return []
    modules = dict(model.named_modules())
    calls = Counter(node.target for node in graph.nodes if node.op == "call_module")
    owners = Counter(id(parameter) for module in modules.values()
                     for parameter in module.parameters(recurse=False))
    activations = (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU, nn.LeakyReLU, nn.Identity)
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
        if activation.op == "call_module" and isinstance(modules[activation.target], activations):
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
                any(calls[node.target] != 1 or
                    any(owners[id(parameter)] != 1 for parameter in modules[node.target].parameters())
                    for node in (first, second))):
            continue
        pairs[first.target] = second.target, function
    chains = []
    successors = {name for name, _ in pairs.values()}
    for name in pairs:
        if name in successors:
            continue
        weights, biases, functions = [], [], []
        while True:
            weights.append(f"{name}.weight")
            biases.append(f"{name}.bias" if modules[name].bias is not None else None)
            if name not in pairs:
                break
            name, function = pairs[name]
            functions.append(function)
        chains.append(LinearChain(tuple(weights), tuple(biases), tuple(functions)))
    return chains
