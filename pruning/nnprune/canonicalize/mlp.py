from __future__ import annotations

from collections.abc import Callable, Sequence
import torch
import torch.nn as nn
from pruning.nnprune.structures import canonicalize, neuron_structures


@torch.no_grad()
def canonicalize_mlp_tensors(weights: Sequence[torch.Tensor],
                             biases: Sequence[torch.Tensor | None],
                             activations: Sequence[Callable]) -> bool:
    if len(weights) != len(biases) or len(weights) != len(activations) + 1:
        raise ValueError("one bias per linear and one activation per hidden layer are required")
    parameters = dict(enumerate(zip(weights, biases)))
    structures = []
    for index, activation in enumerate(activations):
        fan_in, fan_out = neuron_structures(parameters, index, index + 1, activation)
        structures.extend((fan_out, fan_in))
    return canonicalize(structures, parameters)


@torch.no_grad()
def canonicalize_linear_chain(linears: Sequence[nn.Linear],
                              activations: Sequence[Callable]) -> bool:
    return canonicalize_mlp_tensors(
        [linear.weight for linear in linears],
        [linear.bias for linear in linears], activations)
