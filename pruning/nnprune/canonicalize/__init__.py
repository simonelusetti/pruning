"""One fixed-shape cleanup engine for pruning, planning and evaluation copies."""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch

from . import effects
from .effects import CanonicalState, compose
from pruning.nnprune import network, structures
from pruning.nnprune.network import discover, full, write

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes() + b"".join(
    Path(module.__file__).read_bytes() for module in (effects, network, structures))).hexdigest()[:16]


def structure_pool(values, fans, groups, *, nested=True, scoring=False, constrain_key_bias=True):
    parameters = {name: (value[:, :fans[name]], value[:, -1] if value.shape[1] > fans[name] else None)
                  for name, value in values.items()}
    chains, gated, attention = groups
    result = []
    for names, activations in chains:
        if set(names) <= values.keys():
            for left, right, activation in zip(names, names[1:], activations):
                fan_in, fan_out = structures.neuron_structures(parameters, left, right, activation)
                result.extend((fan_in, fan_out) if scoring else (fan_out, fan_in))
    for group in gated:
        if set(group.names) <= values.keys():
            result.append(structures.gated_structure(parameters, group.names))
    for group in attention:
        if not set(group.names) <= values.keys():
            continue
        items = structures.attention_structures(parameters, group.names, group.heads, group.rotary,
                                                nested=nested, constrain_key_bias=constrain_key_bias)
        if scoring:
            result.extend(item for item in items if item.conditions)
        else:
            by_name = {item.name: item for item in items}
            order = ('value_out', 'value_in', 'head_out', 'head_in', 'key_bias', 'query_key')
            result.extend(by_name[name] for name in order if name in by_name)
    return result


@torch.no_grad()
def canonicalize(values, fans, groups, *, effects=(), known=None, active=None, extended=False):
    concrete = known is None
    known = known if known is not None else {name: torch.ones_like(value, dtype=torch.bool) for name, value in values.items()}
    active = active if active is not None else {name: value.ne(0) for name, value in values.items()}
    state = CanonicalState(values, known, active, concrete=concrete)
    compose(effects, state, fans, groups[2] if extended else ())
    state.cleanup(structure_pool(values, fans, groups), fans)
    return state


@torch.no_grad()
def canonicalize_model(model):
    groups = discover(model)
    # Bound temporary storage to a group: the original model and its inference copy already coexist.
    components = [names for names, _ in groups[0]] + [group.names for group in (*groups[1], *groups[2])]
    for names in components:
        modules = {name: model.get_submodule(name) for name in names}
        values = {name: full(module) for name, module in modules.items()}
        state = canonicalize(values, {name: module.in_features for name, module in modules.items()}, groups, extended=True)
        for name, module in modules.items():
            write(module, state.values[name])
        del state, values
    return model
