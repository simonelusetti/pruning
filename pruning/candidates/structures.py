"""Canonicalization effects and their sufficient, independently scored conditions."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ParameterSlice:
    name: str | int
    axis: int
    index: torch.Tensor

    def active(self, parameters, fan=None):
        weight, bias = parameters[self.name]
        if self.axis == 0:
            live = weight[:, :fan].ne(0).any(1)
            if bias is not None and (fan is None or fan > weight.shape[1]):
                live |= bias.ne(0)
        else:
            live = weight.ne(0).any(0)
            if bias is not None:
                live = torch.cat((live, bias.ne(0).any().reshape(1)))
        return live[self.index.to(live.device)].any(1)


@dataclass(frozen=True)
class ZeroCondition(ParameterSlice):
    """c(theta)=0 for selected coordinates; fan can leave a row's bias unconstrained."""
    fan: int | None = None

    def satisfied(self, parameters):
        return ~self.active(parameters, self.fan)

    def assignment(self, members, shape, device):
        ids = self.index[members.cpu()].flatten().to(device)
        rows = ids if self.axis == 0 else torch.arange(shape[0], device=device)
        columns = ids if self.axis == 1 else torch.arange(shape[1] if self.fan is None else self.fan, device=device)
        coordinates = (rows[:, None] * shape[1] + columns).flatten()
        return Assignment(self.name, 2, coordinates, torch.zeros(len(coordinates), device=device))


@dataclass(frozen=True)
class Structure:
    """One canonicalization effect. All its conditions share its removal footprint and folding rule."""
    name: str
    parts: tuple[ParameterSlice, ...]
    conditions: tuple[ZeroCondition, ...]
    activation: Callable | None = None
    fold_to: str | int | None = None

    def satisfied(self, parameters):
        weight, _ = parameters[self.parts[0].name]
        matches = torch.ones(len(self.parts[0].index), dtype=torch.bool, device=weight.device)
        if self.conditions:
            matches = torch.stack([condition.satisfied(parameters) for condition in self.conditions]).any(0)
        if self.activation is not None and parameters[self.parts[1].name][1] is None:
            source, _ = self.parts[:2]
            bias = parameters[source.name][1]
            values = weight.new_zeros(weight.shape[0]) if bias is None else bias
            matches &= self.activation(values)[source.index.to(weight.device)].eq(0).all(1)
        return matches

    def apply(self, state, members, fans):
        """The same effect operations update values and optional uncertainty bookkeeping."""
        if self.activation is not None:
            source, destination = self.parts[:2]
            device = state.values[source.name].device
            rows = source.index.to(device)[members.to(device)].flatten()
            columns = destination.index.to(device)[members.to(device)].flatten()
            state.fold(source.name, rows, destination.name, columns, self.activation, fans)
        for part in self.parts:
            device = state.values[part.name].device
            ids = part.index.to(device)[members.to(device)].flatten()
            state.zero(part.name, (ids, slice(None)) if part.axis == 0 else (slice(None), ids))


@dataclass(frozen=True)
class Assignment:
    """Finite assignments to rows (0), columns (1), or flat coordinates (2)."""
    name: str
    axis: int
    index: torch.Tensor
    value: torch.Tensor

    def coordinates(self, shape, device):
        index = self.index.to(device)
        if self.axis == 2:
            return index.flatten()
        rows = index if self.axis == 0 else torch.arange(shape[0], device=device)
        cols = index if self.axis == 1 else torch.arange(shape[1], device=device)
        return (rows[:, None] * shape[1] + cols).flatten()


@dataclass(frozen=True)
class FixedCondition:
    """A concrete realization of a parameter identity, before its function-preserving rewrite."""
    assignments: tuple[Assignment, ...]

    @property
    def edges(self):
        return ()


    def cpu(self):
        return FixedCondition(tuple(Assignment(part.name, part.axis, part.index.cpu(), part.value.cpu())
                                    for part in self.assignments))

@dataclass(frozen=True)
class Merge:
    incoming: tuple[str, ...]
    output: str
    first: int
    second: int
    width: int

    @property
    def names(self):
        return (*self.incoming, self.output)


@dataclass(frozen=True)
class Bilinear:
    names: tuple[str, ...]
    index: torch.Tensor
    kind: str
    left: torch.Tensor
    right: torch.Tensor


@dataclass(frozen=True)
class QueryBias:
    names: tuple[str, ...]
    index: torch.Tensor


@dataclass(frozen=True)
class Rewrite:
    name: str
    condition: object
    effect: Merge | Bilinear | QueryBias | None

    def cpu(self):
        return Rewrite(self.name, self.condition.cpu(), self.effect)


def condition_groups(structures):
    """Factories share the parts tuple for equal footprints; grouping preserves the original member/cut tie order."""
    groups = {}
    for index, structure in enumerate(structures):
        for condition in range(len(structure.conditions)):
            groups.setdefault(id(structure.parts), []).append((index, condition))
    return list(groups.values())


def neuron_structures(parameters, incoming, outgoing, activation, *, index=None, prefix="neuron", extra=()):
    weight, bias = parameters[incoming]
    if index is None:
        index = torch.arange(weight.shape[0], device="cpu")[:, None]
    parts = (ParameterSlice(incoming, 0, index), ParameterSlice(outgoing, 1, index), *extra)
    fold_to = outgoing if bias is not None and parameters[outgoing][1] is not None else None
    return (Structure(prefix + "_in", parts, (ZeroCondition(incoming, 0, index, weight.shape[1]),), activation, fold_to),
            Structure(prefix + "_out", parts, (ZeroCondition(outgoing, 1, index),)))


def gated_structure(parameters, names):
    gate, up, down = names
    index = torch.arange(parameters[gate][0].shape[0], device="cpu")[:, None]
    parts = (ParameterSlice(gate, 0, index), ParameterSlice(up, 0, index), ParameterSlice(down, 1, index))
    conditions = (ZeroCondition(gate, 0, index, parameters[gate][0].shape[1]),
                  ZeroCondition(up, 0, index, parameters[up][0].shape[1]), ZeroCondition(down, 1, index))
    return Structure("gated_channel", parts, conditions)


def score_dims(heads, width, rotary):
    rows = torch.arange(width, device="cpu").view(heads, -1)
    if rotary:
        half = rows.shape[1] // 2
        return torch.stack((rows[:, :half], rows[:, half:]), -1).reshape(-1, 2)
    return rows.reshape(-1, 1)


def identity(value):
    return value


def attention_structures(parameters, names, heads, rotary, *, nested=False, constrain_key_bias=True):
    q, k, v, o = names
    width = parameters[q][0].shape[0]
    structures = list(neuron_structures(parameters, v, o, identity, prefix="value"))
    scores = score_dims(heads, width, rotary)
    parts = (ParameterSlice(q, 0, scores), ParameterSlice(k, 0, scores))
    # RoPE rotates key biases by position; only nonrotary biases are free softmax shifts.
    key_width = parameters[k][0].shape[1] + int((rotary or constrain_key_bias) and parameters[k][1] is not None)
    conditions = (ZeroCondition(q, 0, scores), ZeroCondition(k, 0, scores, key_width))
    structures.append(Structure("query_key", parts, conditions))
    if nested:
        rows = torch.arange(width, device="cpu").view(heads, -1)
        extra = (ParameterSlice(q, 0, rows), ParameterSlice(k, 0, rows))
        structures.extend(neuron_structures(parameters, v, o, identity, index=rows, prefix="head", extra=extra))
    if not rotary and parameters[k][1] is not None:
        bias_column = torch.tensor([[parameters[k][0].shape[1]]], device="cpu")
        structures.append(Structure("key_bias", (ParameterSlice(k, 1, bias_column),), ()))
    return structures


def structure_pool(values, fans, groups, *, nested=True, scoring=False, constrain_key_bias=True):
    parameters = {name: (value[:, :fans[name]], value[:, -1] if value.shape[1] > fans[name] else None)
                  for name, value in values.items()}
    chains, gated, attention = groups
    result = []
    for names, activations in chains:
        if set(names) <= values.keys():
            for left, right, activation in zip(names, names[1:], activations):
                fan_in, fan_out = neuron_structures(parameters, left, right, activation)
                result.extend((fan_in, fan_out) if scoring else (fan_out, fan_in))
    for group in gated:
        if set(group.names) <= values.keys():
            result.append(gated_structure(parameters, group.names))
    for group in attention:
        if not set(group.names) <= values.keys():
            continue
        items = attention_structures(parameters, group.names, group.heads, group.rotary,
                                                nested=nested, constrain_key_bias=constrain_key_bias)
        if scoring:
            result.extend(item for item in items if item.conditions)
        else:
            by_name = {item.name: item for item in items}
            order = ('value_out', 'value_in', 'head_out', 'head_in', 'key_bias', 'query_key')
            result.extend(by_name[name] for name in order if name in by_name)
    return result


def solve_units(initial, groups, *, mode, sharing):
    chains, gated, attention = groups
    if mode == "weights":
        return [((name,), ()) for name in initial]
    units, used = [], set()
    for names, _ in chains:
        units.append((names, ()))
        used.update(names)
    for group in gated:
        units.append((group.names, ()))
        used.update(group.names)
    for group in attention:
        units.append((group.names, (group,)))
        used.update(group.names)
    units += ([((name,), ()) for name in initial if name not in used]
              if mode == "both" or sharing else [])
    if sharing.get('matrix') == 'local':
        merged = []
        for names, attentions in units:
            while True:
                parents = {name.rpartition('.')[0] for name in names}
                matches = [index for index, (other, _) in enumerate(merged)
                           if parents & {name.rpartition('.')[0] for name in other}]
                if not matches:
                    break
                for index in reversed(matches):
                    other, previous = merged.pop(index)
                    names, attentions = (*other, *names), (*previous, *attentions)
            merged.append((names, attentions))
        units = merged
    return units
