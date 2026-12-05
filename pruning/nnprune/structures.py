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

    def zero(self, state, members, fan=None):
        value = state.values[self.name]
        ids = self.index.to(value.device)[members.to(value.device)].flatten()
        state.zero(self.name, (ids, slice(None, fan)) if self.axis == 0 else (slice(None), ids))


@dataclass(frozen=True)
class ZeroCondition(ParameterSlice):
    """c(theta)=0 for selected coordinates; fan can leave a row's bias unconstrained."""
    fan: int | None = None

    def satisfied(self, parameters):
        return ~self.active(parameters, self.fan)

    def changes(self, members, shape, device):
        ids = self.index[members.cpu()].flatten().to(device)
        if self.axis == 0:
            columns = torch.arange(shape[1] if self.fan is None else self.fan, device=device)
            return self.name, ids.repeat_interleave(len(columns)), columns.repeat(len(ids))
        rows = torch.arange(shape[0], device=device)
        return self.name, rows.repeat_interleave(len(ids)), ids.repeat(len(rows))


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
            part.zero(state, members)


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

    def damage(self, parameters, metric):
        total = next(iter(parameters.values())).new_zeros(())
        for assignment in self.assignments:
            value = parameters[assignment.name]
            index = assignment.index.to(value.device)
            current = value.reshape(-1)[index] if assignment.axis == 2 else value[index] if assignment.axis == 0 else value[:, index]
            delta = assignment.value.to(value) - current
            if not delta.ne(0).any():
                continue
            a, b = metric.factors[assignment.name]
            if assignment.axis == 2:
                rows, cols = index // value.shape[1], index % value.shape[1]
                inverse_a, inverse_b = metric.inverses[assignment.name]
                gram = inverse_b[rows[:, None], rows] * inverse_a[cols[:, None], cols]
                total += .5 * (delta @ torch.linalg.solve(gram, delta))
            elif assignment.axis == 0:
                weight = torch.linalg.inv(metric.inverses[assignment.name][1][index][:, index])
                total += .5 * ((weight @ delta) * (delta @ a)).sum()
            else:
                weight = torch.linalg.inv(metric.inverses[assignment.name][0][index][:, index])
                total += .5 * ((b @ delta) * (delta @ weight)).sum()
        return total.clamp_min(0)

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
class CanonicalRewrite:
    name: str
    conditions: tuple
    effect: Merge | Bilinear | QueryBias | None

    def candidates(self):
        return (RewriteChoice(self, condition) for condition in self.conditions)


@dataclass(frozen=True)
class RewriteChoice:
    structure: CanonicalRewrite
    condition: object

    @property
    def name(self):
        return self.structure.name

    def cpu(self):
        condition = self.condition.cpu()
        return RewriteChoice(CanonicalRewrite(self.name, (condition,), self.structure.effect), condition)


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


def head_rows(heads, width):
    return torch.arange(width, device="cpu").view(heads, -1)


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
        rows = head_rows(heads, width)
        extra = (ParameterSlice(q, 0, rows), ParameterSlice(k, 0, rows))
        structures.extend(neuron_structures(parameters, v, o, identity, index=rows, prefix="head", extra=extra))
    if not rotary and parameters[k][1] is not None:
        bias_column = torch.tensor([[parameters[k][0].shape[1]]], device="cpu")
        structures.append(Structure("key_bias", (ParameterSlice(k, 1, bias_column),), ()))
    return structures
