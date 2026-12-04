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

    def zero(self, parameters, members, fan=None):
        weight, bias = parameters[self.name]
        ids = self.index.to(weight.device)[members.to(weight.device)].flatten()
        if self.axis == 0:
            weight[ids, :fan] = 0
            if bias is not None and (fan is None or fan > weight.shape[1]):
                bias[ids] = 0
        else:
            weight[:, ids[ids < weight.shape[1]]] = 0
            if bias is not None and (ids == weight.shape[1]).any():
                bias.zero_()


@dataclass(frozen=True)
class ZeroCondition(ParameterSlice):
    """c(theta)=0 for selected coordinates; fan can leave a row's bias unconstrained."""
    fan: int | None = None

    def satisfied(self, parameters):
        return ~self.active(parameters, self.fan)

    def impose(self, deleted, frozen, members):
        """Record the selected condition's required zeros without installing a model update."""
        mask = deleted[self.name]
        ids = self.index.to(mask.device)[members.to(mask.device)].flatten()
        if self.axis == 0:
            mask[ids, :self.fan] = True
            frozen[self.name][ids, self.fan:] = False
        else:
            mask[:, ids] = True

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

    def active(self, parameters):
        return torch.stack([part.active(parameters) for part in self.parts]).any(0)

    def apply(self, parameters, members):
        """Realize the effect after one sufficient condition has been satisfied."""
        if self.activation is not None:
            source, destination = self.parts[:2]
            weight, bias = parameters[source.name]
            outgoing, output_bias = parameters[destination.name]
            if output_bias is not None:
                rows = source.index.to(weight.device)[members.to(weight.device)].flatten()
                columns = destination.index.to(outgoing.device)[members.to(outgoing.device)].flatten()
                values = weight.new_zeros(len(rows)) if bias is None else bias[rows]
                output_bias.add_(outgoing[:, columns] @ self.activation(values))
        for part in self.parts:
            part.zero(parameters, members)


@dataclass(frozen=True)
class Assignment:
    name: str
    axis: int
    index: torch.Tensor
    value: torch.Tensor

    def install(self, parameters):
        value = parameters[self.name]
        index, target = self.index.to(value.device), self.value.to(value)
        if self.axis == 0:
            value[index] = target
        else:
            value[:, index] = target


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
            delta = assignment.value.to(value) - (value[index] if assignment.axis == 0 else value[:, index])
            a, b = metric.factors[assignment.name]
            if assignment.axis == 0:
                weight = torch.linalg.inv(metric.inverses[assignment.name][1][index][:, index])
                total += .5 * ((weight @ delta) * (delta @ a)).sum()
            else:
                weight = torch.linalg.inv(metric.inverses[assignment.name][0][index][:, index])
                total += .5 * ((b @ delta) * (delta @ weight)).sum()
        return total.clamp_min(0)

    def impose(self, parameters, live):
        target = {name: value.clone() for name, value in parameters.items()}
        free = {name: mask.clone() for name, mask in live.items()}
        for assignment in self.assignments:
            assignment.install(target)
            index = assignment.index.to(free[assignment.name].device)
            if assignment.axis == 0:
                free[assignment.name][index] = False
            else:
                free[assignment.name][:, index] = False
        return target, free

    def cpu(self):
        return FixedCondition(tuple(Assignment(part.name, part.axis, part.index.cpu(), part.value.cpu())
                                    for part in self.assignments))

@dataclass(frozen=True)
class CanonicalRewrite:
    name: str
    conditions: tuple
    apply: Callable

    def candidates(self):
        return (RewriteChoice(self, condition) for condition in self.conditions)


@dataclass(frozen=True)
class RewriteChoice:
    structure: CanonicalRewrite
    condition: object

    @property
    def name(self):
        return self.structure.name

    def apply(self, parameters):
        self.structure.apply(parameters)

    def cpu(self):
        condition = self.condition.cpu()
        return RewriteChoice(CanonicalRewrite(self.name, (condition,), self.structure.apply), condition)

    def reward(self, parameters, initial, edges=(), live=None):
        from pruning.nnprune.sharing import Equalities, InfeasibleEquality, removed
        before = removed(parameters, initial, edges)
        live = live if live is not None else {name: torch.ones_like(value, dtype=torch.bool) for name, value in parameters.items()}
        after, free = self.condition.impose(parameters, live)
        edges = (*edges, *self.condition.edges)
        try:
            if edges:
                Equalities(edges, {name: value.shape for name, value in after.items()},
                           next(iter(after.values())).device).feasible(after, free)
        except InfeasibleEquality:
            return 0
        self.structure.apply(after)
        return removed(after, initial, edges) - before


def condition_groups(structures):
    """Factories share the parts tuple for equal footprints; grouping preserves the original member/cut tie order."""
    groups = {}
    for index, structure in enumerate(structures):
        for condition in range(len(structure.conditions)):
            groups.setdefault(id(structure.parts), []).append((index, condition))
    return list(groups.values())


@torch.no_grad()
def canonicalize(structures, parameters):
    changed = False
    while True:
        progress = False
        for structure in structures:
            members = (structure.satisfied(parameters) & structure.active(parameters)).nonzero().flatten()
            if len(members):
                structure.apply(parameters, members)
                progress = changed = True
        if not progress:
            return changed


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
    key_width = parameters[k][0].shape[1] + int(constrain_key_bias and parameters[k][1] is not None)
    conditions = (ZeroCondition(q, 0, scores), ZeroCondition(k, 0, scores, key_width))
    structures.append(Structure("query_key", parts, conditions))
    if nested:
        rows = head_rows(heads, width)
        extra = (ParameterSlice(q, 0, rows), ParameterSlice(k, 0, rows))
        structures.extend(neuron_structures(parameters, v, o, identity, index=rows, prefix="head", extra=extra))
    if parameters[k][1] is not None:
        bias_column = torch.tensor([[parameters[k][0].shape[1]]], device="cpu")
        structures.append(Structure("key_bias", (ParameterSlice(k, 1, bias_column),), ()))
    return structures
