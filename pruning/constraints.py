"""Coordinate equalities, feasibility and original-coordinate selection requirements."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from pruning.canonicalization import canonicalize


class InfeasibleEquality(ValueError):
    pass


@dataclass(frozen=True)
class Part:
    name: str
    index: torch.Tensor | slice

    @property
    def size(self):
        return (len(range(self.index.start, self.index.stop, self.index.step or 1))
                if isinstance(self.index, slice) else self.index.numel())

    def indices(self, device):
        return (torch.arange(self.index.start, self.index.stop, self.index.step or 1, device=device)
                if isinstance(self.index, slice) else self.index.to(device))

    def get(self, values):
        value = values[self.name]
        return value.reshape(-1)[self.index if isinstance(self.index, slice) else self.index.to(value.device)]


class Equalities:
    """Connected coordinate classes; projection uses scatter reductions, never a dense constraint matrix."""
    def __init__(self, edges, shapes, device):
        self.shapes, self.parts = shapes, []
        offsets, size = {}, 0
        for name, shape in shapes.items():
            offsets[name] = size
            size += math.prod(shape)
        left, right = [], []
        for a, b in edges:
            left.append(a.indices(device) + offsets[a.name])
            right.append(b.indices(device) + offsets[b.name])
        if not left:
            self.groups = torch.empty(0, dtype=torch.long, device=device)
            return
        nodes, inverse = torch.cat((*left, *right)).unique(sorted=True, return_inverse=True)
        left, right = inverse.chunk(2)
        labels = torch.arange(len(nodes), device=device)
        while True:
            previous = labels.clone()
            low = torch.minimum(labels[left], labels[right])
            labels.scatter_reduce_(0, left, low, reduce='amin', include_self=True)
            labels.scatter_reduce_(0, right, low, reduce='amin', include_self=True)
            labels = labels[labels]
            if torch.equal(labels, previous):
                break
        self.groups = labels.unique(sorted=True, return_inverse=True)[1]
        for name, shape in shapes.items():
            selected = (nodes >= offsets[name]) & (nodes < offsets[name] + math.prod(shape))
            if selected.any():
                self.parts.append((name, nodes[selected] - offsets[name], selected.nonzero().flatten()))

    def gather(self, values):
        first = next(iter(values.values()))
        result = first.new_empty(len(self.groups))
        for name, index, positions in self.parts:
            result[positions] = values[name].reshape(-1)[index]
        return result

    def install(self, values, nodes):
        for name, index, positions in self.parts:
            values[name].reshape(-1)[index] = nodes[positions]
        return values

    def totals(self, nodes):
        result = nodes.new_zeros(len(self.groups))
        return result.scatter_add_(0, self.groups, nodes)

    def means(self, nodes):
        order = torch.arange(len(nodes), device=nodes.device)
        roots = torch.full_like(order, len(order)).scatter_reduce_(0, self.groups, order, reduce='amin', include_self=True)
        base = nodes[roots.clamp_max(len(nodes) - 1)]
        return base + self.totals(nodes - base[self.groups]) / self.totals(torch.ones_like(nodes)).clamp_min(1)

    def project(self, values, free):
        values = {name: value.masked_fill(~free[name], 0.) for name, value in values.items()}
        if not len(self.groups):
            return values
        nodes, allowed = self.gather(values), self.gather(free)
        blocked = self.totals((~allowed).to(nodes)).gt(0)
        means = self.means(nodes).masked_fill(blocked, 0.)
        return self.install(values, means[self.groups])

    def feasible(self, values, free):
        if not len(self.groups):
            return values
        nodes, fixed = self.gather(values), ~self.gather(free)
        order = torch.arange(len(nodes), device=nodes.device)
        first = torch.full_like(order, len(order)).scatter_reduce_(
            0, self.groups, order.masked_fill(~fixed, len(order)), reduce='amin', include_self=True)
        means = torch.where(first < len(order), nodes[first.clamp_max(len(order) - 1)], self.means(nodes))
        if not torch.equal(nodes[fixed], means[self.groups][fixed]):
            raise InfeasibleEquality('Equality conflicts with fixed parameter values')
        return self.install(values, means[self.groups])

    def discount(self, active):
        return int((self.totals(self.gather(active).long()) - 1).clamp_min(0).sum())

    def edges_for(self, labels, keep):
        order = torch.arange(len(labels), device=labels.device)
        roots = torch.full_like(order, len(order)).scatter_reduce_(
            0, labels, order.masked_fill(~keep, len(order)), reduce='amin', include_self=True)
        selected = keep & roots[labels].ne(order)
        source, target = order[selected], roots[labels][selected]
        names = [name for name, _, _ in self.parts]
        module = torch.empty_like(order)
        coordinate = torch.empty_like(order)
        for number, (_, index, positions) in enumerate(self.parts):
            module[positions], coordinate[positions] = number, index
        result = []
        pairs = torch.stack((module[source], module[target]), 1)
        for a, b in pairs.unique(dim=0).tolist():
            chosen = (pairs[:, 0] == a) & (pairs[:, 1] == b)
            result.append((Part(names[a], coordinate[source[chosen]].cpu()),
                           Part(names[b], coordinate[target[chosen]].cpu())))
        return result

    def without(self, masks):
        removed = torch.zeros_like(self.groups, dtype=torch.bool)
        for name, index, positions in self.parts:
            if name in masks:
                removed[positions] = masks[name].reshape(-1)[index]
        return self.edges_for(self.groups, ~removed)


def retained(edges, parameters):
    if not edges:
        return []
    graph = Equalities(edges, {name: value.shape for name, value in parameters.items()},
                       next(iter(parameters.values())).device)
    values = graph.gather(parameters)
    _, identities = values.unique(return_inverse=True)
    labels = torch.stack((graph.groups, identities), 1).unique(dim=0, return_inverse=True)[1]
    return graph.edges_for(labels, torch.ones_like(values, dtype=torch.bool))


def removed(parameters, initial, edges=()):
    active = {name: value.ne(0) for name, value in parameters.items()}
    return count_removed(active, initial, retained(edges, parameters))


def closure(names, edges):
    names = set(names)
    while True:
        previous = len(names)
        for left, right in edges:
            if left.name in names or right.name in names:
                names.update((left.name, right.name))
        if len(names) == previous:
            return names


def connected_units(units, edges):
    pending = list(units)
    while pending:
        selected = [pending.pop(0)]
        while True:
            names = closure((name for unit in selected for name in unit[0]), edges)
            added = [unit for unit in pending if names.intersection(unit[0])]
            if not added:
                break
            selected.extend(added)
            pending = [unit for unit in pending if not names.intersection(unit[0])]
        yield selected


def count_removed(active, initial, edges):
    total = sum(int((initial[name].to(mask.device) & ~mask).sum()) for name, mask in active.items())
    if edges:
        graph = Equalities(edges, {name: mask.shape for name, mask in active.items()}, next(iter(active.values())).device)
        total += graph.discount({name: mask & initial[name].to(mask.device) for name, mask in active.items()})
    return total


def constraint_rank(graph, fixed):
    rank = sum(int(mask.sum()) for mask in fixed.values())
    if len(graph.groups):
        locked = graph.totals(graph.gather(fixed).long())
        free = graph.totals((~graph.gather(fixed)).long())
        rank += int((free - (locked.eq(0) & free.gt(0)).long()).sum())
    return rank


def connected(seeds, units, edges):
    names = set(seeds)
    while True:
        previous = set(names)
        names = closure(names, edges)
        names.update(name for key in tuple(names) for name in units[key])
        if names == previous:
            return tuple(name for name in units if name in names)


class Resolution:
    def __init__(self, parameters, units, *, canonicalization=True, extended=False):
        self.units = {name: names for names, _ in units for name in names}
        self.target = {name: parameters.values[name] for name in self.units}
        self.device = next(iter(self.target.values())).device
        self.initial = parameters.initial
        self.groups = parameters.groups if canonicalization else ([], [], [])
        self.extended = extended
        self.fixed = {name: ~parameters.live[name] for name in self.units}
        self.active = {name: value.ne(0) for name, value in self.target.items()}
        self.edges = [(a, b) for a, b in parameters.edges if a.name in self.units and b.name in self.units]
        self.retained = list(self.edges)
        self.effects, self.selected = [], set()
        self.gain, self.cuts = 0, 0
        self.fans = parameters.fans

    def propose(self, assignments=(), edges=(), effect=None):
        seeds = {part.name for part in assignments} | {part.name for edge in edges for part in edge}
        if effect is not None:
            seeds.update(effect.names)
        names = connected(seeds, self.units, (*self.edges, *edges))
        target = {name: self.target[name].clone() for name in names}
        fixed = {name: self.fixed[name].clone() for name in names}
        for assignment in assignments:
            indices = assignment.coordinates(target[assignment.name].shape, target[assignment.name].device)
            values = assignment.value.to(target[assignment.name]).expand_as(
                target[assignment.name][assignment.index.to(target[assignment.name].device)] if assignment.axis == 0 else
                target[assignment.name][:, assignment.index.to(target[assignment.name].device)] if assignment.axis == 1 else
                target[assignment.name].reshape(-1)[indices]).flatten()
            current, locked = target[assignment.name].reshape(-1), fixed[assignment.name].reshape(-1)
            if not torch.equal(current[indices][locked[indices]], values[locked[indices]]):
                raise InfeasibleEquality('Conflicting coordinate assignments')
            current[indices], locked[indices] = values, True
        requirements = [(a, b) for a, b in (*self.edges, *edges) if a.name in target and b.name in target]
        graph = Equalities(requirements, {name: value.shape for name, value in target.items()}, self.device)
        graph.feasible(target, {name: ~mask for name, mask in fixed.items()})
        if len(graph.groups):
            forced = graph.totals(graph.gather(fixed).long()).gt(0)[graph.groups]
            graph.install(fixed, forced)
        active = {name: ~fixed[name] | value.ne(0) for name, value in target.items()}
        if len(graph.groups):
            graph.install(active, graph.totals(graph.gather(active).long()).gt(0)[graph.groups])
        effects = [item for item in self.effects if set(item.names) <= target.keys()]
        if effect is not None:
            effects.append(effect)
        plan = canonicalize({name: value.clone() for name, value in target.items()}, self.fans, self.groups,
                            effects=effects, known={name: mask.clone() for name, mask in fixed.items()},
                            active=active, extended=self.extended)
        retained = graph.without(plan.changed) if requirements else []
        previous = [(a, b) for a, b in self.edges if a.name in target and b.name in target]
        old_graph = Equalities(previous, graph.shapes, self.device)
        implied = constraint_rank(graph, fixed) == constraint_rank(old_graph, {name: self.fixed[name] for name in names})
        before_edges = [(a, b) for a, b in self.retained if a.name in target and b.name in target]
        gain = count_removed(plan.active, self.initial, retained) - count_removed(
            {name: self.active[name] for name in names}, self.initial, before_edges)
        return dict(names=names, target=target, fixed=fixed, edges=requirements, retained=retained,
                    effect=effect, active=plan.active, gain=gain, implied=implied)

    def accept(self, proposal):
        names = proposal['names']
        self.target.update(proposal['target'])
        self.fixed.update(proposal['fixed'])
        self.active.update(proposal['active'])
        for attribute in ('edges', 'retained'):
            untouched = [(a, b) for a, b in getattr(self, attribute) if a.name not in names and b.name not in names]
            setattr(self, attribute, [*untouched, *proposal[attribute]])
        if proposal['effect'] is not None:
            self.effects.append(proposal['effect'])
        self.selected.update(names)
        self.gain += proposal['gain']
