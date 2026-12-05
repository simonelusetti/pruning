"""Original-coordinate requirements and conservative cleanup accounting for one scoring substep."""
from __future__ import annotations

import torch
from pruning.nnprune import sharing
from pruning.nnprune.canonicalize import canonicalize
from pruning.nnprune.structures import Assignment


def zero_assignment(condition, members, shape, device):
    name, rows, cols = condition.changes(members, shape, device)
    return Assignment(name, 2, rows * shape[1] + cols, torch.zeros(len(rows), device=device))


def count_removed(active, initial, edges):
    total = sum(int((initial[name].to(mask.device) & ~mask).sum()) for name, mask in active.items())
    if edges:
        graph = sharing.Equalities(edges, {name: mask.shape for name, mask in active.items()}, next(iter(active.values())).device)
        total += graph.discount({name: mask & initial[name].to(mask.device) for name, mask in active.items()})
    return total


def constraint_rank(graph, fixed):
    rank = sum(int(mask.sum()) for mask in fixed.values())
    if len(graph.groups):
        locked = graph.totals(graph.gather(fixed).long())
        free = graph.totals((~graph.gather(fixed)).long())
        rank += int((free - (locked.eq(0) & free.gt(0)).long()).sum())
    return rank


class Resolution:
    def __init__(self, co, units):
        self.co = co
        self.groups = co.groups if co.canonicalization else ([], [], [])
        self.extended = co.problem.extra.get('attention_constraints', False)
        self.units = {name: names for names, _ in units for name in names}
        self.reference = {name: co.value(name).to(co.device) for name in self.units}
        self.target = dict(self.reference)
        self.fixed = {name: ~co.live(name).to(co.device) for name in self.units}
        self.active = {name: value.ne(0) for name, value in self.reference.items()}
        self.edges = [(a, b) for a, b in co.problem.extra.get('sharing', ()) if a.name in self.units and b.name in self.units]
        self.retained = list(self.edges)
        self.effects, self.selected = [], set()
        self.gain, self.cuts = 0, 0
        self.fans = {name: co.modules[name].in_features for name in self.units}

    def connected(self, seeds, edges):
        names = set(seeds)
        while True:
            previous = set(names)
            names = sharing.closure(names, edges)
            names.update(name for key in tuple(names) for name in self.units[key])
            if names == previous:
                return tuple(name for name in self.units if name in names)

    def propose(self, assignments=(), edges=(), effect=None):
        seeds = {part.name for part in assignments} | {part.name for edge in edges for part in edge}
        if effect is not None:
            seeds.update(effect.names)
        names = self.connected(seeds, (*self.edges, *edges))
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
                raise sharing.InfeasibleEquality('Conflicting coordinate assignments')
            current[indices], locked[indices] = values, True
        requirements = [(a, b) for a, b in (*self.edges, *edges) if a.name in target and b.name in target]
        graph = sharing.Equalities(requirements, {name: value.shape for name, value in target.items()}, self.co.device)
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
        old_graph = sharing.Equalities(previous, graph.shapes, self.co.device)
        implied = constraint_rank(graph, fixed) == constraint_rank(old_graph, {name: self.fixed[name] for name in names})
        before_edges = [(a, b) for a, b in self.retained if a.name in target and b.name in target]
        gain = count_removed(plan.active, self.co.initial, retained) - count_removed(
            {name: self.active[name] for name in names}, self.co.initial, before_edges)
        return dict(names=names, target=target, fixed=fixed, edges=requirements, retained=retained,
                    effect=effect, plan=plan, gain=gain, implied=implied)

    def accept(self, proposal):
        names = proposal['names']
        self.target.update(proposal['target'])
        self.fixed.update(proposal['fixed'])
        self.active.update(proposal['plan'].active)
        for attribute in ('edges', 'retained'):
            untouched = [(a, b) for a, b in getattr(self, attribute) if a.name not in names and b.name not in names]
            setattr(self, attribute, [*untouched, *proposal[attribute]])
        if proposal['effect'] is not None:
            self.effects.append(proposal['effect'])
        self.selected.update(names)
        self.gain += proposal['gain']

    def finish(self, values):
        effects = [effect for effect in self.effects if set(effect.names) <= values.keys()]
        return canonicalize(values, self.fans, self.groups, effects=effects, extended=self.extended)
