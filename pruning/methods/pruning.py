"""Greedy candidate ranking with shared original-coordinate constraint resolution."""
from __future__ import annotations

import heapq
import math
import torch
from pruning.methods.state import PruningState, validate
from pruning.nnprune.network import full, AttentionGroup
from pruning.nnprune.streaming import kth
from pruning.nnprune.structures import Assignment, condition_groups
from pruning.nnprune.resolution import Resolution, zero_assignment
from pruning.nnprune.attention_conditions import attention_rewrites
from pruning.nnprune import sharing


class Remaining:
    def __init__(self, co, name, metric):
        self.initial = co.initial[name]
        active = full(co.modules[name]).ne(0).to(co.device) & co.problem.extra['live'][name]
        self.base_price = co.parameter_costs(name, metric).to(co.device).masked_fill(~active, 0.)
        self.reset(active)

    def reset(self, active):
        self.active = active
        self.counted = active & self.initial
        self.price = self.base_price.masked_fill(~active, 0.)
        self.rows = {'cost': self.price.sum(1, dtype=torch.float64), 'active': active.sum(1), 'count': self.counted.sum(1)}
        self.cols = {'cost': self.price.sum(0, dtype=torch.float64), 'active': active.sum(0), 'count': self.counted.sum(0)}

    def values(self, part, members, field, *, cut=False):
        vector = (self.rows if part.axis == 0 else self.cols)[field]
        if cut and part.axis == 0 and part.fan is not None:
            matrix = self.price if field == 'cost' else self.active
            vector = vector - matrix[:, part.fan:].sum(1, dtype=vector.dtype)
        return vector[part.index[members.cpu()].to(vector.device)].sum(1)


class Ranking:
    def __init__(self, co, group, modules, structures, constraint_costs, resolution):
        self.co, self.modules, self.resolution = co, modules, resolution
        self.entries, self.heap, self.scalars = [], [], {}
        self.watch = {name: [] for name in modules}
        for names, _ in group:
            if co.branch.candidates != 'structure':
                self.scalars.update({name: co.candidates(name).to(co.device) for name in names})
            for position, alternatives in enumerate(condition_groups(structures[names])):
                effects = tuple(structures[names][index] for index, _ in alternatives)
                conditions = tuple(effect.conditions[condition] for effect, (_, condition) in zip(effects, alternatives))
                count = len(effects[0].parts[0].index)
                key = len(self.entries)
                self.entries.append(dict(names=names, effects=effects, conditions=conditions,
                                         parts=effects[0].parts, version=0,
                                         ratio=torch.full((count,), torch.inf, dtype=torch.float64, device=co.device),
                                         condition=torch.zeros(count, dtype=torch.long, device=co.device),
                                         costs=None if constraint_costs is None else constraint_costs[names][position]))
                for name in names:
                    self.watch[name].append(key)
                self.refresh(key)

    def push(self, key):
        entry = self.entries[key]
        if 'ratio' in entry:
            ratio, member = entry['ratio'].min(0)
            ratio, member = float(ratio), int(member)
        else:
            ratio, member = entry['score'], 0
        entry['version'] += 1
        entry['best'] = ratio, key, entry['version'], member
        heapq.heappush(self.heap, entry['best'])

    def add_rewrite(self, names, rewrite, price):
        key = len(self.entries)
        self.entries.append(dict(names=names, rewrite=rewrite, price=price, version=0))
        for name in names:
            self.watch[name].append(key)
        self.refresh(key)

    def propose_rewrite(self, rewrite):
        return self.resolution.propose(rewrite.condition.assignments, rewrite.condition.edges, rewrite.structure.effect)

    def refresh(self, key):
        entry = self.entries[key]
        if entry.get('disabled'):
            return
        entry.pop('trial', None)
        if 'rewrite' in entry:
            try:
                entry['proposal'] = self.propose_rewrite(entry['rewrite'])
                gain = entry['proposal']['gain']
                price = 0. if entry['proposal']['implied'] else entry['price']
                entry['score'] = price / gain if gain > 0 else math.inf
            except sharing.InfeasibleEquality:
                entry['disabled'], entry['score'] = True, math.inf
            self.push(key)
            return
        members = torch.arange(len(entry['ratio']), device=self.co.device)
        costs = (entry['costs'] if entry['costs'] is not None else torch.stack([
            self.modules[condition.name].values(condition, members, 'cost', cut=True).clamp_min(0)
            for condition in entry['conditions']]))
        gain = sum(self.modules[part.name].values(part, members, 'count') for part in entry['parts'])
        gains = gain.to(costs).expand_as(costs).clone()
        for index, effect in enumerate(entry['effects']):
            if effect.fold_to is not None:
                destination = self.modules[effect.fold_to]
                columns = effect.parts[1].index.to(self.co.device)
                support = destination.active[:, columns].any(-1).T
                reused = ~destination.active[:, -1] & self.co.initial[effect.fold_to][:, -1]
                gains[index] -= (support & reused).sum(1)
        ratios = torch.where(gains > 0, costs / gains.clamp_min(1), torch.inf)
        entry['ratio'], entry['condition'] = ratios.min(0)
        self.push(key)

    def structural_proposal(self, entry, member):
        best, choice = math.inf, None
        for index, condition in enumerate(entry['conditions']):
            assignment = zero_assignment(condition, torch.tensor([member]), self.modules[condition.name].active.shape, self.co.device)
            try:
                proposal = self.resolution.propose((assignment,))
            except sharing.InfeasibleEquality:
                continue
            if proposal['gain'] <= 0:
                continue
            cost = (float(entry['costs'][index, member]) if entry['costs'] is not None else
                    float(self.modules[condition.name].values(condition, torch.tensor([member]), 'cost', cut=True).clamp_min(0)))
            if proposal['implied']:
                cost = 0.
            ratio = cost / proposal['gain']
            if ratio < best:
                best, choice = ratio, proposal
        return best, choice

    def accept(self, proposal):
        self.resolution.accept(proposal)
        dirty = set()
        for name in proposal['names']:
            self.modules[name].reset(self.resolution.active[name])
            dirty.update(self.watch[name])
        for key in sorted(dirty):
            self.refresh(key)
        if len(self.heap) > 4 * max(1, len(self.entries)):
            self.heap = [entry['best'] for entry in self.entries]
            heapq.heapify(self.heap)

    def best(self):
        while self.heap and self.heap[0][2] != self.entries[self.heap[0][1]]['version']:
            heapq.heappop(self.heap)
        return self.heap[0] if self.heap else (math.inf, None, None, None)

    def weights(self, quota):
        allowed = {name: mask & self.modules[name].counted &
                   ~(self.resolution.fixed[name] & self.resolution.target[name].ne(0)) for name, mask in self.scalars.items()}
        finite = sum(int(mask.sum()) for mask in allowed.values())
        threshold = kth(lambda: (self.modules[name].price.masked_fill(~mask, torch.inf) for name, mask in allowed.items()),
                        min(quota, finite)) if finite and quota else -math.inf
        values, sources, positions = [], [], []
        for source, (name, mask) in enumerate(allowed.items()):
            found = (self.modules[name].price.le(threshold) & mask).nonzero()
            values.append(self.modules[name].price[found[:, 0], found[:, 1]].cpu())
            sources.append(torch.full((len(found),), source, dtype=torch.long))
            positions.append(found.cpu())
        values = torch.cat(values + [torch.empty(0, dtype=torch.float64)]).double()
        sources = torch.cat(sources + [torch.empty(0, dtype=torch.long)])
        positions = torch.cat(positions + [torch.empty(0, 2, dtype=torch.long)])
        order = values.argsort(stable=True)
        return values[order], sources[order], positions[order]

    def deletion_substep(self, quota):
        values, sources, positions = self.weights(quota)
        scalars, pointer = list(self.scalars), 0
        while True:
            ratio, key, _, member = self.best()
            if self.resolution.gain >= quota and ratio != 0:
                break
            weight = float(values[pointer]) if pointer < len(values) else math.inf
            if key is not None and ratio < math.inf and ratio <= weight:
                entry = self.entries[key]
                if 'rewrite' in entry:
                    proposal = entry['proposal']
                    entry['disabled'], entry['score'] = True, math.inf
                    self.push(key)
                    self.resolution.cuts += 1
                    self.accept(proposal)
                elif entry.get('trial', (None,))[0] == member:
                    proposal = entry['trial'][1]
                    self.resolution.cuts += 1
                    self.accept(proposal)
                else:
                    actual, proposal = self.structural_proposal(entry, member)
                    entry['ratio'][member] = actual
                    entry['trial'] = member, proposal
                    self.push(key)
            elif pointer < len(values):
                end = int(torch.searchsorted(values, values.new_tensor(ratio), right=True))
                end = max(pointer + 1, min(end, pointer + quota - self.resolution.gain))
                block, owners = positions[pointer:end], sources[pointer:end]
                assignments = []
                for source in owners.unique().tolist():
                    name = scalars[source]
                    rows, cols = block[owners == source].T.to(self.co.device)
                    allowed = self.modules[name].counted[rows, cols] & ~(
                        self.resolution.fixed[name][rows, cols] & self.resolution.target[name][rows, cols].ne(0))
                    rows, cols = rows[allowed], cols[allowed]
                    if len(rows):
                        assignments.append(Assignment(name, 2, rows * self.modules[name].active.shape[1] + cols,
                                                      torch.zeros(len(rows), device=self.co.device)))
                if assignments:
                    proposal = self.resolution.propose(assignments)
                    if proposal['gain'] > 0:
                        self.accept(proposal)
                    else:
                        for assignment in assignments:
                            self.scalars[assignment.name].reshape(-1)[assignment.index] = False
                pointer = end
            else:
                values, sources, positions = self.weights(quota - self.resolution.gain)
                pointer = 0
                if not len(values):
                    break

class Pruner:

    def __init__(self, problem, branch):
        validate(branch)
        if branch.moduel_damage not in {"sum", "constraint"}:
            raise ValueError("moduel_damage must be sum or constraint")
        if branch.get("constraint_patterns", "basic") not in {"basic", "attention"}:
            raise ValueError("constraint_patterns is basic or attention")
        configuration = branch.get('sharing', {})
        if any(key not in {'parameter', 'row', 'column', 'matrix', 'neuron', 'head'} or scope not in {'local', 'global'}
               for key, scope in configuration.items()):
            raise ValueError('sharing keys are parameter, row, column, matrix, neuron or head; each value is local or global')
        if configuration and (branch.candidates == 'weights' or branch.moduel_damage != 'constraint'):
            raise ValueError('Sharing requires structural candidates and moduel_damage=constraint')
        if 'global' in configuration.values() and (branch.scope != 'global' or branch.module_curvature):
            raise ValueError('Global sharing pairs require scope=global and module_curvature=false')
        self.branch = branch
        self.canonicalization = branch.candidates != "weights"
        self.co = PruningState(problem, branch, canonicalization=self.canonicalization)
        self.extended = self.canonicalization and branch.moduel_damage == "constraint" and branch.get("constraint_patterns", "basic") == "attention"
        if self.extended:
            problem.extra["attention_constraints"] = True

    def weight_substep(self, group, store, quota, history):
        """One substep: score candidates, select deletions by one quota threshold, then compensate and clean up."""
        co, device = self.co, self.co.problem.device
        for unit in group:
            name, = unit[0]
            metric = co.metric(store, unit[0], inverses=True)
            value = co.value(name)
            store[("cost", name)] = co.parameter_costs(name, metric, value).masked_fill(
                ~(co.candidates(name) & value.ne(0)), torch.inf)
        threshold = kth(lambda: (store.get(("cost", unit[0][0]), device) for unit in group), quota) if quota else -torch.inf
        for unit in group:
            name, = unit[0]
            chosen = store.get(("cost", name), device) <= threshold
            if chosen.any():
                resolution = Resolution(co, (unit,))
                rows, cols = chosen.nonzero(as_tuple=True)
                assignment = Assignment(name, 2, rows * chosen.shape[1] + cols, torch.zeros(len(rows), device=device))
                resolution.accept(resolution.propose((assignment,)))
                co.compensate(resolution, store, history)
        return 0


    def substep(self, group, store, quota, history):
        """One substep: score, select deletions, then compensate and clean up each changed solve unit."""
        if not group:
            return 0
        if self.branch.candidates == "weights":
            return self.weight_substep(group, store, quota, history)
        co = self.co
        modules = {}
        rewrites = []
        available = tuple(name for names, _ in group for name in names)
        unit_for = {name: names for names, _ in group for name in names}
        def rewrite_names(seed):
            connected = set(seed)
            while True:
                previous = set(connected)
                connected = sharing.closure(connected, co.problem.extra.get('sharing', ()))
                connected.update(name for key in tuple(connected) for name in unit_for[key])
                if connected == previous:
                    return tuple(name for name in available if name in connected)
        def score_rewrites(names, structures, parameters, metric):
            for structure in structures:
                for rewrite in structure.candidates():
                    price = float(rewrite.condition.damage(parameters, metric))
                    if math.isfinite(price):
                        rewrites.append((names, rewrite.cpu(), price))
        structures = {names: co.structures(names, nested=True, constrain_key_bias=self.branch.moduel_damage == "sum")
                      for names, pattern in group}
        constraint_costs = {} if self.branch.moduel_damage == "constraint" else None
        for names, pattern in group:
            attention = [item for item in (pattern if isinstance(pattern, list) else [pattern])
                         if isinstance(item, AttentionGroup)] if self.extended else []
            for attention_group in attention:
                rewrite_unit = rewrite_names(names)
                metric = co.metric(store, rewrite_unit, inverses=True, unrestricted=True)
                parameters = {name: co.value(name) for name in rewrite_unit}
                score_rewrites(rewrite_unit, attention_rewrites(parameters, attention_group), parameters, metric)
            metric = co.metric(store, names, inverses=True)
            modules.update({name: Remaining(co, name, metric) for name in names})
            if constraint_costs is not None:
                constraint_costs[names] = [torch.stack([
                    co.constraint_costs(structures[names][index].conditions[condition], metric).clamp_min(0).to(
                        device=co.device, dtype=torch.float64) for index, condition in alternatives])
                    for alternatives in condition_groups(structures[names])]
        del metric
        for structure in sharing.rewrites(co, available, self.branch.get('sharing', {})):
            names = rewrite_names(part.name for condition in structure.conditions for edge in condition.edges for part in edge)
            metric = co.metric(store, names, inverses=True, unrestricted=True)
            parameters = {name: co.value(name) for name in names}
            score_rewrites(names, (structure,), parameters, metric)
        resolution = Resolution(co, group)
        ranking = Ranking(co, group, modules, structures, constraint_costs, resolution)
        for names, rewrite, price in rewrites:
            ranking.add_rewrite(names, rewrite, price)
        ranking.deletion_substep(quota)
        co.compensate(resolution, store, history)
        return resolution.cuts

    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        before = problem.remaining()
        if self.extended:
            for group in self.co.attention:
                self.co.cleanup_step({name: self.co.value(name) for name in group.names})
        result = self.co.step(target, self.substep, progress)
        result["new_removed"] = before - problem.remaining()
        result['shared_parameters'] = problem.extra.get('shared_parameters', 0)
        return result
