"""Budgeted candidate selection using cached costs and constraint/cleanup implications."""
from __future__ import annotations

import heapq
import math
import torch
from pruning.candidates.structures import Assignment, condition_groups
from pruning import constraints


def kth(chunks, rank, *, chunk_size=8_000_000):
    """Smallest threshold whose count of finite values reaches `rank`.

    `chunks()` yields score tensors once per radix pass. Temporary keys are chunked;
    the histogram lives on the device of the first chunk. Float64 bits become order-preserving
    unsigned keys: positives flip the sign bit, negatives flip all."""
    prefix, sign, device = 0, -(1 << 63), None
    for shift in range(56, -1, -8):
        histogram = None
        for values in chunks():
            device = device or values.device
            histogram = torch.zeros(256, dtype=torch.int64, device=device) if histogram is None else histogram
            for value in values.flatten().split(chunk_size):
                bits = value.to(device=device, dtype=torch.float64).view(torch.int64)
                keys = bits ^ ((bits >> 63) | sign)
                eligible = value.to(device).isfinite()
                if shift < 56:
                    eligible &= ((keys >> (shift + 8)) & ((1 << (56 - shift)) - 1)) == (prefix >> (shift + 8))
                histogram += torch.bincount((keys[eligible] >> shift) & 255, minlength=256)
        cumulative = (histogram if histogram is not None else torch.zeros(256, dtype=torch.int64)).cumsum(0)
        if rank > int(cumulative[-1]):
            raise ValueError("Requested removal exceeds the eligible candidates")
        bucket = int(torch.searchsorted(cumulative, cumulative.new_tensor(rank)))
        rank -= int(cumulative[bucket - 1]) if bucket else 0
        prefix |= bucket << shift
    key = prefix - (1 << 64) if prefix >= 1 << 63 else prefix
    return float(torch.tensor(key ^ sign if key < 0 else ~key, dtype=torch.int64).view(torch.float64))


class Remaining:
    def __init__(self, initial, active, price):
        self.initial = initial
        self.base_price = price.masked_fill(~active, 0.)
        self.reset(active)

    def reset(self, active):
        self.active = active
        self.counted = active & self.initial
        self.price = self.base_price.masked_fill(~active, 0.)
        self.rows = {'cost': self.price.sum(1, dtype=torch.float64), 'count': self.counted.sum(1)}
        self.cols = {'cost': self.price.sum(0, dtype=torch.float64), 'count': self.counted.sum(0)}

    def values(self, part, members, field):
        vector = (self.rows if part.axis == 0 else self.cols)[field]
        if field == 'cost' and part.axis == 0 and part.fan is not None:
            vector = vector - self.price[:, part.fan:].sum(1, dtype=vector.dtype)
        return vector[part.index[members.cpu()].to(vector.device)].sum(1)


class Ranking:
    def __init__(self, candidates, resolution):
        self.resolution = resolution
        self.device, self.initial = self.resolution.device, self.resolution.initial
        self.modules = {name: Remaining(candidates.parameters.initial[name], candidates.parameters.active[name], price)
                        for name, price in candidates.scalar_costs.items()}
        self.entries, self.heap = [], []
        self.scalars = ({name: candidates.parameters.initial[name] & candidates.parameters.live[name]
                         for names, _ in candidates.units for name in names} if candidates.weights else {})
        self.watch = {name: [] for name in self.modules}
        structures, constraint_costs = candidates.structures, candidates.constraint_costs
        for names in structures:
            for position, alternatives in enumerate(condition_groups(structures[names])):
                effects = tuple(structures[names][index] for index, _ in alternatives)
                conditions = tuple(effect.conditions[condition] for effect, (_, condition) in zip(effects, alternatives))
                count = len(effects[0].parts[0].index)
                key = len(self.entries)
                self.entries.append(dict(effects=effects, conditions=conditions,
                                         parts=effects[0].parts, version=0,
                                         ratio=torch.full((count,), torch.inf, dtype=torch.float64, device=self.device),
                                         costs=None if constraint_costs is None else constraint_costs[names][position]))
                for name in names:
                    self.watch[name].append(key)
                self.refresh(key)

        for names, rewrite, price in candidates.rewrites:
            key = len(self.entries)
            self.entries.append(dict(rewrite=rewrite, price=price, version=0))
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

    def refresh(self, key):
        entry = self.entries[key]
        if entry.get('disabled'):
            return
        entry.pop('trial', None)
        if 'rewrite' in entry:
            try:
                rewrite = entry['rewrite']
                proposal = self.resolution.propose(rewrite.condition.assignments, rewrite.condition.edges, rewrite.effect)
                gain = proposal['gain']
                price = 0. if proposal['implied'] else entry['price']
                entry['score'] = price / gain if gain > 0 else math.inf
            except constraints.InfeasibleEquality:
                entry['disabled'], entry['score'] = True, math.inf
            self.push(key)
            return
        members = torch.arange(len(entry['ratio']), device=self.device)
        costs = (entry['costs'] if entry['costs'] is not None else torch.stack([
            self.modules[condition.name].values(condition, members, 'cost').clamp_min(0)
            for condition in entry['conditions']]))
        gain = sum(self.modules[part.name].values(part, members, 'count') for part in entry['parts'])
        gains = gain.to(costs).expand_as(costs).clone()
        for index, effect in enumerate(entry['effects']):
            if effect.fold_to is not None:
                destination = self.modules[effect.fold_to]
                columns = effect.parts[1].index.to(self.device)
                support = destination.active[:, columns].any(-1).T
                reused = ~destination.active[:, -1] & self.initial[effect.fold_to][:, -1]
                gains[index] -= (support & reused).sum(1)
        ratios = torch.where(gains > 0, costs / gains.clamp_min(1), torch.inf)
        entry['ratio'] = ratios.amin(0)
        self.push(key)

    def structural_proposal(self, entry, member):
        best, choice = math.inf, None
        for index, condition in enumerate(entry['conditions']):
            assignment = condition.assignment(torch.tensor([member]), self.modules[condition.name].active.shape, self.device)
            try:
                proposal = self.resolution.propose((assignment,))
            except constraints.InfeasibleEquality:
                continue
            if proposal['gain'] <= 0:
                continue
            cost = (float(entry['costs'][index, member]) if entry['costs'] is not None else
                    float(self.modules[condition.name].values(condition, torch.tensor([member]), 'cost').clamp_min(0)))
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
                    rewrite = entry['rewrite']
                    proposal = self.resolution.propose(rewrite.condition.assignments, rewrite.condition.edges, rewrite.effect)
                    entry['disabled'], entry['score'] = True, math.inf
                    self.push(key)
                    self.resolution.cuts += 1
                    self.accept(proposal)
                elif entry.get('trial', (None,))[0] == member:
                    proposal = entry.pop('trial')[1]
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
                    rows, cols = block[owners == source].T.to(self.device)
                    allowed = self.modules[name].counted[rows, cols] & ~(
                        self.resolution.fixed[name][rows, cols] & self.resolution.target[name][rows, cols].ne(0))
                    rows, cols = rows[allowed], cols[allowed]
                    if len(rows):
                        assignments.append(Assignment(name, 2, rows * self.modules[name].active.shape[1] + cols,
                                                      torch.zeros(len(rows), device=self.device)))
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


def rank(candidates, quota, *, extended=False):
    resolution = constraints.Resolution(candidates.parameters, candidates.units, extended=extended)
    ranking = Ranking(candidates, resolution)
    ranking.deletion_substep(quota)
    return ranking.resolution


def rank_weights(group, store, quota):
    """Select weights by threshold without materializing a model-wide constraint snapshot."""
    threshold = kth(lambda: (store[("cost", unit[0][0])] for unit in group), quota) if quota else -torch.inf
    for unit in group:
        name, = unit[0]
        chosen = store[("cost", name)] <= threshold
        if chosen.any():
            yield unit, chosen
