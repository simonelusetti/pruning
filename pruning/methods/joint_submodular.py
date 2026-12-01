"""Structural ranking with fixed parameter costs, discounted cuts and unique cleanup savings."""
from __future__ import annotations

import heapq
import math
import torch
from pruning.methods.kfac import Coefficients, trusted, validate
from pruning.models.base import full
from pruning.nnprune.streaming import kth


class Remaining:
    """Row/column sums for the planned state, separate from the unchanged model used for compensation."""
    def __init__(self, co, name, metric):
        device = co.device
        self.active = full(co.modules[name]).ne(0).to(device) & co.problem.extra["live"][name]
        self.counted = self.active & co.initial[name]
        self.price = co.parameter_costs(name, metric).to(device)
        self.price.masked_fill_(~self.active[:, :self.price.shape[1]], 0.)
        self.rows = {"cost": self.price.sum(1, dtype=torch.float64),
                     "active": self.active.sum(1), "count": self.counted.sum(1)}
        self.cols = {"cost": self.price.sum(0, dtype=torch.float64),
                     "active": self.active.sum(0), "count": self.counted.sum(0)}

    def values(self, part, members, field, *, cut=False):
        vector = (self.rows if part.axis == 0 else self.cols)[field]
        if cut and part.axis == 0 and part.fan is not None:
            matrix = self.price if field == "cost" else self.active
            vector = vector - matrix[:, part.fan:].sum(1, dtype=vector.dtype)
        return vector[part.index[members.cpu()].to(vector.device)].sum(1)

    def remove(self, rows=None, cols=None):
        if rows is not None and cols is not None:
            live = self.active[rows, cols]
            rows, cols = rows[live], cols[live]
            counted = self.counted[rows, cols].long()
            cost = self.price[rows, cols].double()
            for vectors, index in ((self.rows, rows), (self.cols, cols)):
                vectors["cost"].index_add_(0, index, -cost)
                vectors["active"].index_add_(0, index, -torch.ones_like(index))
                vectors["count"].index_add_(0, index, -counted)
            self.active[rows, cols] = self.counted[rows, cols] = False
            self.price[rows, cols] = 0
            return int(counted.sum()), rows, cols
        axis, index = (0, rows) if rows is not None else (1, cols)
        live = self.active[index] if axis == 0 else self.active[:, index]
        counted = self.counted[index] if axis == 0 else self.counted[:, index]
        priced = index if axis == 0 else index[index < self.price.shape[1]]
        cost = self.price[priced] if axis == 0 else self.price[:, priced]
        own, other = (self.rows, self.cols) if axis == 0 else (self.cols, self.rows)
        other["active"] -= live.sum(axis)
        other["count"] -= counted.sum(axis)
        other["cost"] -= cost.sum(axis, dtype=torch.float64)
        for field in own:
            own[field][priced if field == "cost" else index] = 0
        changed = live.any(axis).nonzero().flatten()
        gain = int(counted.sum())
        if axis == 0:
            self.active[index] = self.counted[index] = False
            self.price[index] = 0
            return gain, index, changed
        self.active[:, index] = self.counted[:, index] = False
        self.price[:, priced] = 0
        return gain, changed, index


class Ranking:
    def __init__(self, co, group, modules, structures):
        self.co, self.entries, self.heap = co, [], []
        self.modules = modules
        self.watch = {name: ([], []) for name in self.modules}
        self.chunks, self.chosen, self.scalars = {}, {}, {}
        for names, _ in group:
            chunks, chosen = self.chunks[names], self.chosen[names] = [], []
            if co.branch.unit != "neuron":
                for name in names:
                    module = self.modules[name]
                    self.scalars[name] = names, len(chunks), co.candidates(name).to(co.device) & module.counted[:, :module.price.shape[1]]
                    chunks.append({"name": name})
                    chosen.append(torch.zeros_like(module.price, dtype=torch.bool))
            for position, structure in enumerate(structures[names]):
                count = len(structure.parts[0].index)
                choice = torch.zeros(count, dtype=torch.long, device=co.device)
                key = len(self.entries)
                self.entries.append({"names": names, "position": len(chunks), "structure": structure,
                                     "ratio": torch.full((count,), torch.inf, dtype=torch.float64, device=co.device),
                                     "choice": choice, "version": 0})
                chunks.append({"structure": position, "choice": choice.clone()})
                chosen.append(torch.zeros(count, dtype=torch.bool, device=co.device))
                for part in structure.parts:
                    length = self.modules[part.name].active.shape[part.axis]
                    owner = torch.full((length,), -1, dtype=torch.long, device=co.device)
                    index = part.index.to(co.device)
                    owner[index.flatten()] = torch.arange(count, device=co.device)[:, None].expand_as(index).flatten()
                    self.watch[part.name][part.axis].append((key, owner))
                self.refresh(key)

    def refresh(self, key, members=None):
        entry = self.entries[key]
        structure = entry["structure"]
        members = torch.arange(len(entry["ratio"]), device=self.co.device) if members is None else members
        costs = torch.stack([self.modules[cut.name].values(cut, members, "cost", cut=True).clamp_min(0)
                             for cut in structure.cuts])
        counts = torch.stack([self.modules[cut.name].values(cut, members, "active", cut=True) for cut in structure.cuts])
        gain = sum(self.modules[part.name].values(part, members, "count") for part in structure.parts)
        active = sum(self.modules[part.name].values(part, members, "active") for part in structure.parts)
        cost, choice = costs.min(0)
        complete = counts.eq(0).any(0) & active.gt(0)
        choice = torch.where(complete, counts.ne(0).long().argmin(0), choice)
        ratio = torch.where(gain > 0, cost / gain.clamp_min(1), torch.inf)
        # Finish already completed cuts even at the quota: this is cleanup, not another paid deletion.
        ratio = ratio.masked_fill(complete, -torch.inf).nan_to_num(nan=torch.inf, posinf=torch.inf, neginf=-torch.inf)
        entry["ratio"][members], entry["choice"][members] = ratio, choice
        ratio, member = entry["ratio"].min(0)
        entry["version"] += 1
        entry["best"] = float(ratio), key, entry["version"], int(member)
        heapq.heappush(self.heap, entry["best"])

    def update(self, changes):
        dirty, total = {}, 0
        for name, rows, cols in changes:
            gain, rows, cols = self.modules[name].remove(rows, cols)
            total += gain
            for axis, indices in enumerate((rows, cols)):
                for key, owner in self.watch[name][axis]:
                    members = owner[indices]
                    dirty.setdefault(key, []).append(members[members >= 0])
        for key, members in dirty.items():
            members = torch.cat(members).unique()
            if len(members):
                self.refresh(key, members)
        if len(self.heap) > 4 * max(1, len(self.entries)):
            self.heap = [entry["best"] for entry in self.entries]
            heapq.heapify(self.heap)
        return total

    def best(self):
        while self.heap and self.heap[0][2] != self.entries[self.heap[0][1]]["version"]:
            heapq.heappop(self.heap)
        return self.heap[0] if self.heap else (math.inf, None, None, None)

    def weights(self, quota):
        finite = sum(int(allowed.sum()) for _, _, allowed in self.scalars.values())
        def scores():
            for name, (_, _, allowed) in self.scalars.items():
                yield self.modules[name].price.masked_fill(~allowed, torch.inf), None
        threshold = kth(scores, min(quota, finite)) if finite and quota else -math.inf
        values, sources, positions = [], [], []
        for source, (name, (_, _, allowed)) in enumerate(self.scalars.items()):
            found = (self.modules[name].price.le(threshold) & allowed).nonzero()
            values.append(self.modules[name].price[found[:, 0], found[:, 1]].cpu())
            sources.append(torch.full((len(found),), source, dtype=torch.long))
            positions.append(found.cpu())
        values = torch.cat(values + [torch.empty(0, dtype=torch.float64)]).double()
        sources = torch.cat(sources + [torch.empty(0, dtype=torch.long)])
        positions = torch.cat(positions + [torch.empty(0, 2, dtype=torch.long)])
        order = values.argsort()
        return values[order], sources[order], positions[order]

    def select(self, quota):
        values, sources, positions = self.weights(quota)
        scalars = list(self.scalars)
        total, pointer = 0, 0
        while True:
            ratio, key, _, member = self.best()
            if total >= quota and ratio != -math.inf:
                break
            weight = float(values[pointer]) if pointer < len(values) else math.inf
            if key is not None and ratio < math.inf and ratio <= weight:
                entry = self.entries[key]
                names, index, structure = entry["names"], entry["position"], entry["structure"]
                self.chosen[names][index][member] = True
                self.chunks[names][index]["choice"][member] = entry["choice"][member]
                changes = [(part.name, part.index[member].to(self.co.device) if part.axis == 0 else None,
                            part.index[member].to(self.co.device) if part.axis == 1 else None) for part in structure.parts]
                total += self.update(changes)
            elif pointer < len(values):
                # Below the current structural minimum, scalar additions cannot improve a structure's ratio.
                end = int(torch.searchsorted(values, values.new_tensor(ratio), right=True))
                end = max(pointer + 1, min(end, pointer + quota - total))
                block, owners, changes = positions[pointer:end], sources[pointer:end], []
                for source in owners.unique().tolist():
                    name = scalars[source]
                    rows, cols = block[owners == source].T.to(self.co.device)
                    live = self.modules[name].active[rows, cols]
                    rows, cols = rows[live], cols[live]
                    names, index, _ = self.scalars[name]
                    self.chosen[names][index][rows, cols] = True
                    changes.append((name, rows, cols))
                total += self.update(changes)
                pointer = end
            else:
                break
        return self.chunks, self.chosen


class JointSubmodular:
    cleanup = True

    def __init__(self, problem, branch):
        validate(branch, curvatures=("kfac",))
        if branch.options.pricing != "additive":
            raise ValueError("joint_submodular uses pricing=additive")
        self.branch, self.options = branch, branch.options
        self.co = Coefficients(problem, branch, cleanup=self.cleanup)

    def structures(self, unit):
        return self.co.structures(unit[1], nested=True) if self.branch.unit != "weight" else []

    def prune(self, group, store, quota, history):
        if not group:
            return 0
        co = self.co
        modules, metrics = {}, {}
        for names, _ in group:
            metric = co.metric(store, names, inverses=True)
            modules.update({name: Remaining(co, name, metric) for name in names})
            if len(group) == 1:
                metrics[names] = metric
        del metric
        structures = {unit[0]: self.structures(unit) for unit in group}
        ranking = Ranking(co, group, modules, structures)
        chunks, chosen = ranking.select(quota)
        del ranking, modules
        cuts = 0
        for unit in group:
            metric = metrics[unit[0]] if unit[0] in metrics else co.metric(store, unit[0], inverses=True)
            cuts += co.apply(unit, chunks[unit[0]], chosen[unit[0]], structures[unit[0]], metric, history)
        return cuts

    @trusted
    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        return self.co.step(target, self.prune, progress)
