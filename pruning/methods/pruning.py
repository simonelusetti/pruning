"""Structural ranking with summed parameter damage or joint linear-constraint damage, and unique cleanup gains."""
from __future__ import annotations

import heapq
import math
import torch
from pruning.methods.kfac import Coefficients, validate
from pruning.models.base import full
from pruning.nnprune.streaming import kth
from pruning.nnprune.structures import condition_groups
from pruning.nnprune.canonicalize.attention import AttentionGroup
from pruning.nnprune.attention_conditions import attention_rewrites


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

    def retain_bias(self, rows, initial):
        rows = rows[~self.active[rows, -1]]
        counted = initial[rows, -1].long()
        self.active[rows, -1] = True
        self.counted[rows, -1] = counted.bool()
        self.rows["active"][rows] += 1
        self.rows["count"][rows] += counted
        self.cols["active"][-1] += len(rows)
        self.cols["count"][-1] += counted.sum()
        return int(counted.sum()), rows


class Ranking:
    def __init__(self, co, group, modules, structures, constraint_costs=None, prepare_rewrite=None):
        self.co, self.entries, self.heap = co, [], []
        self.rewrites, self.rewrite_watch, self.reserved = {}, {name: [] for name in modules}, set()
        self.prepare_rewrite = prepare_rewrite
        self.module_unit = {name: names for names, _ in group for name in names}
        self.planned_gain = {names: 0 for names, _ in group}
        self.modules = modules
        self.watch = {name: ([], []) for name in self.modules}
        self.fold_watch = {name: set() for name in self.modules}
        self.reserved_bias = {name: torch.zeros(module.active.shape[0], dtype=torch.bool, device=co.device)
                              for name, module in modules.items()}
        self.chunks, self.chosen, self.scalars = {}, {}, {}
        for names, _ in group:
            chunks, chosen = self.chunks[names], self.chosen[names] = [], []
            if co.branch.candidates != "structure":
                for name in names:
                    module = self.modules[name]
                    self.scalars[name] = names, len(chunks), co.candidates(name).to(co.device) & module.counted[:, :module.price.shape[1]]
                    chunks.append({"name": name})
                    chosen.append(torch.zeros_like(module.price, dtype=torch.bool))
            for position, alternatives in enumerate(condition_groups(structures[names])):
                effects = tuple(structures[names][index] for index, _ in alternatives)
                conditions = tuple(effect.conditions[condition] for effect, (_, condition) in zip(effects, alternatives))
                parts = effects[0].parts
                count = len(parts[0].index)
                condition = torch.zeros(count, dtype=torch.long, device=co.device)
                key = len(self.entries)
                self.entries.append({"names": names, "position": len(chunks), "parts": parts,
                                     "effects": effects, "conditions": conditions,
                                     "ratio": torch.full((count,), torch.inf, dtype=torch.float64, device=co.device),
                                     "costs": None if constraint_costs is None else constraint_costs[names][position],
                                     "condition": condition, "version": 0})
                chunks.append({"alternatives": alternatives, "condition": condition.clone()})
                chosen.append(torch.zeros(count, dtype=torch.bool, device=co.device))
                for part in parts:
                    length = self.modules[part.name].active.shape[part.axis]
                    owner = torch.full((length,), -1, dtype=torch.long, device=co.device)
                    index = part.index.to(co.device)
                    owner[index.flatten()] = torch.arange(count, device=co.device)[:, None].expand_as(index).flatten()
                    self.watch[part.name][part.axis].append((key, owner))
                for effect in effects:
                    if effect.fold_to is not None:
                        self.fold_watch[effect.fold_to].add(key)
                self.refresh(key)

    def add_rewrite(self, names, rewrite, price, gain):
        key = len(self.entries)
        self.planned_gain.setdefault(names, 0)
        self.entries.append({"rewrite": rewrite, "names": names, "base_gain": gain, "price": price, "version": 0})
        for name in names:
            self.rewrite_watch[name].append(key)
        self.refresh_rewrite(key)

    def refresh_rewrite(self, key):
        entry = self.entries[key]
        gain = entry["gain"] = entry["base_gain"] - self.planned_gain[entry["names"]]
        ratio = math.inf if gain <= 0 else -math.inf if entry["price"] == 0 else entry["price"] / gain
        entry["version"] += 1
        entry["best"] = ratio, key, entry["version"], 0
        heapq.heappush(self.heap, entry["best"])

    def disable(self, keys):
        for key in set(keys):
            entry = self.entries[key]
            entry["version"] += 1
            entry["best"] = math.inf, key, entry["version"], 0
            if "ratio" in entry:
                entry["ratio"].fill_(math.inf)
            heapq.heappush(self.heap, entry["best"])

    def reserve(self, names):
        self.reserved.update(names)
        keys = [key for name in names for key in self.rewrite_watch[name]]
        keys += [key for name in names for axis in self.watch[name] for key, _ in axis]
        self.disable(keys)

    def folding(self, structure, members):
        if structure.fold_to is None:
            return None
        target = self.modules[structure.fold_to]
        index = structure.parts[1].index[members.cpu()].to(self.co.device)
        return target.active[:, index].any(-1).T

    def refresh(self, key, members=None):
        entry = self.entries[key]
        members = torch.arange(len(entry["ratio"]), device=self.co.device) if members is None else members
        # A joint condition price cannot be discounted by subtracting standalone parameter scores.
        costs = (entry["costs"][:, members] if entry["costs"] is not None else
                 torch.stack([self.modules[condition.name].values(condition, members, "cost", cut=True).clamp_min(0)
                              for condition in entry["conditions"]]))
        counts = torch.stack([self.modules[condition.name].values(condition, members, "active", cut=True)
                              for condition in entry["conditions"]])
        gain = sum(self.modules[part.name].values(part, members, "count") for part in entry["parts"])
        active = sum(self.modules[part.name].values(part, members, "active") for part in entry["parts"])
        gains = gain.to(costs).expand_as(costs).clone()
        # Compensation fixes the constant later; reserve every destination slot its effect could reuse.
        for index, effect in enumerate(entry["effects"]):
            support = self.folding(effect, members)
            if support is not None:
                target = self.modules[effect.fold_to]
                reused = ~target.active[:, -1] & self.co.initial[effect.fold_to][:, -1]
                gains[index] -= (support & reused).sum(1)
        ratios = torch.where(gains > 0, costs / gains.clamp_min(1), torch.inf)
        ratio, condition = ratios.min(0)
        complete = counts.eq(0).any(0) & active.gt(0)
        condition = torch.where(complete, gains.masked_fill(counts.ne(0), -torch.inf).argmax(0), condition)
        # Satisfied conditions still trigger free canonicalization at the quota.
        ratio = ratio.masked_fill(complete, -torch.inf).nan_to_num(nan=torch.inf, posinf=torch.inf, neginf=-torch.inf)
        entry["ratio"][members], entry["condition"][members] = ratio, condition
        ratio, member = entry["ratio"].min(0)
        entry["version"] += 1
        entry["best"] = float(ratio), key, entry["version"], int(member)
        heapq.heappush(self.heap, entry["best"])

    def update(self, changes, folding=None):
        dirty, total, rewrite_dirty = {}, 0, set()
        for name, rows, cols in changes:
            rewrite_dirty.update(self.rewrite_watch[name])
            gain, rows, cols = self.modules[name].remove(rows, cols)
            total += gain
            self.planned_gain[self.module_unit[name]] += gain
            if rows.numel() and cols.numel() and (cols == self.modules[name].active.shape[1] - 1).any():
                for key in self.fold_watch[name]:
                    dirty.setdefault(key, []).append(torch.arange(len(self.entries[key]["ratio"]), device=self.co.device))
            for axis, indices in enumerate((rows, cols)):
                for key, owner in self.watch[name][axis]:
                    members = owner[indices]
                    dirty.setdefault(key, []).append(members[members >= 0])
        if folding is not None:
            name, rows = folding
            self.reserved_bias[name][rows] = True
            reused, rows = self.modules[name].retain_bias(rows, self.co.initial[name])
            total -= reused
            self.planned_gain[self.module_unit[name]] -= reused
            rewrite_dirty.update(self.rewrite_watch[name])
            for key, owner in self.watch[name][0]:
                members = owner[rows]
                dirty.setdefault(key, []).append(members[members >= 0])
            for key in self.fold_watch[name]:
                dirty.setdefault(key, []).append(torch.arange(len(self.entries[key]["ratio"]), device=self.co.device))
        for key, members in dirty.items():
            members = torch.cat(members).unique()
            if len(members):
                self.refresh(key, members)
        for key in rewrite_dirty:
            self.refresh_rewrite(key)
        if len(self.heap) > 4 * max(1, len(self.entries)):
            self.heap = [entry["best"] for entry in self.entries]
            heapq.heapify(self.heap)
        return total

    def best(self):
        while self.heap and self.heap[0][2] != self.entries[self.heap[0][1]]["version"]:
            heapq.heappop(self.heap)
        return self.heap[0] if self.heap else (math.inf, None, None, None)

    def weights(self, quota):
        allowed_now = {}
        for name, (names, index, allowed) in self.scalars.items():
            allowed = allowed & self.modules[name].counted & ~self.chosen[names][index]
            if name in self.reserved:
                allowed = torch.zeros_like(allowed)
            # A folded slot's new value cannot be priced until the next scoring pass.
            allowed[:, -1] &= ~self.reserved_bias[name]
            allowed_now[name] = allowed
        finite = sum(int(allowed.sum()) for allowed in allowed_now.values())
        def scores():
            for name, allowed in allowed_now.items():
                yield self.modules[name].price.masked_fill(~allowed, torch.inf)
        threshold = kth(scores, min(quota, finite)) if finite and quota else -math.inf
        values, sources, positions = [], [], []
        for source, (name, allowed) in enumerate(allowed_now.items()):
            found = (self.modules[name].price.le(threshold) & allowed).nonzero()
            values.append(self.modules[name].price[found[:, 0], found[:, 1]].cpu())
            sources.append(torch.full((len(found),), source, dtype=torch.long))
            positions.append(found.cpu())
        values = torch.cat(values + [torch.empty(0, dtype=torch.float64)]).double()
        sources = torch.cat(sources + [torch.empty(0, dtype=torch.long)])
        positions = torch.cat(positions + [torch.empty(0, 2, dtype=torch.long)])
        order = values.argsort()
        return values[order], sources[order], positions[order]

    def deletion_substep(self, quota):
        """Deletion substep: select a set with discounted costs and unique cleanup gains."""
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
                if "rewrite" in entry:
                    if "prepared" not in entry:
                        prepared = self.prepare_rewrite(entry["names"], entry["rewrite"])
                        if prepared["gain"] <= 0 or not math.isfinite(prepared["price"]):
                            self.disable([key])
                            continue
                        entry["prepared"], entry["base_gain"], entry["price"] = prepared, prepared["gain"], prepared["price"]
                        self.refresh_rewrite(key)
                        continue
                    self.rewrites[entry["names"]] = entry["prepared"]
                    total += entry["gain"]
                    # The atomic rewrite replaces this unit's earlier proposals; refund their coverage exactly.
                    for picked in self.chosen.get(entry["names"], ()):
                        picked.zero_()
                    self.reserve(entry["names"])
                    continue
                names, index = entry["names"], entry["position"]
                self.chosen[names][index][member] = True
                self.chunks[names][index]["condition"][member] = entry["condition"][member]
                effect = entry["effects"][int(entry["condition"][member])]
                support = self.folding(effect, torch.tensor([member], device=self.co.device))
                folding = None if support is None else (effect.fold_to, support[0].nonzero().flatten())
                changes = [(part.name, part.index[member].to(self.co.device) if part.axis == 0 else None,
                            part.index[member].to(self.co.device) if part.axis == 1 else None) for part in entry["parts"]]
                total += self.update(changes, folding)
            elif pointer < len(values):
                # Below the current structural minimum, scalar additions cannot improve a structure's ratio.
                end = int(torch.searchsorted(values, values.new_tensor(ratio), right=True))
                end = max(pointer + 1, min(end, pointer + quota - total))
                block, owners, changes = positions[pointer:end], sources[pointer:end], []
                for source in owners.unique().tolist():
                    name = scalars[source]
                    if name in self.reserved:
                        continue
                    rows, cols = block[owners == source].T.to(self.co.device)
                    live = self.modules[name].active[rows, cols]
                    live &= ~((cols == self.modules[name].active.shape[1] - 1) & self.reserved_bias[name][rows])
                    rows, cols = rows[live], cols[live]
                    names, index, _ = self.scalars[name]
                    self.chosen[names][index][rows, cols] = True
                    changes.append((name, rows, cols))
                total += self.update(changes)
                pointer = end
            else:
                values, sources, positions = self.weights(quota - total)
                pointer = 0
                if not len(values):
                    break
        return self.chunks, self.chosen, self.rewrites


class Pruner:

    def __init__(self, problem, branch):
        validate(branch)
        if branch.moduel_damage not in {"sum", "constraint"}:
            raise ValueError("moduel_damage must be sum or constraint")
        if branch.get("constraint_patterns", "basic") not in {"basic", "attention"}:
            raise ValueError("constraint_patterns is basic or attention")
        self.branch = branch
        self.canonicalization = branch.candidates != "weights"
        self.co = Coefficients(problem, branch, canonicalization=self.canonicalization)
        self.extended = self.canonicalization and branch.moduel_damage == "constraint" and branch.get("constraint_patterns", "basic") == "attention"
        if self.extended:
            problem.extra["attention_constraints"] = True

    def structures(self, unit):
        return (self.co.structures(unit[1], nested=True, constrain_key_bias=self.branch.moduel_damage == "sum")
                if self.branch.candidates != "weights" else [])

    def weight_substep(self, group, store, quota, history):
        """One substep: score candidates, select deletions by one quota threshold, then compensate and clean up."""
        co, device, metrics = self.co, self.co.problem.device, {}
        for unit in group:
            name, = unit[0]
            metric = co.metric(store, unit[0], inverses=True)
            value = co.value(name)
            store[("cost", name)] = co.parameter_costs(name, metric, value).masked_fill(
                ~(co.candidates(name) & value.ne(0)), torch.inf)
            if len(group) == 1:
                metrics[name] = metric
        threshold = kth(lambda: (store.get(("cost", unit[0][0]), device) for unit in group), quota) if quota else -torch.inf
        for unit in group:
            name, = unit[0]
            metric = metrics[name] if name in metrics else co.metric(store, unit[0], inverses=True)
            chosen = store.get(("cost", name), device) <= threshold
            co.compensate_and_cleanup(unit, [{"name": name}], [chosen], [], metric, history)
        return 0


    def substep(self, group, store, quota, history):
        """One substep: score, select deletions, then compensate and clean up each changed solve unit."""
        if not group:
            return 0
        if self.branch.candidates == "weights":
            return self.weight_substep(group, store, quota, history)
        co = self.co
        modules, metrics = {}, {}
        rewrites = []
        structures = {unit[0]: self.structures(unit) for unit in group}
        constraint_costs = {} if self.branch.moduel_damage == "constraint" else None
        for names, pattern in group:
            if self.extended and isinstance(pattern, AttentionGroup):
                metric = co.metric(store, names, inverses=True, unrestricted=True)
                parameters = {name: co.value(name) for name in names}
                for structure in attention_rewrites(parameters, pattern):
                    for rewrite in structure.candidates():
                        gain = rewrite.reward(parameters, co.initial)
                        if gain > 0:
                            price = float(rewrite.condition.damage(parameters, metric))
                            if math.isfinite(price):
                                rewrites.append((names, rewrite.cpu(), price, gain))
            metric = co.metric(store, names, inverses=True)
            modules.update({name: Remaining(co, name, metric) for name in names})
            if constraint_costs is not None:
                constraint_costs[names] = [torch.stack([
                    co.constraint_costs(structures[names][index].conditions[condition], metric).clamp_min(0).to(
                        device=co.device, dtype=torch.float64) for index, condition in alternatives])
                    for alternatives in condition_groups(structures[names])]
            if len(group) == 1:
                metrics[names] = metric
        del metric
        def prepare(names, rewrite):
            metric = co.metric(store, names, inverses=True, unrestricted=True)
            return co.prepare_rewrite(names, rewrite, metric)
        ranking = Ranking(co, group, modules, structures, constraint_costs, prepare)
        for names, rewrite, price, gain in rewrites:
            ranking.add_rewrite(names, rewrite, price, gain)
        chunks, chosen, rewrites = ranking.deletion_substep(quota)
        del ranking, modules
        cuts = 0
        for unit in group:
            if unit[0] in rewrites:
                cuts += co.apply_rewrite(unit, rewrites[unit[0]], history)
                continue
            metric = metrics[unit[0]] if unit[0] in metrics else co.metric(store, unit[0], inverses=True)
            cuts += co.compensate_and_cleanup(unit, chunks[unit[0]], chosen[unit[0]], structures[unit[0]], metric, history)
        return cuts

    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        before = problem.remaining()
        if self.extended:
            for group in self.co.attention:
                self.co.cleanup_step({name: self.co.value(name) for name in group.names})
        result = self.co.step(target, self.substep, progress)
        result["new_removed"] = before - problem.remaining()
        return result
