"""Joint submodular: greedy cover over weights and the structures that cleanup implies.

Candidates are every deletable coefficient plus every removable structure (hidden neurons, attention value/output and
query/key dimensions, whole heads), each removed by any one of its cuts. A candidate's reward is the parameters it newly
covers, so the savings K are a coverage function, exact for cleanup; its cost is the K-FAC damage. Each pass greedily
takes the lowest damage per newly covered parameter: structures one at a time with their exact compensation (rank-one
per deleted row or column), weights in the order scored at the start of the pass. A converged AXB solve per changed
module then compensates the pass exactly. With target=labels a weight's cost also carries g'delta."""
from __future__ import annotations

import math
import torch
from pruning.methods.kfac import Coefficients, blocks, conditioned, structure_costs, trusted, validate
from pruning.nnprune.kronecker import KFAC, damage, inverse, masked_cg
from pruning.nnprune.streaming import kth


def downdate(matrix, index):
    """Drop one coordinate from the inverse of a restricted factor (the Schur complement)."""
    if matrix[index, index] > 0:
        matrix -= torch.outer(matrix[:, index], matrix[index, :]) / matrix[index, index]
        matrix[index, :] = matrix[:, index] = 0


class Module:
    """One affine matrix during a pass: working values, restricted factor inverses and what is still uncovered. Row
    cuts take the first `fan` columns; the rest of the row (the bias, under affine) stays free to compensate."""
    def __init__(self, co, name, factors, fan, columns):
        compensate = co.branch.compensation == "full"
        self.reference = co.value(name)
        self.value = self.reference.clone()
        self.a, self.b = factors
        self.fixed = ~co.live(name)
        self.free = ~self.fixed
        self.p = inverse(self.b, self.free.any(1))
        self.q = inverse(self.a, self.free.any(0))
        live = co.problem.extra["live"][name].to(self.value.device)
        self.open = co.initial[name].to(self.value.device) & live
        if name in co.protected:
            self.open[:, -1] = False
        self.row_open, self.col_open = self.open.sum(1), self.open.sum(0)
        self.deleted = torch.zeros_like(self.free)
        self.fan = fan or co.modules[name].in_features
        self.moments = (conditioned(self.a, self.fan) if compensate else self.a[:self.fan, :self.fan]) if fan else None
        self.wa = self.value[:, :self.fan] @ self.moments if fan else None
        self.bw = self.b @ self.value if columns else None
        self.g = co.linear.get(name)

    def update(self, x, y):
        self.value += torch.outer(x, y)
        if self.wa is not None:
            self.wa += torch.outer(x, y[:self.fan] @ self.moments)
        if self.bw is not None:
            self.bw += torch.outer(self.b @ x, y)

    def drop_row(self, index):
        downdate(self.p, index)
        self.free[index] = False

    def drop_col(self, index):
        downdate(self.q, index)
        self.free[:, index] = False

    def cover_row(self, index):
        newly = self.open[index].clone()
        self.open[index] = False
        self.row_open[index] = 0
        self.col_open -= newly.long()
        return int(newly.sum())

    def cover_col(self, index):
        newly = self.open[:, index].clone()
        self.open[:, index] = False
        self.col_open[index] = 0
        self.row_open -= newly.long()
        return int(newly.sum())

    def zero(self, rows, cols, elements=1 << 26):
        """Delete single weights (no compensation until the round's solve); returns how many were newly covered."""
        eligible = self.free[rows, cols] & self.open[rows, cols]
        rows, cols = rows[eligible], cols[eligible]
        values = self.value[rows, cols].clone()
        self.value[rows, cols] = 0
        self.deleted[rows, cols] = True
        self.free[rows, cols] = False
        # Each deleted weight gathers one factor row, so chunks are sized by elements to bound the transient memory.
        chunk = max(1, elements // max(self.a.shape[0], self.b.shape[0]))
        for start in range(0, len(rows), chunk):
            r, c, v = rows[start:start + chunk], cols[start:start + chunk], values[start:start + chunk]
            if self.wa is not None:
                inside = c < self.fan
                self.wa.index_add_(0, r[inside], -v[inside, None] * self.moments[c[inside]])
            if self.bw is not None:
                self.bw.index_add_(1, c, -(self.b[:, r] * v))
        newly = self.open[rows, cols].clone()
        self.open[rows, cols] = False
        self.row_open.index_add_(0, rows, -newly.long())
        self.col_open.index_add_(0, cols, -newly.long())
        return int(newly.sum())

    def weight_scores(self, candidates, compensate):
        # Without compensation a deletion costs its OBD diagonal term, not its compensated OBS cost.
        scale = (1 / (self.p.diag()[:, None] * self.q.diag()[None, :]) if compensate else
                 self.b.diag()[:, None] * self.a.diag()[None, :])
        cost = .5 * self.value.square() * scale
        if self.g is not None:
            p, q = self.p.diag(), self.q.diag()
            cost = cost - self.value * (self.p @ self.g @ self.q / (p[:, None] * q[None, :]) if compensate else self.g)
        usable = candidates & self.free & self.open[:, :self.value.shape[1]] & self.value.ne(0)
        return cost.masked_fill(~usable | ~cost.isfinite(), torch.inf)


class JointSubmodular:
    cleanup = True

    def __init__(self, problem, branch):
        validate(branch, curvatures=("kfac",))
        self.branch, self.options = branch, branch.options
        self.co = Coefficients(problem, branch, cleanup=self.cleanup)

    def structures(self, units):
        """Removable structures of these units, whole heads included: coverage handles their overlap."""
        if self.branch.unit == "weight":
            return []
        return [structure for _, pair in units for structure in self.co.structures(pair, nested=True)]

    def scores(self, structure, modules):
        """Cost per newly covered parameter of removing each unit, its cheapest cut, and that cost."""
        compensate, costs, size = self.branch.compensation == "full", [], 0
        for cut in structure.cuts:
            module = modules[cut.name]
            if cut.axis == 0:
                weights = blocks(module.p if compensate else module.b, cut.index, invert=compensate)
                costs.append(structure_costs(module.wa, module.value[:, :module.fan], weights, cut))
            else:
                weights = blocks(module.q if compensate else module.a, cut.index, invert=compensate)
                costs.append(structure_costs(module.bw, module.value, weights, cut))
        for part in structure.parts:
            module = modules[part.name]
            size = size + (module.row_open if part.axis == 0 else module.col_open)[part.index.to(module.value.device)].sum(1)
        cost, choice = torch.stack([torch.nan_to_num(cost, nan=math.inf) for cost in costs]).min(0)
        return torch.where((size > 0) & cost.isfinite(), cost / size.clamp_min(1), torch.inf), choice, cost

    def cut(self, structure, unit, option, modules):
        """Remove one unit through one cut, with exact compensation (a rank-one update per deleted row or column, the
        inverse downdated in between); returns the parameters newly covered."""
        cut = structure.cuts[option]
        module = modules[cut.name]
        compensate = self.branch.compensation == "full"
        indices = cut.index[unit].tolist()
        for index in indices:
            if cut.axis == 0:
                row = module.value[index].clone()
                row[cut.fan:] = 0
                unit_vector = torch.zeros_like(module.p[:, index])
                unit_vector[index] = 1
                module.update(-(module.p[:, index] / module.p[index, index] if compensate and module.p[index, index] > 0
                                else unit_vector), row)
                module.deleted[index, :cut.fan] = True
                module.drop_row(index)
            else:
                column = module.value[:, index].clone()
                unit_vector = torch.zeros_like(module.q[index, :])
                unit_vector[index] = 1
                module.update(-column, module.q[index, :] / module.q[index, index] if compensate and module.q[index, index] > 0
                              else unit_vector)
                module.deleted[:, index] = True
                module.drop_col(index)
        covered = 0
        for part in structure.parts:
            # The rest of the unit is dead after the cut: cleanup removes it, so it no longer compensates either.
            target = modules[part.name]
            for index in part.index[unit].tolist():
                (target.drop_row if part.axis == 0 else target.drop_col)(index)
                covered += (target.cover_row if part.axis == 0 else target.cover_col)(index)
        if cut.axis == 0:
            module.free[indices, cut.fan:] = True  # the bias of a row cut becomes the constant that cleanup folds
        return covered

    def select(self, units, modules, quota):
        """Greedy cover of `quota` parameters inside these units; returns the parameters covered."""
        names = [name for names, _ in units for name in names]
        groups = self.structures(units)
        touching = {name: [index for index, group in enumerate(groups) if name in {part.name for part in group.cuts + group.parts}]
                    for name in names}
        best = {index: self.scores(group, modules) for index, group in enumerate(groups)}
        pool = torch.empty(0)
        if self.branch.unit != "neuron":
            scores = {name: modules[name].weight_scores(self.co.candidates(name), self.branch.compensation == "full")
                      for name in names}
            finite = sum(int(score.isfinite().sum()) for score in scores.values())
            threshold = kth(lambda: ((score, None) for score in scores.values()), min(quota, finite)) if finite and quota else -math.inf
            entries = [(index, score.le(threshold).nonzero()) for index, score in enumerate(scores.values())]
            module_ids = torch.cat([torch.full((len(found),), index) for index, found in entries])
            positions = torch.cat([found.cpu() for _, found in entries])
            values = torch.cat([scores[names[index]][found[:, 0], found[:, 1]].cpu() for index, found in entries])
            order = values.argsort()
            pool, module_ids, positions = values[order], module_ids[order], positions[order]
        covered, pointer, cuts = 0, 0, 0
        while covered < quota:
            group_index, neuron, ratio = None, None, math.inf
            if best:
                minima = [scores_.min(0) for scores_, _, _ in best.values()]
                lowest = torch.stack([minimum.values for minimum in minima])
                position = int(lowest.argmin())
                if float(lowest[position]) < math.inf:
                    group_index, neuron, ratio = list(best)[position], int(minima[position].indices), float(lowest[position])
            end = int(torch.searchsorted(pool, torch.tensor(ratio, dtype=pool.dtype), right=True)) if len(pool) else 0
            end = min(end, pointer + quota - covered)
            if end > pointer:
                changed, block = set(), slice(pointer, end)
                for index in module_ids[block].unique().tolist():
                    mask = module_ids[block] == index
                    rows, cols = positions[block][mask].T.to(modules[names[index]].value.device)
                    covered += modules[names[index]].zero(rows, cols)
                    changed.add(names[index])
                    if covered >= quota:
                        break
                pointer = end
            elif group_index is not None:
                _, choice, _ = best[group_index]
                covered += self.cut(groups[group_index], neuron, int(choice[neuron]), modules)
                cuts += 1
                changed = {part.name for part in groups[group_index].cuts + groups[group_index].parts}
            else:
                break
            for index in {index for name in changed for index in touching[name]}:
                best[index] = self.scores(groups[index], modules)
        return covered, cuts

    def prune(self, group, store, quota, history):
        """One pass: a greedy cover of `quota` parameters over the group, then a converged solve per changed module."""
        co = self.co
        names = [name for names, _ in group for name in names]
        factors = {name: store.get(name, co.problem.device) for name in names}
        fans, columns = {}, set()
        for structure in self.structures(group):
            for cut in structure.cuts:
                fans.update({cut.name: cut.fan} if cut.axis == 0 else {})
                columns.update({cut.name} if cut.axis == 1 else set())
        modules = {name: Module(co, name, factors[name], fans.get(name), name in columns) for name in names}
        cuts = self.select(group, modules, quota)[1]
        values = {}
        for name, module in modules.items():
            if not module.deleted.any():
                continue
            # Rank-one trials can revive old scattered zeros; restore every deletion before the refit.
            reference = {name: module.reference}
            start = {name: module.value.masked_fill(module.deleted | module.fixed, 0.)}
            metric = KFAC({name: factors[name]}, inverses=self.branch.compensation == "full", live={name: module.free})
            values.update(start if self.branch.compensation == "none" else
                          masked_cg(metric, reference, start, {name: module.free}, rtol=self.options.cg_rtol,
                                    iterations=self.options.cg_max_iterations, strict=True,
                                        stop=self.options.cg_stop)[0])
            history.append({"module": name, "deleted": int(module.deleted.sum()),
                            "predicted_fisher_damage": damage(metric, reference, {name: values[name]})})
        co.install(values)
        return cuts

    @trusted
    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        return self.co.step(target, self.prune, progress)
