"""Singular: rank deletions by K-FAC OBS costs, then give every surviving coefficient its full AXB update."""
from __future__ import annotations

import torch
from pruning.methods.kfac import Coefficients, blocks, conditioned, structure_costs, trusted, full, validate
from pruning.nnprune.kronecker import damage, masked_cg
from pruning.nnprune.streaming import kth


class Singular:

    def __init__(self, problem, branch):
        # Without coverage, weights and the structures containing them would be counted twice; unit=both is
        # joint_submodular's job.
        validate(branch, curvatures=("kfac",), units=("weight", "neuron"))
        self.branch, self.options = branch, branch.options
        # A structure move cuts its cheaper side and leaves the rest to cleanup, so structure candidates install cleaned states.
        self.cleanup = branch.unit != "weight"
        self.co = Coefficients(problem, branch, cleanup=self.cleanup)

    def costs(self, unit, metric):
        """Singleton costs per removed coefficient: weights (size 1) and structures (cheapest cut over what it frees)."""
        names, pair = unit
        co, chunks = self.co, []
        # Without compensation a deletion costs its OBD diagonal term, not its compensated OBS cost; with target=labels
        # a weight also costs g'delta, delta being the deletion plus, under compensation, its quadratic response.
        compensate = self.branch.compensation == "full"
        if self.branch.unit != "neuron":
            for name in names:
                value = co.value(name)
                cost = .5 * value.square() * (1 / metric.inverse_diagonal(name) if compensate else metric.diagonal(name))
                if name in co.linear:
                    inverse_a, inverse_b = metric.inverses[name]
                    g = co.linear[name]
                    cost = cost - value * (inverse_b @ g @ inverse_a / metric.inverse_diagonal(name) if compensate else g)
                chunks.append({"name": name, "ratio": cost.masked_fill(~(co.candidates(name) & value.ne(0)), torch.inf),
                               "size": None})
        if self.branch.unit != "weight":
            for position, structure in enumerate(co.structures(pair)):
                costs = []
                for cut in structure.cuts:
                    value, (a, b), (inverse_a, inverse_b) = co.value(cut.name), metric.factors[cut.name], metric.inverses[cut.name]
                    if cut.axis == 0:
                        rows = value[:, :cut.fan]
                        moments = conditioned(a, cut.fan) if compensate else a[:cut.fan, :cut.fan]
                        weights = blocks(inverse_b if compensate else b, cut.index, invert=compensate)
                        costs.append(structure_costs(rows @ moments, rows, weights, cut))
                    else:
                        weights = blocks(inverse_a if compensate else a, cut.index, invert=compensate)
                        costs.append(structure_costs(b @ value, value, weights, cut))
                size = 0
                for part in structure.parts:
                    alive = co.initial[part.name] & full(co.modules[part.name]).ne(0).to(co.device)
                    size = size + alive.sum(1 - part.axis).to(co.problem.device)[part.index.to(co.problem.device)].sum(1)
                cost, choice = torch.stack(costs).nan_to_num(nan=torch.inf).min(0)
                chunks.append({"structure": position, "ratio": torch.where(size > 0, cost / size.clamp_min(1), torch.inf),
                               "size": size.double(), "choice": choice})
        return chunks

    def deletions(self, unit, chunks, threshold):
        """Deleted coordinates, and the frozen rest of every cut structure (cleanup removes it, so it does not
        compensate). Under affine a row cut keeps its bias free: that bias becomes the constant cleanup folds."""
        names, structures = unit[0], self.co.structures(unit[1]) if self.branch.unit != "weight" else []
        deleted = {name: torch.zeros_like(self.co.candidates(name)) for name in names}
        frozen = {name: torch.zeros_like(mask) for name, mask in deleted.items()}
        for chunk in chunks:
            chosen = chunk["ratio"] <= threshold
            if "name" in chunk:
                deleted[chunk["name"]] |= chosen
                continue
            structure = structures[chunk["structure"]]
            for part in structure.parts:
                units = part.index[chosen.cpu()].flatten()
                if part.axis == 0:
                    frozen[part.name][units] = True
                else:
                    frozen[part.name][:, units] = True
            for index, cut in enumerate(structure.cuts):
                units = cut.index[(chosen & chunk["choice"].eq(index)).cpu()].flatten()
                if cut.axis == 0:
                    deleted[cut.name][units, :cut.fan] = True
                    frozen[cut.name][units, cut.fan:] = False
                else:
                    deleted[cut.name][:, units] = True
        return {name: (mask & self.co.candidates(name), frozen[name]) for name, mask in deleted.items()}

    def prune(self, group, store, quota, history):
        """One pass: singleton costs for every unit of the group, one threshold for `quota`, then each unit's deletions
        and its converged compensation."""
        co, device, metrics = self.co, self.co.problem.device, {}
        for unit in group:
            metric = co.metric(store, unit[0], inverses=True)
            store[("cost", unit[0])] = self.costs(unit, metric)
            if len(group) == 1:
                metrics[unit[0]] = metric
        threshold = kth(lambda: ((chunk["ratio"], chunk["size"]) for unit in group
                                 for chunk in store.get(("cost", unit[0]), device)), quota) if quota else -torch.inf
        cuts = 0
        for unit in group:
            names = unit[0]
            metric = metrics[names] if names in metrics else co.metric(store, names, inverses=True)
            chunks = store.get(("cost", names), device)
            cuts += sum(int((chunk["ratio"] <= threshold).sum()) for chunk in chunks if "structure" in chunk)
            values = {}
            for name, (mask, frozen) in self.deletions(unit, chunks, threshold).items():
                if not mask.any():
                    continue
                reference = {name: co.value(name)}
                values.update({name: reference[name].masked_fill(mask, 0.)} if self.branch.compensation == "none" else
                              masked_cg(metric, reference, {name: reference[name].masked_fill(mask, 0.)},
                                        {name: co.live(name) & ~mask & ~frozen}, rtol=self.options.cg_rtol,
                                        iterations=self.options.cg_max_iterations, strict=True,
                                        stop=self.options.cg_stop)[0])
                history.append({"module": name, "deleted": int(mask.sum()),
                                "predicted_fisher_damage": damage(metric, reference, {name: values[name]})})
            co.install(values)
        return cuts

    @trusted
    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        return self.co.step(target, self.prune, progress)
