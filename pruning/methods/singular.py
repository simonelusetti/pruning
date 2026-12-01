"""Singular: rank deletions by K-FAC OBS costs, then give every surviving coefficient its full AXB update."""
from __future__ import annotations

import torch
from pruning.methods.kfac import Coefficients, trusted, validate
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

    def structures(self, unit):
        """Disjoint structures only: whole heads overlap their dimensions."""
        return self.co.structures(unit[1]) if self.branch.unit != "weight" else []

    def prune(self, group, store, quota, history):
        """One pass: singleton costs for every unit of the group, one threshold for `quota`, then each unit's deletions
        and its converged compensation."""
        co, device, metrics = self.co, self.co.problem.device, {}
        for unit in group:
            metric = co.metric(store, unit[0], inverses=True)
            store[("cost", unit[0])] = co.costs(unit, metric, self.structures(unit))
            if len(group) == 1:
                metrics[unit[0]] = metric
        threshold = kth(lambda: ((chunk["ratio"], chunk["size"]) for unit in group
                                 for chunk in store.get(("cost", unit[0]), device)), quota) if quota else -torch.inf
        cuts = 0
        for unit in group:
            metric = metrics[unit[0]] if unit[0] in metrics else co.metric(store, unit[0], inverses=True)
            chunks = store.get(("cost", unit[0]), device)
            cuts += co.apply(unit, chunks, [chunk["ratio"] <= threshold for chunk in chunks], self.structures(unit), metric, history)
        return cuts

    @trusted
    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        return self.co.step(target, self.prune, progress)
