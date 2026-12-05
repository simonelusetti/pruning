from __future__ import annotations

import copy
import torch
import torch.nn as nn
from pruning.nnprune.canonicalize import canonicalize
from pruning.nnprune.network import discover, full


class TorchProblem:
    def __init__(self, model):
        self.model = model
        self.extra = {}

    def snapshot(self):
        return {"parameters": {name: value.detach().clone()
                                if getattr(self, "snapshot_device", None) is None else
                                value.detach().to(self.snapshot_device, copy=True)
                                for name, value in self.model.state_dict().items()},
                "structure": copy.deepcopy(self.extra)}

    def restore(self, snapshot):
        self.model.load_state_dict(snapshot["parameters"])
        self.extra = copy.deepcopy(snapshot["structure"])
        if hasattr(self.model, '_pruning_sharing'):
            self.model._pruning_sharing['edges'] = self.extra.get('sharing', [])

    def model_parameters(self):
        return sum(parameter.numel() for parameter in self.model.parameters())

    def affine_modules(self):
        return {name: module for name, module in self.model.named_modules() if type(module) is nn.Linear}

    def outside_removed(self):
        return 0

    def prepare(self, index):
        return {}

    def masked_remaining(self):
        return self.total - sum(int((~mask).sum()) for mask in self.extra["pruned_coordinates"].values()) - self.extra.get('shared_parameters', 0)

    def canonical_groups(self):
        if not hasattr(self, '_canonical_groups'):
            self._canonical_groups = discover(self.model, self.affine_modules())
        return self._canonical_groups

    def canonicalize(self, values):
        fans = {name: module.in_features for name, module in self.affine_modules().items()}
        return canonicalize(values, fans, self.canonical_groups(), extended=self.extra.get('attention_constraints', False))

    def canonical_removed(self):
        """Extra logical removals from fixed-shape canonicalization, without changing pruning state."""
        modules, (chains, gated, attention), count = self.affine_modules(), self.canonical_groups(), 0
        for names in [names for names, _ in chains] + [group.names for group in gated + attention]:
            values = {name: full(modules[name]).float() for name in names}
            nonzero = {name: value.ne(0) for name, value in values.items()}
            self.canonicalize(values)
            count += sum(int((nonzero[name] & values[name].eq(0)).sum()) for name in names)
        return count
