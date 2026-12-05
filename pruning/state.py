"""Tensor snapshots, fixed-shape installation and logical removal accounting."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from pruning.models.structure import full, write
from pruning import constraints


@dataclass(frozen=True)
class ParameterSnapshot:
    values: dict
    live: dict
    initial: dict
    active: dict
    fans: dict
    groups: tuple
    edges: tuple


class PruningState:
    """Fixed-shape tensor access and installation; no scoring, scheduling or curvature policy."""
    def __init__(self, model, modules, groups, extra, *, device, sharing=False):
        self.model, self.modules, self.groups, self.extra = model, modules, groups, extra
        self.device, self.sharing = torch.device(device), sharing
        model.eval()
        self.initial = {name: full(module).ne(0).to(self.device) for name, module in modules.items()}
        extra['live'] = {name: torch.ones_like(mask) for name, mask in self.initial.items()}
        self.account()

    def capture(self, names, *, dtype):
        names = set(names)
        values, active = {}, {}
        for name, module in self.modules.items():
            if name in names:
                value = full(module)
                # Activity is measured before a scoring-precision cast can underflow.
                active[name] = value.ne(0).to(self.device) & self.extra['live'][name]
                values[name] = value.to(device=self.device, dtype=dtype)
        return ParameterSnapshot(values, {name: self.extra['live'][name] for name in values},
                          {name: self.initial[name] for name in values}, active,
                          {name: self.modules[name].in_features for name in values}, self.groups,
                          tuple((a, b) for a, b in self.extra.get('sharing', ()) if a.name in values and b.name in values))

    def removed(self, names):
        current = {name: full(self.modules[name]) for name in names}
        edges = [(a, b) for a, b in self.extra.get('sharing', ()) if a.name in current and b.name in current]
        return constraints.removed(current, self.initial, edges)

    @torch.no_grad()
    def install(self, report, *, edges=None, fixed=None):
        """Install an explicit cleanup result and update ties and logical deletion masks."""
        full_values = {name: value.double().to(self.device) for name, value in report.values.items()}
        if edges is not None:
            untouched = [(a, b) for a, b in self.extra.get('sharing', ())
                         if a.name not in full_values and b.name not in full_values]
            self.extra['sharing'] = [*untouched, *edges]
        edges = self.extra.get('sharing', ())
        if edges:
            graph = constraints.Equalities(edges, {name: mask.shape for name, mask in self.initial.items()}, self.device)
            self.extra['sharing'] = graph.without(report.changed)
        for name, value in full_values.items():
            write(self.modules[name], value)
            live = self.extra['live'][name]
            live &= ~(value.eq(0).to(self.device) & self.initial[name])
            live &= ~report.retired[name]
            live |= report.changed[name] & value.ne(0)
        self.account(full_values)
        if fixed is not None:
            for name in full_values:
                value = full(self.modules[name]).to(self.device)
                self.extra['live'][name] &= ~(fixed[name].to(self.device) & value.eq(0))

    def account(self, names=None):
        masks = self.extra.setdefault("pruned_coordinates", {})
        for name in self.modules if names is None else names:
            module = self.modules[name]
            retained = full(module).ne(0).to(self.device) | ~self.initial[name]
            prefix = name + '.' if name else ''
            masks[prefix + 'weight'] = retained[:, :module.in_features]
            if module.bias is not None:
                masks[prefix + 'bias'] = retained[:, -1]
        edges = self.extra.get('sharing', ())
        if edges:
            shared_names = {part.name for edge in edges for part in edge}
            parameters = {name: full(self.modules[name]).to(self.device) for name in shared_names}
            edges = self.extra['sharing'] = constraints.retained(edges, parameters)
            graph = constraints.Equalities(edges, {name: value.shape for name, value in parameters.items()}, self.device)
            self.extra['shared_parameters'] = graph.discount({name: self.initial[name] & value.ne(0)
                                                               for name, value in parameters.items()})
        else:
            self.extra['shared_parameters'] = 0
        if self.sharing:
            self.model._pruning_sharing = {'edges': list(edges)}
