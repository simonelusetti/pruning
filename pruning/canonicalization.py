"""Fixed-shape canonicalization: shared effects, conservative planning and model installation."""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch
from pruning.models import structure as model_structure
from pruning.candidates import structures
from pruning.models.structure import discover, full, write
from pruning.candidates.structures import Merge, Bilinear, QueryBias, structure_pool

IMPLEMENTATION = hashlib.sha256(Path(__file__).read_bytes() + b"".join(
    Path(module.__file__).read_bytes() for module in (model_structure, structures))).hexdigest()[:16]


class CanonicalState:
    """Unknown values support arithmetic but cannot certify a cleanup reward."""
    def __init__(self, values, known, active, *, concrete=False):
        self.values, self.known, self.active = values, known, active
        self.concrete = concrete
        self.changed = {name: torch.zeros_like(mask) for name, mask in active.items()}
        self.retired = {name: torch.zeros_like(mask) for name, mask in active.items()}

    def zero(self, name, index):
        self.changed[name][index] |= self.active[name][index] | ~self.known[name][index]
        self.values[name][index] = 0
        self.active[name][index] = False
        self.known[name][index] = True
        self.retired[name][index] = True

    def add(self, name, index, value, active, known):
        self.values[name][index] += value
        self.known[name][index] &= known
        support = self.active[name][index] | active
        self.active[name][index] = torch.where(self.known[name][index], self.values[name][index].ne(0), support)
        self.changed[name][index] |= active

    def rotate(self, name, rows, axis, rotation):
        index = (rows, slice(None)) if axis == 0 else (slice(None), rows)
        value, active, known = (mapping[name][index] for mapping in (self.values, self.active, self.known))
        rotation = rotation.to(value)
        support = rotation.ne(0).to(value)
        if axis == 0:
            value = rotation.T @ value
            active = support.T @ active.to(value) > 0
            known = support.T @ (~known).to(value) == 0
        else:
            value = value @ rotation
            active = active.to(value) @ support > 0
            known = (~known).to(value) @ support == 0
        self.values[name][index], self.known[name][index] = value, known
        self.active[name][index] = torch.where(known, value.ne(0), active)
        modified = rows[rotation.ne(torch.eye(len(rows), device=value.device, dtype=value.dtype)).any(0)]
        self.changed[name][(modified, slice(None)) if axis == 0 else (slice(None), modified)] = True

    def fold(self, source, rows, destination, columns, activation, fans):
        incoming, outgoing = self.values[source], self.values[destination]
        if outgoing.shape[1] == fans[destination]:
            return
        if incoming.shape[1] > fans[source]:
            bias = incoming[rows, -1]
            known = self.known[source][rows, -1]
        else:
            bias = incoming.new_zeros(len(rows))
            known = torch.ones_like(bias, dtype=torch.bool)
        self.fold_values(destination, columns, activation(bias), known)

    def fold_values(self, destination, columns, constant, known):
        support = ~known | constant.ne(0)
        active = (self.active[destination][:, columns] & support[None]).any(1)
        exact = ((self.known[destination][:, columns] & known[None]) |
                 ~self.active[destination][:, columns] | ~support[None]).all(1)
        self.add(destination, (slice(None), -1), self.values[destination][:, columns] @ constant, active, exact)

    def fold_inputs(self, name, columns, constants, fan):
        value = self.values[name]
        columns, constants = columns.to(value.device), constants.to(value)
        if value.shape[1] > fan:
            self.fold_values(name, columns, constants, torch.ones_like(constants, dtype=torch.bool))
            self.zero(name, (slice(None), columns))
        elif not constants.ne(0).any():
            self.zero(name, (slice(None), columns))

    def cleanup(self, structures, fans):
        def parameters():
            tensors = self.values if self.concrete else {
                name: torch.where(self.known[name], value, torch.ones_like(value)) for name, value in self.values.items()}
            return {name: (value[:, :fans[name]], value[:, -1] if value.shape[1] > fans[name] else None)
                    for name, value in tensors.items()}
        done = [torch.zeros(len(item.parts[0].index), dtype=torch.bool, device=next(iter(self.values.values())).device)
                for item in structures]
        while True:
            progress, symbolic = False, parameters()
            for position, structure in enumerate(structures):
                members = (structure.satisfied(symbolic) & ~done[position]).nonzero().flatten()
                if not len(members):
                    continue
                done[position][members] = True
                structure.apply(self, members, fans)
                # Later effects must observe earlier cleanup in the same pass.
                symbolic = parameters()
                progress = True
            if not progress:
                return


def basis(vectors):
    if not vectors.shape[1]:
        return vectors.double()
    u, values, _ = torch.linalg.svd(vectors.double(), full_matrices=False)
    tolerance = 8 * torch.finfo(u.dtype).eps * max(vectors.shape) * values.max()
    return u[:, values > tolerance]


def intersection(first, second):
    if not first.shape[1] or not second.shape[1]:
        return first[:, :0]
    u, values, _ = torch.linalg.svd(first.T @ second, full_matrices=False)
    # These are constructed identity subspaces, not a numerical rank test on model weights.
    tolerance = 8 * torch.finfo(values.dtype).eps * first.shape[0]
    return first @ u[:, values >= 1 - tolerance]


def reduce_pair(state, left, right, index, left_axis, left_null, right_null):
    left_null, right_null = basis(left_null), basis(right_null)
    width = len(index)
    if left_null.shape[1]:
        count = left_null.shape[1]
        rotation = torch.linalg.qr(left_null, mode='complete').Q
        rotation = torch.cat((rotation[:, count:], rotation[:, :count]), 1)
        state.rotate(left, index, left_axis, rotation)
        state.rotate(right, index, 0, rotation)
        dead = index[width - count:]
        state.zero(left, (dead, slice(None)) if left_axis == 0 else (slice(None), dead))
        state.zero(right, (dead, slice(None)))
        complement = rotation[:, :width - count]
        right_null = complement.T @ intersection(right_null, complement)
        index = index[:width - count]
    if right_null.shape[1]:
        count = right_null.shape[1]
        rotation = torch.linalg.qr(right_null, mode='complete').Q
        rotation = torch.cat((rotation[:, count:], rotation[:, :count]), 1)
        state.rotate(left, index, left_axis, rotation)
        state.rotate(right, index, 0, rotation)
        dead = index[len(index) - count:]
        state.zero(left, (dead, slice(None)) if left_axis == 0 else (slice(None), dead))
        state.zero(right, (dead, slice(None)))


def compose(effects, state, fans, attention=()):
    merges, parent = {}, {}
    for effect in effects:
        if isinstance(effect, Merge):
            key = effect.incoming, effect.output, effect.width
            groups = parent.setdefault(key, {})
            def root(value):
                while groups.get(value, value) != value:
                    value = groups[value]
                return value
            a, b = root(effect.first), root(effect.second)
            groups[max(a, b)] = min(a, b)
            groups.setdefault(min(a, b), min(a, b))
    for key, groups in parent.items():
        for member in groups:
            survivor = member
            while groups[survivor] != survivor:
                survivor = groups[survivor]
            merges.setdefault((key, survivor), []).append(member)
    lookup = {}
    for ((incoming, output, width), survivor), members in merges.items():
        device = state.values[output].device
        offsets = torch.arange(width, device=device)
        rows = torch.tensor(sorted(members), device=device)[:, None] + offsets
        target = survivor + offsets
        values = state.values[output][:, rows]
        known = state.known[output][:, rows].all(1)
        supports = state.active[output][:, rows]
        active = supports.any(1)
        value = values.sum(1)
        state.values[output][:, target] = value
        state.known[output][:, target] = known
        state.active[output][:, target] = torch.where(known, value.ne(0), active)
        others = torch.tensor(sorted(members), device=device) != survivor
        state.changed[output][:, target] |= supports[:, others].any(1)
        retired = rows[others].flatten()
        for name in incoming:
            state.zero(name, (retired, slice(None)))
        state.zero(output, (slice(None), retired))
        for member in members:
            lookup[incoming[0], member] = survivor, sorted(members)
    for effect in effects:
        if isinstance(effect, QueryBias):
            q = effect.names[0]
            start = int(effect.index[0])
            survivor, _ = lookup.get((q, start), (start, [start]))
            rows = effect.index.to(state.values[q].device) - start + survivor
            state.zero(q, (rows, -1))
    for group in attention:
        q, k, v, o = group.names
        if not set(group.names) <= state.values.keys():
            continue
        if group.constant_inputs is not None:
            columns, constants = group.constant_inputs
            for name in (q, k, v):
                state.fold_inputs(name, columns, constants, fans[name])
        if state.values[v].shape[1] > fans[v] and state.values[o].shape[1] > fans[o]:
            rows = torch.arange(state.values[v].shape[0], device=state.values[v].device)
            state.fold(v, rows, o, rows, lambda value: value, fans)
            state.zero(v, (rows, -1))
    reductions = {}
    for effect in effects:
        if isinstance(effect, Bilinear):
            start = int(effect.index[0])
            q = effect.names[0]
            survivor, members = lookup.get((q, start), (start, [start]))
            reductions.setdefault((effect.names, survivor, effect.kind), (members, []))[1].append(effect)
    for (names, survivor, kind), (members, proposals) in reductions.items():
        q, k, v, o = names
        first = proposals[0]
        device = state.values[q].device
        index = first.index.to(device) - first.index[0].to(device) + survivor
        empty = torch.empty((len(index), 0), dtype=torch.float64, device=device)
        left = basis(torch.cat([item.left.to(device) for item in proposals], 1))
        right = basis(torch.cat([item.right.to(device) for item in proposals], 1))
        if kind == 'value':
            # Output contributions add on a merge; only a null direction shared by every member survives.
            left = None
            for member in members:
                vectors = [item.left.to(device) for item in proposals if int(item.index[0]) == member]
                current = basis(torch.cat(vectors, 1)) if vectors else empty
                left = current if left is None else intersection(left, current)
            if state.values[v].shape[1] > fans[v]:
                if state.values[o].shape[1] > fans[o]:
                    state.fold(v, index, o, index, lambda value: value, fans)
                    state.zero(v, (index, -1))
                elif state.active[v][index, -1].any():
                    raise ValueError('Value-bias reduction needs an output bias slot')
            reduce_pair(state, o, v, index, 1, left, right)
        else:
            reduce_pair(state, q, k, index, 0, left, right)


@torch.no_grad()
def canonicalize(values, fans, groups, *, effects=(), known=None, active=None, extended=False):
    concrete = known is None
    known = known if known is not None else {name: torch.ones_like(value, dtype=torch.bool) for name, value in values.items()}
    active = active if active is not None else {name: value.ne(0) for name, value in values.items()}
    state = CanonicalState(values, known, active, concrete=concrete)
    compose(effects, state, fans, groups[2] if extended else ())
    state.cleanup(structure_pool(values, fans, groups), fans)
    return state


@torch.no_grad()
def canonicalize_model(model):
    groups = discover(model)
    # Bound temporary storage to a group: the original model and its inference copy already coexist.
    components = [names for names, _ in groups[0]] + [group.names for group in (*groups[1], *groups[2])]
    for names in components:
        modules = {name: model.get_submodule(name) for name in names}
        values = {name: full(module) for name, module in modules.items()}
        state = canonicalize(values, {name: module.in_features for name, module in modules.items()}, groups, extended=True)
        for name, module in modules.items():
            write(module, state.values[name])
        del state, values
    return model


def count_removed(modules, groups):
    """Extra logical removals from fixed-shape canonicalization, without changing pruning state."""
    (chains, gated, attention), count = groups, 0
    for names in [names for names, _ in chains] + [group.names for group in gated + attention]:
        values = {name: full(modules[name]).float() for name in names}
        nonzero = {name: value.ne(0) for name, value in values.items()}
        canonicalize(values, {name: modules[name].in_features for name in values}, groups)
        count += sum(int((nonzero[name] & values[name].eq(0)).sum()) for name in names)
    return count
