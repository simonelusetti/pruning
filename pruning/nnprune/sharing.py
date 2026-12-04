"""Linear equality constraints over matching parameter views, at any supported granularity."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import itertools
import math
import torch

from pruning.nnprune.kronecker import conjugate_gradient, dot
from pruning.nnprune.structures import Assignment, CanonicalRewrite, FixedCondition


class InfeasibleEquality(ValueError):
    pass


@dataclass(frozen=True)
class Part:
    name: str
    index: torch.Tensor | slice

    @property
    def size(self):
        return (len(range(self.index.start, self.index.stop, self.index.step or 1))
                if isinstance(self.index, slice) else self.index.numel())

    def indices(self, device):
        return (torch.arange(self.index.start, self.index.stop, self.index.step or 1, device=device)
                if isinstance(self.index, slice) else self.index.to(device))

    def get(self, values):
        value = values[self.name]
        return value.reshape(-1)[self.index if isinstance(self.index, slice) else self.index.to(value.device)]


class Equalities:
    """Connected coordinate classes; projection uses scatter reductions, never a dense constraint matrix."""
    def __init__(self, edges, shapes, device):
        self.shapes, self.parts = shapes, []
        offsets, size = {}, 0
        for name, shape in shapes.items():
            offsets[name] = size
            size += math.prod(shape)
        left, right = [], []
        for a, b in edges:
            left.append(a.indices(device) + offsets[a.name])
            right.append(b.indices(device) + offsets[b.name])
        if not left:
            self.groups = torch.empty(0, dtype=torch.long, device=device)
            return
        nodes, inverse = torch.cat((*left, *right)).unique(sorted=True, return_inverse=True)
        left, right = inverse.chunk(2)
        labels = torch.arange(len(nodes), device=device)
        while True:
            previous = labels.clone()
            low = torch.minimum(labels[left], labels[right])
            labels.scatter_reduce_(0, left, low, reduce='amin', include_self=True)
            labels.scatter_reduce_(0, right, low, reduce='amin', include_self=True)
            labels = labels[labels]
            if torch.equal(labels, previous):
                break
        self.groups = labels.unique(sorted=True, return_inverse=True)[1]
        for name, shape in shapes.items():
            selected = (nodes >= offsets[name]) & (nodes < offsets[name] + math.prod(shape))
            if selected.any():
                self.parts.append((name, nodes[selected] - offsets[name], selected.nonzero().flatten()))

    def gather(self, values):
        first = next(iter(values.values()))
        result = first.new_empty(len(self.groups))
        for name, index, positions in self.parts:
            result[positions] = values[name].reshape(-1)[index]
        return result

    def install(self, values, nodes):
        for name, index, positions in self.parts:
            values[name].reshape(-1)[index] = nodes[positions]
        return values

    def totals(self, nodes):
        result = nodes.new_zeros(len(self.groups))
        return result.scatter_add_(0, self.groups, nodes)

    def means(self, nodes):
        order = torch.arange(len(nodes), device=nodes.device)
        roots = torch.full_like(order, len(order)).scatter_reduce_(0, self.groups, order, reduce='amin', include_self=True)
        base = nodes[roots.clamp_max(len(nodes) - 1)]
        return base + self.totals(nodes - base[self.groups]) / self.totals(torch.ones_like(nodes)).clamp_min(1)

    def project(self, values, free):
        values = {name: value.masked_fill(~free[name], 0.) for name, value in values.items()}
        if not len(self.groups):
            return values
        nodes, allowed = self.gather(values), self.gather(free)
        blocked = self.totals((~allowed).to(nodes)).gt(0)
        means = self.means(nodes).masked_fill(blocked, 0.)
        return self.install(values, means[self.groups])

    def feasible(self, values, free):
        if not len(self.groups):
            return values
        nodes, fixed = self.gather(values), ~self.gather(free)
        order = torch.arange(len(nodes), device=nodes.device)
        first = torch.full_like(order, len(order)).scatter_reduce_(
            0, self.groups, order.masked_fill(~fixed, len(order)), reduce='amin', include_self=True)
        means = torch.where(first < len(order), nodes[first.clamp_max(len(order) - 1)], self.means(nodes))
        if not torch.equal(nodes[fixed], means[self.groups][fixed]):
            raise InfeasibleEquality('Equality conflicts with fixed parameter values')
        return self.install(values, means[self.groups])

    def discount(self, active):
        return int((self.totals(self.gather(active).long()) - 1).clamp_min(0).sum())

    def edges_for(self, labels, keep):
        order = torch.arange(len(labels), device=labels.device)
        roots = torch.full_like(order, len(order)).scatter_reduce_(
            0, labels, order.masked_fill(~keep, len(order)), reduce='amin', include_self=True)
        selected = keep & roots[labels].ne(order)
        source, target = order[selected], roots[labels][selected]
        names = [name for name, _, _ in self.parts]
        module = torch.empty_like(order)
        coordinate = torch.empty_like(order)
        for number, (_, index, positions) in enumerate(self.parts):
            module[positions], coordinate[positions] = number, index
        result = []
        pairs = torch.stack((module[source], module[target]), 1)
        for a, b in pairs.unique(dim=0).tolist():
            chosen = (pairs[:, 0] == a) & (pairs[:, 1] == b)
            result.append((Part(names[a], coordinate[source[chosen]].cpu()),
                           Part(names[b], coordinate[target[chosen]].cpu())))
        return result

    def without(self, masks):
        return self.edges_for(self.groups, ~self.gather(masks))

    def release(self, name, rows):
        released = torch.zeros(len(self.groups), dtype=torch.bool, device=self.groups.device)
        for key, index, positions in self.parts:
            if key == name:
                width = self.shapes[name][1]
                released[positions] = (index % width == width - 1) & torch.isin(index // width, rows)
        order = torch.arange(len(self.groups), device=self.groups.device)
        roots = torch.full_like(order, len(order)).scatter_reduce_(
            0, self.groups, order.masked_fill(released, len(order)), reduce='amin', include_self=True)
        self.groups = torch.where(released, order, roots[self.groups])

    def zero_closure(self, changes):
        selected = torch.zeros(len(self.groups), dtype=torch.bool, device=self.groups.device)
        for name, rows, cols in changes:
            width = self.shapes[name][1]
            for key, index, positions in self.parts:
                if key != name:
                    continue
                if rows is not None and cols is not None:
                    selected[positions] |= torch.isin(index, rows * width + cols)
                else:
                    selected[positions] |= torch.isin(index // width if rows is not None else index % width,
                                                      rows if rows is not None else cols)
        touched = self.totals(selected.long()).gt(0)[self.groups]
        return [(name, index[touched[positions]] // self.shapes[name][1],
                 index[touched[positions]] % self.shapes[name][1]) for name, index, positions in self.parts]

    def gain_adjustment(self, effect, condition, members, active):
        """Replace raw duplicate-coordinate rewards with the actual loss of independent values."""
        if not len(self.groups) or not any(name == part.name for name, _, _ in self.parts
                                          for part in (*effect.parts, condition)):
            return torch.zeros(len(members), device=members.device)
        alive = self.gather(active)
        size = len(self.groups)
        def affected(part, fan=None):
            for name, index, positions in self.parts:
                if name != part.name:
                    continue
                # Structure factories partition each axis into disjoint candidate members.
                selected = part.index[members.cpu()].to(index.device)
                owner = torch.full((self.shapes[name][part.axis],), -1, device=index.device, dtype=torch.long)
                owner[selected.flatten()] = torch.arange(len(members), device=index.device)[:, None].expand_as(selected).flatten()
                width = self.shapes[name][1]
                candidate = owner[index // width if part.axis == 0 else index % width]
                keep = candidate.ge(0)
                if part.axis == 0 and fan is not None:
                    keep &= index % width < fan
                return candidate[keep] * size + positions[keep]
            return self.groups.new_empty(0)
        covered = torch.cat([affected(part) for part in effect.parts]).unique()
        covered = covered[alive[covered % size]]
        constrained = affected(condition, condition.fan)
        covered_classes = covered // size * size + self.groups[covered % size]
        constrained_classes = constrained // size * size + self.groups[constrained % size]
        keys, inverse = torch.cat((covered_classes, constrained_classes)).unique(return_inverse=True)
        counts = torch.bincount(inverse[:len(covered)], minlength=len(keys))
        forced = torch.bincount(inverse[len(covered):], minlength=len(keys)).gt(0)
        total = self.totals(alive.long())[keys % size]
        dead = total.gt(0) & (forced | counts.eq(total))
        freed = torch.bincount(keys[dead] // size, minlength=len(members))
        return freed - torch.bincount(covered // size, minlength=len(members))

    def detachment_cost(self, name, support, active):
        if not any(key == name for key, _, _ in self.parts):
            return torch.zeros(len(support), device=support.device, dtype=torch.long)
        alive = self.gather(active)
        size = len(self.groups)
        for key, index, positions in self.parts:
            if key != name:
                continue
            width = self.shapes[name][1]
            selected = (index % width == width - 1) & alive[positions]
            positions, rows = positions[selected], index[selected] // width
            candidate, node = support[:, rows].nonzero(as_tuple=True)
            keys, counts = (candidate * size + self.groups[positions[node]]).unique(return_counts=True)
            total = self.totals(alive.long())[keys % size]
            losses = counts - counts.eq(total).long()
            result = torch.zeros(len(support), device=support.device, dtype=torch.long)
            return result.scatter_add_(0, keys // size, losses)
        return torch.zeros(len(support), device=support.device, dtype=torch.long)


@dataclass(frozen=True)
class EqualityCondition:
    left: tuple[Part, ...]
    right: tuple[Part, ...]
    assignments: tuple[Assignment, ...] = ()

    @property
    def edges(self):
        return tuple(zip(self.left, self.right))

    def difference(self, values):
        return torch.cat([left.get(values) - right.get(values) for left, right in self.edges])

    def adjoint(self, vector, parameters):
        values = {name: torch.zeros_like(value) for name, value in parameters.items()}
        offset = 0
        for left, right in self.edges:
            count = left.size
            for part, sign in ((left, 1), (right, -1)):
                value = values[part.name]
                value.reshape(-1).index_add_(0, part.indices(value.device), vector[offset:offset + count] * sign)
            offset += count
        return values

    def damage(self, parameters, metric):
        source = parameters
        names = {part.name for edge in self.edges for part in edge}
        parameters = {name: value for name, value in parameters.items() if name in names}
        residual = self.difference(parameters)
        if not residual.ne(0).any():
            return FixedCondition(self.assignments).damage(source, metric)
        condition = self.to(residual.device, materialize=True)
        diagonals = {name: metric.inverse_diagonal(name) for name in parameters}
        diagonal = torch.cat([a.get(diagonals) + b.get(diagonals) for a, b in condition.edges])
        class ConstraintMetric:
            def product(self, values):
                response = metric.precondition(condition.adjoint(values['equality'], parameters))
                return {'equality': condition.difference(response)}

            def precondition(self, values):
                return {'equality': values['equality'] / diagonal.clamp_min(torch.finfo(diagonal.dtype).tiny)}
        rhs = {'equality': residual}
        solved, _, positive, _ = conjugate_gradient(
            ConstraintMetric(), rhs, {'equality': torch.ones_like(residual, dtype=torch.bool)},
            tolerance=1e-6 * math.sqrt(dot(rhs, rhs)), iterations=max(100, 2 * len(residual)))
        error = ConstraintMetric().product(solved)['equality'] - residual
        if not positive or error.norm() > 1e-4 * residual.norm():
            raise RuntimeError('Equality constraint damage solve did not converge')
        return (.5 * (residual.double() @ solved['equality'].double())).clamp_min(0) + FixedCondition(
            condition.assignments).damage(source, metric)

    def impose(self, parameters, live):
        return FixedCondition(self.assignments).impose(parameters, live)

    def to(self, device, *, materialize=False):
        def move(part):
            index = part.indices(device) if materialize else part.index if isinstance(part.index, slice) else part.index.to(device)
            return Part(part.name, index)
        return EqualityCondition(tuple(move(p) for p in self.left), tuple(move(p) for p in self.right),
                                 tuple(Assignment(p.name, p.axis, p.index.to(device), p.value.to(device)) for p in self.assignments))

    def cpu(self):
        return self.to('cpu')

def retained(edges, parameters):
    if not edges:
        return []
    graph = Equalities(edges, {name: value.shape for name, value in parameters.items()},
                       next(iter(parameters.values())).device)
    values = graph.gather(parameters)
    _, identities = values.unique(return_inverse=True)
    labels = torch.stack((graph.groups, identities), 1).unique(dim=0, return_inverse=True)[1]
    return graph.edges_for(labels, torch.ones_like(values, dtype=torch.bool))


def removed(parameters, initial, edges=()):
    zeros = sum(int((initial[name].to(value.device) & value.eq(0)).sum()) for name, value in parameters.items())
    edges = retained(edges, parameters)
    if not edges:
        return zeros
    graph = Equalities(edges, {name: value.shape for name, value in parameters.items()},
                       next(iter(parameters.values())).device)
    return zeros + graph.discount({name: initial[name].to(value.device) & value.ne(0)
                                   for name, value in parameters.items()})


def closure(names, edges):
    names = set(names)
    while True:
        previous = len(names)
        for left, right in edges:
            if left.name in names or right.name in names:
                names.update((left.name, right.name))
        if len(names) == previous:
            return names


@dataclass(frozen=True)
class Object:
    parts: tuple[Part, ...]
    shape: tuple
    module: str
    context: tuple = ()


def objects(co, granularity):
    if granularity == 'head':
        for group in co.attention:
            width = co.modules[group.q].out_features // group.heads
            for head in range(group.heads):
                parts = tuple(Part(name, slice(head * width * co.initial[name].shape[1],
                                              (head + 1) * width * co.initial[name].shape[1])) for name in group.names[:3])
                yield Object(parts, tuple((width, co.initial[p.name].shape[1]) for p in parts),
                             group.q.rpartition('.')[0], (group, head, width))
        return
    neurons = {name: right for names, _ in co.chains for name, right in zip(names, names[1:])}
    for name, module in co.modules.items():
        rows, columns = co.initial[name].shape
        size = rows * columns
        if granularity == 'matrix':
            yield Object((Part(name, slice(0, size)),), (rows, columns), name.rpartition('.')[0])
        elif granularity == 'parameter':
            for position in range(size):
                yield Object((Part(name, slice(position, position + 1)),), (), name)
        elif granularity in {'row', 'column', 'neuron'}:
            if granularity == 'neuron' and name not in neurons:
                continue
            for position in range(columns if granularity == 'column' else rows):
                index = slice(position, size, columns) if granularity == 'column' else slice(position * columns, (position + 1) * columns)
                context = (name, position, neurons[name]) if granularity == 'neuron' else ()
                yield Object((Part(name, index),), (rows if granularity == 'column' else columns,), name, context)


def merge_neuron(left, right, parameters):
    name, a, output = left.context
    b = right.context[1]
    parameters[output][:, a] += parameters[output][:, b]
    parameters[output][:, b] = 0
    parameters[name][b] = 0


def merge_head(left, right, parameters, cancel=False):
    group, a, width = left.context
    b = right.context[1]
    first, second = slice(a * width, (a + 1) * width), slice(b * width, (b + 1) * width)
    if not cancel:
        parameters[group.o][:, first] += parameters[group.o][:, second]
    parameters[group.o][:, second] = 0
    for name in group.names[:3]:
        parameters[name][second] = 0
    if cancel:
        parameters[group.o][:, first] = 0
        for name in group.names[:3]:
            parameters[name][first] = 0


def unchanged(parameters):
    pass


def plain(rewrite):
    return isinstance(rewrite.condition, EqualityCondition) and not rewrite.condition.assignments and rewrite.structure.apply is unchanged


def connected_units(units, edges):
    pending = list(units)
    while pending:
        selected = [pending.pop(0)]
        while True:
            names = closure((name for unit in selected for name in unit[0]), edges)
            added = [unit for unit in pending if names.intersection(unit[0])]
            if not added:
                break
            selected.extend(added)
            pending = [unit for unit in pending if not names.intersection(unit[0])]
        yield selected


def rewrites(co, names, configuration):
    names = set(names)
    for granularity, scope in sorted(configuration.items()):
        pools = {}
        for item in objects(co, granularity):
            if {part.name for part in item.parts} <= names:
                pools.setdefault((item.shape, item.module if scope == 'local' else None), []).append(item)
        for pool in pools.values():
            for left, right in itertools.combinations(pool, 2):
                application = unchanged
                if granularity == 'neuron' and left.module == right.module:
                    application = partial(merge_neuron, left, right)
                if granularity == 'head' and left.module == right.module:
                    application = partial(merge_head, left, right)
                condition = EqualityCondition(left.parts, right.parts)
                yield CanonicalRewrite('share_' + granularity, (condition,), application)
                if granularity == 'head' and left.module == right.module:
                    group, a, width = left.context
                    b = right.context[1]
                    first = torch.arange(a * width, (a + 1) * width)
                    second = torch.arange(b * width, (b + 1) * width)
                    output = co.value(group.o)
                    target = (output[:, first] - output[:, second]) / 2
                    assignment = Assignment(group.o, 1, torch.cat((first, second)), torch.cat((target, -target), 1))
                    yield CanonicalRewrite('head_cancel', (EqualityCondition(left.parts, right.parts, (assignment,)),),
                                           partial(merge_head, left, right, cancel=True))
