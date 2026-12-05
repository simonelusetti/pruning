"""Equality geometry and enabled sharing candidate enumeration."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import torch
from pruning.constraints import Part
from pruning.candidates.structures import Assignment, Rewrite, Merge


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


    def to(self, device, *, materialize=False):
        def move(part):
            index = part.indices(device) if materialize else part.index if isinstance(part.index, slice) else part.index.to(device)
            return Part(part.name, index)
        return EqualityCondition(tuple(move(p) for p in self.left), tuple(move(p) for p in self.right),
                                 tuple(Assignment(p.name, p.axis, p.index.to(device), p.value.to(device)) for p in self.assignments))

    def cpu(self):
        return self.to('cpu')


@dataclass(frozen=True)
class Object:
    parts: tuple[Part, ...]
    shape: tuple
    module: str
    context: tuple = ()


def objects(parameters, granularity):
    chains, _, attention = parameters.groups
    if granularity == 'head':
        for group in attention:
            if not set(group.names) <= parameters.values.keys():
                continue
            width = parameters.values[group.q].shape[0] // group.heads
            for head in range(group.heads):
                parts = tuple(Part(name, slice(head * width * parameters.initial[name].shape[1],
                                              (head + 1) * width * parameters.initial[name].shape[1])) for name in group.names[:3])
                yield Object(parts, tuple((width, parameters.initial[p.name].shape[1]) for p in parts),
                             group.q.rpartition('.')[0], (group, head, width))
        return
    neurons = {name: right for names, _ in chains for name, right in zip(names, names[1:])}
    for name in parameters.values:
        rows, columns = parameters.initial[name].shape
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


def rewrites(parameters, configuration):
    names = set(parameters.values)
    for granularity, scope in sorted(configuration.items()):
        pools = {}
        for item in objects(parameters, granularity):
            if {part.name for part in item.parts} <= names:
                pools.setdefault((item.shape, item.module if scope == 'local' else None), []).append(item)
        for pool in pools.values():
            for left, right in itertools.combinations(pool, 2):
                effect = None
                if granularity == 'neuron' and left.module == right.module:
                    name, a, output = left.context
                    effect = Merge((name,), output, a, right.context[1], 1)
                if granularity == 'head' and left.module == right.module:
                    group, a, width = left.context
                    effect = Merge(group.names[:3], group.o, a * width, right.context[1] * width, width)
                condition = EqualityCondition(left.parts, right.parts)
                yield Rewrite('share_' + granularity, condition, effect)
                if granularity == 'head' and left.module == right.module:
                    group, a, width = left.context
                    b = right.context[1]
                    first = torch.arange(a * width, (a + 1) * width)
                    second = torch.arange(b * width, (b + 1) * width)
                    output = parameters.values[group.o]
                    target = (output[:, first] - output[:, second]) / 2
                    assignment = Assignment(group.o, 1, torch.cat((first, second)), torch.cat((target, -target), 1))
                    yield Rewrite('head_cancel', EqualityCondition(left.parts, right.parts, (assignment,)),
                                           effect)
