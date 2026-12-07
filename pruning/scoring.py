"""Individual scalar, structural and equality prices from tensor snapshots."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import torch
from pruning.candidates.structures import Assignment, FixedCondition, condition_groups, structure_pool
from pruning.candidates.attention import attention_rewrites
from pruning.candidates.sharing import EqualityCondition, rewrites
from pruning.curvature.kfac import load_metric
from pruning.curvature.solve import conjugate_gradient, dot, project_null
from pruning.state import ParameterSnapshot
from pruning import constraints


@dataclass
class ScoredCandidates:
    parameters: ParameterSnapshot
    units: list
    scalar_costs: dict
    structures: dict
    constraint_costs: dict | None
    rewrites: list
    weights: bool


def conditioned(a, fan):
    """Second moments of a row's first `fan` inputs with the rest of the row (its bias) left free to compensate: the
    Schur complement, which is the inverse of that block of the inverse."""
    if fan == a.shape[0]:
        return a
    return a[:fan, :fan] - a[:fan, fan:] @ torch.linalg.solve(a[fan:, fan:], a[fan:, :fan])


def blocks(matrix, index):
    """Inverse of matrix[index_u, index_u] for every unit. Restricted inverses hold dead coordinates as
    zero rows and columns, so the inverse of the live part (dead diagonal set to one, then zeroed) is the pseudo-inverse."""
    index = index.to(matrix.device)
    block = matrix[index[:, :, None], index[:, None, :]]
    dead = block.diagonal(dim1=1, dim2=2) <= 0
    inverse = torch.linalg.inv(block + torch.diag_embed(dead.to(block.dtype))) if index.shape[1] > 1 else 1 / (block + dead[:, :, None])
    return inverse.masked_fill(dead[:, :, None] | dead[:, None, :], 0.)


def structure_costs(left, right, weights, cut):
    """0.5 sum_bc weights[u,b,c] <left_b, right_c> over each unit's rows or columns: the K-FAC cost of deleting them
    together (exact OBS with inverse blocks, OBD with factor blocks)."""
    index = cut.index.to(left.device)
    if cut.axis == 0:
        return .5 * torch.einsum("ubc,ubf,ucf->u", weights, left[index], right[index])
    return .5 * torch.einsum("ubc,fub,fuc->u", weights, left[:, index], right[:, index])


def parameter_costs(name, values, metric, edges):
    value = values[name]
    costs = .5 * value.square() * (1 / metric.inverse_diagonal(name))
    edges = [(a, b) for a, b in edges if a.name in values and b.name in values]
    if edges:
        all_costs = {key: costs if key == name else .5 * tensor.square() / metric.inverse_diagonal(key)
                     for key, tensor in values.items()}
        graph = constraints.Equalities(edges, {key: tensor.shape for key, tensor in values.items()}, value.device)
        totals = graph.totals(graph.gather(all_costs))
        graph.install(all_costs, totals[graph.groups])
        costs = all_costs[name]
    return costs


def constraint_costs_for(constraint, value, metric):
    """Joint zero-cut damage; cleanup-only parameters are not constrained or charged."""
    a, b = metric.factors[constraint.name]
    if constraint.axis == 0:
        fan = value.shape[1] if constraint.fan is None else constraint.fan
        rows = value[:, :fan]
        moments = conditioned(a, fan)
        weights = blocks(metric.inverses[constraint.name][1], constraint.index)
        return structure_costs(rows @ moments, rows, weights, constraint)
    weights = blocks(metric.inverses[constraint.name][0], constraint.index)
    return structure_costs(b @ value, value, weights, constraint)


def subspace_assignment(name, axis, index, direction, *, parameters, metric, fan=None):
    value = parameters[name]
    index = index.to(value.device)
    inverse = metric.inverses[name][1 if axis == 0 else 0][index[:, None], index]
    if axis == 0:
        target = value[index].clone()
        width = target.shape[1] if fan is None else fan
        target[:, :width] = project_null(target[:, :width], direction, inverse)
    else:
        target = project_null(value[:, index].T, direction, inverse).T
    return Assignment(name, axis, index, target)


def fixed_cost(condition, parameters, metric):
    total = next(iter(parameters.values())).new_zeros(())
    for assignment in condition.assignments:
        value = parameters[assignment.name]
        index = assignment.index.to(value.device)
        current = value.reshape(-1)[index] if assignment.axis == 2 else value[index] if assignment.axis == 0 else value[:, index]
        delta = assignment.value.to(value) - current
        if not delta.ne(0).any():
            continue
        a, b = metric.factors[assignment.name]
        if assignment.axis == 2:
            rows, cols = index // value.shape[1], index % value.shape[1]
            inverse_a, inverse_b = metric.inverses[assignment.name]
            gram = inverse_b[rows[:, None], rows] * inverse_a[cols[:, None], cols]
            total += .5 * (delta @ torch.linalg.solve(gram, delta))
        elif assignment.axis == 0:
            weight = torch.linalg.inv(metric.inverses[assignment.name][1][index][:, index])
            total += .5 * ((weight @ delta) * (delta @ a)).sum()
        else:
            weight = torch.linalg.inv(metric.inverses[assignment.name][0][index][:, index])
            total += .5 * ((b @ delta) * (delta @ weight)).sum()
    return total.clamp_min(0)


def equality_cost(condition, parameters, metric):
    source = parameters
    names = {part.name for edge in condition.edges for part in edge}
    parameters = {name: value for name, value in parameters.items() if name in names}
    residual = condition.difference(parameters)
    if not residual.ne(0).any():
        return fixed_cost(FixedCondition(condition.assignments), source, metric)
    condition = condition.to(residual.device, materialize=True)
    diagonals = {name: metric.inverse_diagonal(name) for name in parameters}
    diagonal = torch.cat([a.get(diagonals) + b.get(diagonals) for a, b in condition.edges])
    class ConstraintMetric:
        def product(self, values):
            response = metric.precondition(condition.adjoint(values['equality'], parameters))
            return {'equality': condition.difference(response)}

        def precondition(self, values):
            return {'equality': values['equality'] / diagonal.clamp_min(torch.finfo(diagonal.dtype).tiny)}
    rhs = {'equality': residual}
    solved, _, positive = conjugate_gradient(
        ConstraintMetric(), rhs, {'equality': torch.ones_like(residual, dtype=torch.bool)},
        tolerance=1e-6 * math.sqrt(dot(rhs, rhs)), iterations=max(100, 2 * len(residual)))
    error = ConstraintMetric().product(solved)['equality'] - residual
    if not positive or error.norm() > 1e-4 * residual.norm():
        raise RuntimeError('Equality constraint damage solve did not converge')
    return (.5 * (residual.double() @ solved['equality'].double())).clamp_min(0) + fixed_cost(FixedCondition(condition.assignments), source, metric)


def score_weights(parameters, names, store, *, device):
    connected = constraints.closure(names, parameters.edges)
    metric_names = [name for name in parameters.values if name in connected]
    values = {name: parameters.values[name].to(device) for name in metric_names}
    metric = load_metric(store, metric_names, device=device, live=parameters.live)
    for name in names:
        eligible = parameters.initial[name].to(device) & parameters.live[name].to(device) & values[name].ne(0)
        store[("cost", name)] = parameter_costs(name, values, metric, parameters.edges).masked_fill(~eligible, torch.inf)


def score(parameters, units, store, *, device, mode, damage, sharing, extended=False):
    """Price independent requirements; selection receives tensors and costs, never a model or config."""
    scalar_costs, priced_rewrites = {}, []
    unit_for = {name: names for names, _ in units for name in names}
    state_device = next(iter(parameters.values.values())).device

    def price_rewrites(names, candidates, values, metric):
        for rewrite in candidates:
            price = float(equality_cost(rewrite.condition, values, metric) if isinstance(rewrite.condition, EqualityCondition)
                          else fixed_cost(rewrite.condition, values, metric))
            if math.isfinite(price):
                priced_rewrites.append((names, rewrite.cpu(), price))

    structures = {names: structure_pool({name: parameters.values[name] for name in names}, parameters.fans,
                                        parameters.groups, nested=True, scoring=True,
                                        constrain_key_bias=damage == 'sum') for names, _ in units}
    joint_costs = {} if damage == 'constraint' else None
    for names, attention in units:
        for group in attention if extended else ():
            scope = constraints.connected(names, unit_for, parameters.edges)
            metric = load_metric(store, scope, device=device)
            values = {name: parameters.values[name].to(device) for name in scope}
            assign = partial(subspace_assignment, parameters=values, metric=metric)
            price_rewrites(scope, attention_rewrites(values, group, assign), values, metric)
        connected = constraints.closure(names, parameters.edges)
        scope = [name for name in parameters.values if name in connected]
        metric = load_metric(store, scope, device=device, live=parameters.live)
        edges = [(a, b) for a, b in parameters.edges if a.name in scope and b.name in scope]
        for name in names:
            price_names = scope if edges else (name,)
            values = {key: parameters.values[key].to(device) for key in price_names}
            scalar_costs[name] = parameter_costs(name, values, metric, edges).to(state_device)
        del values
        if joint_costs is not None:
            joint_costs[names] = [torch.stack([
                constraint_costs_for(structures[names][index].conditions[condition],
                                     parameters.values[structures[names][index].conditions[condition].name].to(device), metric).clamp_min(0).to(
                    device=state_device, dtype=torch.float64) for index, condition in alternatives])
                for alternatives in condition_groups(structures[names])]
    del metric
    sharing_groups = {}
    for position, rewrite in enumerate(rewrites(parameters, sharing)):
        names = constraints.connected((part.name for edge in rewrite.condition.edges for part in edge), unit_for, parameters.edges)
        sharing_groups.setdefault(names, []).append((position, rewrite.cpu()))
    sharing_prices = []
    for names, proposals in sharing_groups.items():
        metric = load_metric(store, names, device=device)
        values = {name: parameters.values[name].to(device) for name in names}
        for position, rewrite in proposals:
            price = float(equality_cost(rewrite.condition, values, metric))
            if math.isfinite(price):
                sharing_prices.append((position, (names, rewrite, price)))
        del metric, values
    # Scope grouping reuses inverses; restore proposal order to preserve ranking ties.
    priced_rewrites.extend(proposal for _, proposal in sorted(sharing_prices, key=lambda item: item[0]))
    return ScoredCandidates(parameters, units, scalar_costs, structures, joint_costs, priced_rewrites, mode != 'structure')
