"""Constrained quadratic compensation; no model installation or canonicalization."""
from __future__ import annotations

import math
import torch
from pruning.curvature.solve import dot, conjugate_gradient
from pruning import constraints


@torch.no_grad()
def masked_cg(metric, reference, start, free, *, rtol, iterations, stop="residual", equalities=None):
    """Minimise 0.5 (V-W)' F (V-W) over the free coordinates; the rest stay at `start`.

    `stop=residual` ends when the residual falls to `rtol` times the gradient at W on the free coordinates (the
    scale of the fixed deletions); `stop=damage` ends when an iteration lowers that quadratic, the predicted damage,
    by less than `rtol` times its value. This is one CG solve in the factors' precision. Below float64, a solve that
    stalls above its tolerance (a heavily pruned module) is then refined: float64 residuals from float64 copies of the
    factors, made only then because they cost memory, and corrections in the factors' precision."""
    def project(values):
        return ({name: value.masked_fill_(~free[name], 0.) for name, value in values.items()}
                if equalities is None else equalities.project(values, free))

    class TangentMetric:
        def __init__(self, curvature):
            self.curvature = curvature

        def product(self, values):
            return project(self.curvature.product(project(values)))

        def precondition(self, values):
            return project(self.curvature.precondition(values))

    def state(curvature, value, target):
        delta = {name: value[name] - target[name] for name in value}
        product = curvature.product(delta)
        damage = .5 * dot(delta, product)
        return project({name: tensor.neg_() for name, tensor in product.items()}), damage

    def norm(values):
        return math.sqrt(dot(values, values))

    working = next(iter(metric.factors.values()))[0].dtype
    lower = working != torch.float64
    curvature, target = metric, reference
    value = {name: tensor.clone() for name, tensor in start.items()}
    if equalities is not None:
        value = equalities.feasible(value, free)
    initial_value = {name: torch.where(free[name], reference[name], tensor) for name, tensor in start.items()}
    if equalities is not None:
        initial_value = equalities.feasible(initial_value, free)
    initial = norm(state(curvature, initial_value, target)[0])
    roundoff = 0.
    if equalities is not None:
        # A feasible equality can leave only subtraction roundoff in the tangent gradient.
        bound = 0.
        for factors in metric.factors.values():
            bound = max(bound, sum(float(a.abs().sum(1).max()) * float(b.abs().sum(1).max() if b.ndim == 2 else b.abs().max())
                                   for a, b in zip(factors[::2], factors[1::2])))
        roundoff = 8 * torch.finfo(torch.float64).eps * bound * max(norm(reference), norm(value))
    tolerance = max(rtol * initial, roundoff)
    count, positive, converged = 0, True, initial <= roundoff
    if not converged:
        current, now = state(curvature, value, target)
        step, count, positive, settled = conjugate_gradient(
            metric if equalities is None else TangentMetric(metric), current, free,
            tolerance=roundoff if stop == "damage" else tolerance, iterations=iterations,
            patience=50 if lower else None, damage=now if stop == "damage" else None, drop=rtol)
        for name in value:
            value[name] += step[name]
        converged = settled if stop == "damage" else norm(state(curvature, value, target)[0]) <= tolerance
    if not converged and positive and lower:
        curvature = metric.to(torch.float64, names=reference)
        target = {name: tensor.double() for name, tensor in reference.items()}
        initial = norm(state(curvature, {name: tensor.double() for name, tensor in initial_value.items()}, target)[0])
        tolerance = max(rtol * initial, roundoff)
        value, previous = {name: tensor.double() for name, tensor in value.items()}, None
        while count < iterations and positive:
            current, now = state(curvature, value, target)
            converged = (norm(current) <= tolerance if stop == "residual" else
                         previous is not None and previous - now <= rtol * now)
            if converged:
                break
            previous = now
            step, used, positive, _ = conjugate_gradient(
                metric if equalities is None else TangentMetric(metric),
                {name: tensor.to(working) for name, tensor in current.items()}, free,
                tolerance=roundoff if stop == "damage" else max(tolerance, 1e-3 * norm(current)),
                iterations=iterations - count, patience=50, damage=now if stop == "damage" else None, drop=rtol)
            count += max(used, 1)
            for name in value:
                value[name] += step[name].double()
    if not positive:
        raise RuntimeError("masked CG encountered nonpositive curvature")
    residual = norm(state(curvature, value, target)[0])
    relative = residual / initial if initial > 0 else 0.
    if stop == "residual":
        converged = residual <= tolerance
    if not converged:
        raise RuntimeError(f"masked CG ({stop}) did not converge in {iterations} iterations; relative residual={relative:g}")
    value = {name: tensor.to(start[name].dtype) for name, tensor in value.items()}
    return value if equalities is None else equalities.feasible(value, free)


def damage(metric, reference, value):
    delta = {name: value[name] - reference[name] for name in value}
    return .5 * dot(delta, metric.product(delta))


def compensate(metric, reference, target, free, *, edges=(), rtol, iterations, stop):
    """Return compensated values and predicted damage without reading or installing model state."""
    equalities = (constraints.Equalities(edges, {name: value.shape for name, value in reference.items()},
                                        next(iter(reference.values())).device) if edges else None)
    solved = masked_cg(metric, reference, target, free, rtol=rtol, iterations=iterations,
                       stop=stop, equalities=equalities)
    return solved, damage(metric, reference, solved)
