"""Shared linear-system operations for curvature-based pricing and compensation."""
from __future__ import annotations

import math
import torch


def dot(first, second, chunk=1 << 22):
    """Sum of elementwise products, accumulated in float64 over chunks so no full-size temporary is made."""
    total = 0.
    for name in first:
        a, b = first[name].reshape(-1), second[name].reshape(-1)
        for start in range(0, a.numel(), chunk):
            total += float(torch.dot(a[start:start + chunk].double(), b[start:start + chunk].double()))
    return total


def conjugate_gradient(metric, rhs, free, *, tolerance, iterations, patience=None, damage=None, drop=0.):
    """Preconditioned CG for F_FF x = rhs_F from x = 0 until the residual norm reaches `tolerance`; with `patience`,
    also stop once that many iterations pass without a 1% improvement. With the starting `damage`, also stop once an
    iteration lowers the quadratic by less than `drop` times its current value (each step lowers it by alpha r'z / 2).
    Returns x, iterations, whether the curvature stayed positive and whether the damage criterion was met."""
    def masked(values):
        """Zero the fixed coordinates in place (every caller passes freshly made tensors)."""
        for name, tensor in values.items():
            tensor.masked_fill_(~free[name], 0.)
        return values

    def residual():
        return masked({name: product.neg_().add_(rhs[name]) for name, product in metric.product(x).items()})

    x = {name: torch.zeros_like(tensor) for name, tensor in rhs.items()}
    current, count, best, waited, change = masked({name: tensor.clone() for name, tensor in rhs.items()}), 0, math.inf, 0, 0.
    if math.sqrt(dot(current, current)) <= tolerance:
        return x, count, True, True
    z = masked(metric.precondition(current))
    direction, rz = z, dot(current, z)
    for count in range(1, iterations + 1):
        product = masked(metric.product(direction))
        curvature = dot(direction, product)
        if not math.isfinite(curvature) or curvature <= 0:
            return x, count, False, False
        alpha = rz / curvature
        for name in x:
            x[name].add_(direction[name], alpha=alpha)
            current[name].sub_(product[name], alpha=alpha)
        if damage is not None:
            change -= .5 * alpha * rz
            if .5 * alpha * rz <= drop * (damage + change):
                return x, count, True, True
        norm = math.sqrt(dot(current, current))
        if norm <= tolerance:
            current = residual()  # A fresh residual guards against recursive drift.
            if math.sqrt(dot(current, current)) <= tolerance:
                break
            z = masked(metric.precondition(current))
            direction, rz = z, dot(current, z)
            continue
        best, waited = (norm, 0) if norm < .99 * best else (best, waited + 1)
        if patience is not None and waited >= patience:
            break
        z = masked(metric.precondition(current))
        next_rz = dot(current, z)
        for name in z:  # the previous direction is not needed again, so it is updated in place
            direction[name].mul_(next_rz / rz).add_(z[name])
        rz = next_rz
    return x, count, True, False
