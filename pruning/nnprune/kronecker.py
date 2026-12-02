from __future__ import annotations

import functools
import math
import torch
from torch.utils.checkpoint import checkpoint as recompute
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from pruning.nnprune.vocabulary import VocabularyModule, VocabularyStatistics, VocabularyCurvature


class StopForward(Exception):
    pass


def kronecker_factors(model, inputs, settings, modules, *, b_inputs=None, max_b_tokens=None,
                      a_batch_size=None, b_batch_size=None, weights=None, checkpoint=()):
    """Damped affine K-FAC blocks (A over inputs with a bias column, B over sampled output scores).

    Optional nonnegative per-example `weights` (one per input row, with B estimated on the same inputs) reweight
    every example's contribution to both factors. The `checkpoint` modules (decoder layers of a Hugging Face model) are
    recomputed in the B backward instead of storing their activations; the factors are unchanged."""
    statistics, handles, batch_shape, phase, scale, forwarding, seen = {}, [], None, None, None, False, set()
    if weights is not None and b_inputs is not None:
        raise ValueError("example weights need A and B estimated on the same inputs")
    # When B sees exactly the A inputs, the B forward also collects A and the separate A pass is skipped.
    shared = max_b_tokens is None and (b_inputs is None or (b_inputs.shape == inputs.shape and torch.equal(b_inputs, inputs)))
    b_inputs = inputs if b_inputs is None else b_inputs
    weights = torch.ones(len(inputs), device=inputs.device) if weights is None else weights
    dtype = getattr(torch, settings.dtype)
    vocabulary = {name: VocabularyStatistics(module, dtype) for name, module in modules.items()
                  if isinstance(module, VocabularyModule)}
    observations = len(modules) - len(vocabulary) + sum(len(module.roles()) for module in modules.values()
                                                     if isinstance(module, VocabularyModule))

    def weighted(values):
        return values * scale.reshape(-1, *([1] * (values.ndim - 1))).to(values)

    def sampled(gradient, count):
        gradient = weighted(gradient)
        if settings.causal:
            gradient = gradient.reshape(*batch_shape, -1)[:, :-1]
            if max_b_tokens is not None:
                quota = max(1, math.ceil(max_b_tokens / len(b_inputs)))
                positions = torch.linspace(0, gradient.shape[1] - 1, min(quota, gradient.shape[1]),
                                           device=gradient.device).long()
                gradient = gradient.index_select(1, positions)
        gradient = gradient.detach().reshape(-1, gradient.shape[-1]).to(dtype)
        return gradient if max_b_tokens is None else gradient[:max(0, max_b_tokens - count)]

    for name, stats in vocabulary.items():
        for role, module in modules[name].roles():
            def capture_vocabulary(_module, args, output, key=name, use=role):
                stats = vocabulary[key]
                if phase == "a" or (shared and forwarding):
                    stats.input(use, args[0], scale)
                if phase == "a":
                    seen.add((key, use))
                    if len(seen) == observations:
                        raise StopForward
                else:
                    output.requires_grad_(True)
                    def accumulate_vocabulary(gradient):
                        stats.gradient(use, sampled(gradient, stats.data[use][3]))
                    output.register_hook(accumulate_vocabulary)
            handles.append(module.register_forward_hook(capture_vocabulary))
    for name, module in modules.items():
        if name in vocabulary:
            continue
        width = module.in_features + int(module.bias is not None)
        statistics[name] = [module.weight.new_zeros((width, width), dtype=dtype),
                            module.weight.new_zeros((module.out_features,) * 2, dtype=dtype), 0, 0]

        def accumulate(gradient, key=name):
            gradient = sampled(gradient, statistics[key][3])
            statistics[key][1].addmm_(gradient.T, gradient)
            statistics[key][3] += len(gradient)

        def capture(_module, args, output, key=name, bias=module.bias is not None):
            # Checkpoint recomputation reruns these hooks during backward, where `forwarding` is off.
            if phase == "a" or (shared and forwarding):
                values = args[0].detach().to(dtype)
                if bias:
                    values = torch.cat((values, values.new_ones((*values.shape[:-1], 1))), -1)
                values = weighted(values).reshape(-1, values.shape[-1])
                statistics[key][0].addmm_(values.T, values)
                statistics[key][2] += len(values)
            if phase == "a":
                seen.add(key)
                if len(seen) == observations:
                    raise StopForward
            else:
                output.requires_grad_(True)
                output.register_hook(lambda gradient: accumulate(gradient, key))
        handles.append(module.register_forward_hook(capture))
    parameters = list(model.parameters())
    required = [parameter.requires_grad for parameter in parameters]
    for parameter in parameters:
        parameter.requires_grad_(False)
    generator = torch.Generator(device=inputs.device).manual_seed(settings.seed)
    try:
        phase = "a"
        with torch.no_grad():
            for x, scale in DataLoader(TensorDataset(inputs, weights.sqrt()), batch_size=a_batch_size or settings.batch) if not shared else ():
                seen.clear()
                try:
                    model(x)
                except StopForward:  # nothing after the last requested module is needed for A
                    pass
        phase = "b"
        for layer in checkpoint:
            layer.forward = functools.partial(recompute, layer.forward, use_reentrant=False)
        with torch.enable_grad():
            b_weights = weights if b_inputs is inputs else torch.ones(len(b_inputs), device=b_inputs.device)
            for x, scale in DataLoader(TensorDataset(b_inputs, b_weights.sqrt()), batch_size=b_batch_size or settings.batch):
                counts = [values[3] for values in statistics.values()] + [data[3] for stats in vocabulary.values()
                                                                        for data in stats.data.values()]
                if max_b_tokens is not None and min(counts) >= max_b_tokens:
                    break
                x = x.detach().requires_grad_(x.is_floating_point())
                batch_shape = x.shape[:2]
                forwarding = True
                output = model(x, use_cache=False) if checkpoint else model(x)
                forwarding = False
                logits = output.logits if hasattr(output, "logits") else output
                logits = logits[:, :-1] if settings.causal else logits
                likelihood = settings.likelihood
                if likelihood == "auto":
                    likelihood = "bernoulli" if logits[:1].numel() == 1 else "categorical"
                if likelihood == "categorical":
                    probability = logits.detach().float().softmax(-1)
                    labels = torch.multinomial(probability.reshape(-1, probability.shape[-1]), 1,
                                               generator=generator).view(*probability.shape[:-1], 1)
                    gradient = -probability
                    gradient.scatter_add_(-1, labels, torch.ones_like(labels, dtype=gradient.dtype))
                elif likelihood == "bernoulli":
                    probability = logits.detach().sigmoid()
                    gradient = torch.bernoulli(probability, generator=generator) - probability
                else:
                    gradient = torch.randn(logits.shape, device=logits.device, generator=generator) / math.sqrt(settings.variance)
                if logits.requires_grad:
                    logits.backward(gradient)
    finally:
        for layer in checkpoint:
            vars(layer).pop("forward", None)
        for handle in handles:
            handle.remove()
        for parameter, flag in zip(parameters, required):
            parameter.requires_grad_(flag)
    factors = {}
    for name, (a, b, count_a, count_b) in statistics.items():
        if not count_a or not count_b:
            raise ValueError(f"No curvature observations for {name}")
        a.div_(count_a)
        b.div_(count_b)
        for factor, damping in ((a, settings.a_damping), (b, settings.b_damping)):
            factor.diagonal().add_(damping * factor.diag().mean().clamp_min(torch.finfo(factor.dtype).eps))
        factors[name] = a, b
    factors.update({name: stats.factors(settings) for name, stats in vocabulary.items()})
    return factors


def example_kl(reference, output, settings):
    """Per-example KL(p_reference || p_output) between two models' outputs under the configured likelihood."""
    if settings.likelihood == "gaussian":
        return .5 * (output - reference).square().reshape(len(output), -1).sum(1) / settings.variance
    if output[:1].numel() == 1 or settings.likelihood == "bernoulli":
        p, q = reference.sigmoid().clamp(1e-12, 1 - 1e-12), output.sigmoid().clamp(1e-12, 1 - 1e-12)
        return (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).reshape(len(output), -1).sum(1)
    log_p, log_q = reference.log_softmax(-1), output.log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1).reshape(len(output), -1).sum(1)


def inverse(matrix, keep=None):
    """Inverse of a factor restricted to the kept coordinates, zero elsewhere: dead rows or columns cannot compensate."""
    if keep is None or keep.all():
        return torch.cholesky_inverse(torch.linalg.cholesky(matrix))
    result = torch.zeros_like(matrix)
    index = keep.nonzero().flatten()
    if len(index):
        result[index[:, None], index[None, :]] = torch.cholesky_inverse(torch.linalg.cholesky(matrix[index][:, index]))
    return result


def dot(first, second, chunk=1 << 22):
    """Sum of elementwise products, accumulated in float64 over chunks so no full-size temporary is made."""
    total = 0.
    for name in first:
        a, b = first[name].reshape(-1), second[name].reshape(-1)
        for start in range(0, a.numel(), chunk):
            total += float(torch.dot(a[start:start + chunk].double(), b[start:start + chunk].double()))
    return total


class KFAC:
    """Block-diagonal metric: module m contributes B_m V A_m; no cross-module terms. Inverses are restricted to the
    rows and columns that still hold a `live` coordinate."""
    def __init__(self, factors, *, inverses=False, live=None):
        self.factors = factors
        self.vocabulary = {name: VocabularyCurvature(values, None if live is None else live[name], inverses)
                           for name, values in factors.items() if values[1].ndim == 1}
        self.inverses = {name: (inverse(a, None if live is None else live[name].any(0)),
                                inverse(b, None if live is None else live[name].any(1)))
                         for name, values in factors.items() if name not in self.vocabulary
                         for a, b in [values]} if inverses else None

    def product(self, values):
        return {name: self.vocabulary[name].product(value) if name in self.vocabulary else
                self.factors[name][1] @ value @ self.factors[name][0] for name, value in values.items()}

    def diagonal(self, name):
        if name in self.vocabulary:
            return self.vocabulary[name].diagonal()
        a, b = self.factors[name]
        return b.diag()[:, None] * a.diag()[None, :]

    def inverse_diagonal(self, name):
        if name in self.vocabulary:
            return self.vocabulary[name].inverse_diagonal()
        a, b = self.inverses[name]
        return b.diag()[:, None] * a.diag()[None, :]

    def precondition(self, values):
        if self.inverses is None:
            return {name: value / self.diagonal(name).clamp_min(torch.finfo(value.dtype).tiny)
                    for name, value in values.items()}
        return {name: self.vocabulary[name].precondition(value) if name in self.vocabulary else
                self.inverses[name][1] @ value @ self.inverses[name][0] for name, value in values.items()}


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


@torch.no_grad()
def masked_cg(metric, reference, start, free, *, rtol, iterations, strict, stop="residual"):
    """Minimise 0.5 (V-W)' F (V-W) over the free coordinates; the rest stay at `start`.

    `stop=residual` ends when the residual falls to `rtol` times the gradient at W on the free coordinates (the
    scale of the fixed deletions); `stop=damage` ends when an iteration lowers that quadratic, the predicted damage,
    by less than `rtol` times its value. This is one CG solve in the factors' precision. Below float64, a solve that
    stalls above its tolerance (a heavily pruned module) is then refined: float64 residuals from float64 copies of the
    factors, made only then because they cost memory, and corrections in the factors' precision."""
    def state(curvature, value, target):
        delta = {name: value[name] - target[name] for name in value}
        product = curvature.product(delta)
        damage = .5 * dot(delta, product)
        return {name: tensor.neg_().masked_fill_(~free[name], 0.) for name, tensor in product.items()}, damage

    def norm(values):
        return math.sqrt(dot(values, values))

    working = next(iter(metric.factors.values()))[0].dtype
    lower = working != torch.float64
    curvature, target = metric, reference
    initial = norm(state(curvature, {name: torch.where(free[name], reference[name], tensor) for name, tensor in start.items()}, target)[0])
    value = {name: tensor.clone() for name, tensor in start.items()}
    count, positive, converged = 0, True, initial == 0
    if not converged:
        current, now = state(curvature, value, target)
        step, count, positive, settled = conjugate_gradient(
            metric, current, free, tolerance=0. if stop == "damage" else rtol * initial, iterations=iterations,
            patience=50 if lower else None, damage=now if stop == "damage" else None, drop=rtol)
        for name in value:
            value[name] += step[name]
        converged = settled if stop == "damage" else norm(state(curvature, value, target)[0]) <= rtol * initial
    if not converged and positive and lower:
        curvature = KFAC({name: tuple(factor.double() for factor in metric.factors[name]) for name in reference})
        target = {name: tensor.double() for name, tensor in reference.items()}
        initial = norm(state(curvature, {name: torch.where(free[name], reference[name], tensor).double()
                                         for name, tensor in start.items()}, target)[0])
        value, previous = {name: tensor.double() for name, tensor in value.items()}, None
        while count < iterations and positive:
            current, now = state(curvature, value, target)
            converged = (norm(current) <= rtol * initial if stop == "residual" else
                         previous is not None and previous - now <= rtol * now)
            if converged:
                break
            previous = now
            step, used, positive, _ = conjugate_gradient(
                metric, {name: tensor.to(working) for name, tensor in current.items()}, free,
                tolerance=0. if stop == "damage" else max(rtol * initial, 1e-3 * norm(current)),
                iterations=iterations - count, patience=50, damage=now if stop == "damage" else None, drop=rtol)
            count += max(used, 1)
            for name in value:
                value[name] += step[name].double()
    if not positive and strict:
        raise RuntimeError("masked CG encountered nonpositive curvature")
    relative = norm(state(curvature, value, target)[0]) / initial if initial > 0 else 0.
    if stop == "residual":
        converged = relative <= rtol
    if strict and not converged:
        raise RuntimeError(f"masked CG ({stop}) did not converge in {iterations} iterations; relative residual={relative:g}")
    return {name: tensor.to(start[name].dtype) for name, tensor in value.items()}, {"iterations": count, "relative_residual": relative}


def damage(metric, reference, value):
    delta = {name: value[name] - reference[name] for name in value}
    return .5 * dot(delta, metric.product(delta))
