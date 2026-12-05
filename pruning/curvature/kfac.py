"""K-FAC estimation and block-diagonal metric operations."""
from __future__ import annotations

import functools
import math
import torch
from torch.utils.checkpoint import checkpoint as recompute
from torch.utils.data import DataLoader, TensorDataset
from pruning.models.vocabulary import VocabularyView
from pruning.curvature.vocabulary import VocabularyStatistics, VocabularyCurvature, damp


class StopForward(Exception):
    pass


def kronecker_factors(model, inputs, settings, modules, *, b_inputs=None, max_b_tokens=None,
                      a_batch_size=None, b_batch_size=None, checkpoint=()):
    """Damped affine K-FAC blocks (A over inputs with a bias column, B over sampled output scores).

    Decoder-layer checkpointing recomputes activations during backward without changing the factors."""
    statistics, handles, batch_shape, phase, forwarding, seen = {}, [], None, None, False, set()
    # When B sees exactly the A inputs, the B forward also collects A and the separate A pass is skipped.
    shared = max_b_tokens is None and (b_inputs is None or (b_inputs.shape == inputs.shape and torch.equal(b_inputs, inputs)))
    b_inputs = inputs if b_inputs is None else b_inputs
    dtype = getattr(torch, settings.dtype)
    vocabulary = {name: VocabularyStatistics(module, dtype) for name, module in modules.items()
                  if isinstance(module, VocabularyView)}
    observations = len(modules) - len(vocabulary) + sum(len(module.roles()) for module in modules.values()
                                                     if isinstance(module, VocabularyView))

    def sampled(gradient, count):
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
                    stats.input(use, args[0])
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
                values = values.reshape(-1, values.shape[-1])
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
            for (x,) in DataLoader(TensorDataset(inputs), batch_size=a_batch_size or settings.batch) if not shared else ():
                seen.clear()
                try:
                    model(x)
                except StopForward:  # nothing after the last requested module is needed for A
                    pass
        phase = "b"
        for layer in checkpoint:
            layer.forward = functools.partial(recompute, layer.forward, use_reentrant=False)
        with torch.enable_grad():
            for (x,) in DataLoader(TensorDataset(b_inputs), batch_size=b_batch_size or settings.batch):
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
            damp(factor, damping)
        factors[name] = a, b
    factors.update({name: stats.factors(settings) for name, stats in vocabulary.items()})
    return factors


def inverse(matrix, keep=None):
    """Inverse of a factor restricted to the kept coordinates, zero elsewhere: dead rows or columns cannot compensate."""
    if keep is None or keep.all():
        return torch.cholesky_inverse(torch.linalg.cholesky(matrix))
    result = torch.zeros_like(matrix)
    index = keep.nonzero().flatten()
    if len(index):
        result[index[:, None], index[None, :]] = torch.cholesky_inverse(torch.linalg.cholesky(matrix[index][:, index]))
    return result


class KFAC:
    """Block-diagonal metric: module m contributes B_m V A_m; no cross-module terms. Inverses are restricted to the
    rows and columns that still hold a `live` coordinate. Precision copies without inverses only supply products."""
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

    def inverse_diagonal(self, name):
        if name in self.vocabulary:
            return self.vocabulary[name].inverse_diagonal()
        a, b = self.inverses[name]
        return b.diag()[:, None] * a.diag()[None, :]

    def precondition(self, values):
        return {name: self.vocabulary[name].precondition(value) if name in self.vocabulary else
                self.inverses[name][1] @ value @ self.inverses[name][0] for name, value in values.items()}

    def to(self, dtype, *, names):
        return KFAC({name: tuple(factor.to(dtype) for factor in self.factors[name]) for name in names})


def load_metric(store, names, *, device, live=None):
    factors = {name: tuple(factor.to(device) for factor in store.get(name, device)) for name in names}
    return KFAC(factors, inverses=True,
                live=None if live is None else {name: live[name].to(device) for name in names})
