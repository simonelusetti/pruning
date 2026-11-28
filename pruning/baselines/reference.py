from __future__ import annotations

import math
import torch
from torch.utils.data import DataLoader, TensorDataset
from pruning.nnprune.network import parameter_name
from pruning.nnprune.tensors import lowest_masks
from pruning.nnprune.hooks import capture_inputs


class ReferenceBaseline:
    """Uncompensated ranking controls: magnitude, random or Wanda-style |W|·‖x‖ scores.

    scope=global ranks every pruned tensor together; scope=local removes the target fraction from each tensor."""

    def __init__(self, problem, branch):
        options = self.options = branch.options
        self.scope, self.scores = branch.scope, None
        if options.score not in {"magnitude", "wanda", "random"} or options.refresh not in {"frozen", "step"} or branch.scope not in {"local", "global"}:
            raise ValueError("reference scores are magnitude, wanda or random; refresh frozen or step; scope local or global")

    def counts(self, sizes, removed, target):
        if self.scope == "global":
            return {None: max(0, math.ceil(target * sum(sizes.values())) - sum(removed.values()))}
        return {name: max(0, math.ceil(target * size) - removed[name]) for name, size in sizes.items()}

    @torch.no_grad()
    def propose(self, problem, target, index, progress):
        parameters = dict(problem.model.named_parameters())
        if self.scores is None or self.options.refresh == "step":
            self.scores = self.model_scores(problem)
        names = list(self.scores)
        masks = problem.extra.setdefault("pruned_coordinates", {name: torch.ones_like(parameters[name], dtype=torch.bool) for name in names})
        problem.extra["pruned_coordinate_convention"] = "live"
        scores = {name: self.scores[name].masked_fill(~(masks[name] & parameters[name].ne(0)), torch.inf) for name in names}
        count = 0
        for name, quota in self.counts({name: masks[name].numel() for name in names},
                                       {name: int((~masks[name]).sum()) for name in names}, target).items():
            group = names if name is None else [name]
            selected = lowest_masks({key: scores[key] for key in group},
                                    min(quota, sum(int(scores[key].isfinite().sum()) for key in group)))
            for key, local in selected.items():
                parameters[key].masked_fill_(local, 0.)
                masks[key] &= ~local
            count += sum(int(mask.sum()) for mask in selected.values())
        return {"kind": self.options.score, "n_deleted": count}

    def model_scores(self, problem):
        modules = problem.affine_modules()
        parameters = {parameter_name(name, suffix): value for name, module in modules.items()
                      for suffix, value in module.named_parameters(recurse=False)
                      if suffix == "weight" or self.options.include_bias}
        if self.options.score == "wanda":
            x, _ = problem.fisher_data(self.options.fisher_n, self.options.fisher_seed)
            norms = input_norms(problem.model, modules, x, self.options.batch_size)
            return {name: value.abs() * (norms[name.rpartition('.')[0]][None, :] if value.ndim == 2 else math.sqrt(len(x)))
                    for name, value in parameters.items()}
        generator = torch.Generator(device=problem.device).manual_seed(problem.cfg.benchmark.seed + 11)
        return {name: (value.abs().clone() if self.options.score == "magnitude" else
                       torch.rand(value.shape, device=value.device, generator=generator)) for name, value in parameters.items()}


@torch.no_grad()
def input_norms(model, modules, inputs, batch_size):
    squares = {name: module.weight.new_zeros(module.in_features, dtype=torch.float64) for name, module in modules.items()}

    def capture(key, value):
        squares[key].add_(value.detach().reshape(-1, value.shape[-1]).double().square().sum(0))
    with capture_inputs(modules, capture):
        for (x,) in DataLoader(TensorDataset(inputs), batch_size=batch_size):
            model(x)
    return {name: value.sqrt() for name, value in squares.items()}
