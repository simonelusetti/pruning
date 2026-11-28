from __future__ import annotations

import torch
from pruning.evaluation import tensor_batches
from pruning.nnprune.tensors import lowest_masks, unflatten


class Berman:

    def __init__(self, options):
        self.cfg, self.data = options, None
        self.scheme = options.get("scheme", "iterative")
        self.cached_scores = None
        if self.scheme not in {"one_shot", "iterative", "global", "exact", "magnitude", "fim"} or options.get("avg_points", 3) < 2:
            raise ValueError("Invalid Berman scheme or path quadrature size")

    def propose(self, problem, target, index, progress):
        return self.path_variant(problem, target)

    def path_variant(self, problem, target):
        from pruning.nnprune.third_party.fdist_fim import calculate_fim_backprop, fisher_entries_forward
        net, device = problem.model, problem.device
        if self.data is None:
            self.data = tensor_batches(problem.fisher_data(self.cfg.fisher_n, self.cfg.fisher_seed), self.cfg.batch_size)
        parameters = dict(net.named_parameters())
        excluded = set(self.cfg.get("exclude", ()))
        original = {name: value.detach().clone() for name, value in parameters.items()}
        def diagonal():
            flat = calculate_fim_backprop(net, self.data, device=str(device)).to(device)
            return unflatten(flat, parameters)
        if self.scheme in {"one_shot", "magnitude", "fim"} and self.cached_scores is not None:
            scores = self.cached_scores
        elif self.scheme == "magnitude":
            scores = {name: value.abs() for name, value in original.items()}
            self.cached_scores = scores
        else:
            points = self.cfg.get("avg_points", 3)
            if self.scheme == "global":
                roots = {name: torch.zeros_like(value) for name, value in original.items()}
                try:
                    for alpha in torch.linspace(1., 1./points, points).tolist():
                        with torch.no_grad():
                            for name, value in parameters.items():
                                value.copy_(original[name] * alpha)
                        for name, value in diagonal().items():
                            roots[name] += value.clamp_min(0).sqrt() / points
                finally:
                    with torch.no_grad():
                        for name, value in parameters.items():
                            value.copy_(original[name])
            else:
                metric = diagonal()
                if self.scheme == "exact":
                    for name, value in original.items():
                        if name in excluded:
                            continue
                        indices = value.flatten().ne(0).nonzero().flatten()
                        total = metric[name].flatten()[indices].clone()
                        for alpha in torch.linspace(1., 0., points).tolist()[1:]:
                            total += fisher_entries_forward(net, self.data, name, indices,
                                torch.full((len(indices),), alpha, device=device), device=str(device),
                                probe_batch=self.cfg.get("probe_batch", 32), sample_chunk=self.cfg.get("sample_chunk", 16)).to(device)
                        metric[name].flatten()[indices] = total / points
                roots = {name: value.clamp_min(0).sqrt() for name, value in metric.items()}
            scores = metric if self.scheme == "fim" else {name: roots[name] * value.abs() for name, value in original.items()}
            if self.scheme in {"one_shot", "fim"}:
                self.cached_scores = scores
        allowed = {name: value.ne(0) & (name not in excluded) for name, value in original.items()}
        count = max(0, round(target * problem.total) - (problem.initial_nonzero - sum(int(value.count_nonzero()) for value in original.values())))
        selected = lowest_masks({name: scores[name].masked_fill(~allowed[name], torch.inf) for name in original},
                                min(count, sum(int(mask.sum()) for mask in allowed.values())))
        count = sum(int(mask.sum()) for mask in selected.values())
        with torch.no_grad():
            for name, value in parameters.items():
                value.masked_fill_(selected[name], 0)
        return {"kind": f"berman_{self.scheme}", "n_deleted": count}
