from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def paired(values, reference):
    difference = values.double() - reference.double()
    return float(difference.mean()), (float(difference.std(unbiased=True) / math.sqrt(len(difference)))
                                     if len(difference) > 1 else math.inf)


def loss_change(values, reference):
    mean, se = paired(values, reference)
    return {"loss": float(values.mean()), "delta": mean, "se": se, "variance": float(values.var()),
            "damage_percent": 100 * (float(values.mean() / reference.mean()) - 1)}


def tensor_batches(data, batch_size):
    return data if isinstance(data, DataLoader) else DataLoader(TensorDataset(*data), batch_size=batch_size)


def prediction_loss(output, labels, likelihood="auto", variance=1.):
    output = output.logits if hasattr(output, "logits") else output
    if likelihood == "auto":
        likelihood = "bernoulli" if output[:1].numel() == 1 else "categorical"
    if likelihood == "categorical":
        values = F.cross_entropy(output.reshape(-1, output.shape[-1]), labels.reshape(-1), reduction="none")
    elif likelihood == "bernoulli":
        values = F.binary_cross_entropy_with_logits(output, labels.to(output).reshape_as(output), reduction="none")
    else:
        values = .5 * ((output - labels.reshape_as(output)).square() / variance + torch.log(output.new_tensor(2 * torch.pi * variance)))
    return values.reshape(len(output), -1).mean(1)


@torch.inference_mode()
def supervised_losses(model, data, device, batch_size, *, likelihood="auto", variance=1.):
    return torch.cat([prediction_loss(model(x.to(device)), y.to(device), likelihood, variance).cpu()
                      for x, y in tensor_batches(data, batch_size)]).double()


@torch.no_grad()
def classification_metrics(model, data, device):
    """Accuracy and multiclass Matthews correlation (Gorodkin) of argmax predictions."""
    predicted, labels = zip(*[(model(x.to(device)).argmax(-1).cpu(), y) for x, y in data])
    predicted, labels = torch.cat(predicted), torch.cat(labels).long()
    classes = int(max(predicted.max(), labels.max())) + 1
    confusion = torch.bincount(labels * classes + predicted, minlength=classes * classes).view(classes, classes).double()
    total, correct = confusion.sum(), confusion.trace()
    truth, guess = confusion.sum(1), confusion.sum(0)
    denominator = ((total ** 2 - guess @ guess) * (total ** 2 - truth @ truth)).sqrt()
    return {"accuracy": float(correct / total),
            "mcc": float((correct * total - guess @ truth) / denominator) if denominator > 0 else 0.}


def rank_candidates(candidates, *, values, key, tie_key, n_sigma):
    """Prefer `tie_key` among candidates statistically tied with the best; always retain the best itself."""
    if not candidates:
        return None, 0
    best = min(candidates, key=key)
    if tie_key is None:
        return best, 1
    ties = []
    reference = values(best)
    for candidate in candidates:
        delta, se = paired(values(candidate), reference)
        if candidate is best or delta <= n_sigma * se:
            ties.append(candidate)
    return min(ties, key=tie_key), len(ties)


@torch.inference_mode()
def language_losses(model, sequences, batch_size=2):
    device = next(model.parameters()).device
    ids = sequences if torch.is_tensor(sequences) else torch.cat(sequences)
    batches = tensor_batches((ids,), batch_size)
    losses = []
    for (ids,) in batches:
        ids = ids.to(device)
        logits = model(ids, use_cache=False).logits[:, :-1].float()
        losses.append(prediction_loss(logits, ids[:, 1:], "categorical").cpu())
    return torch.cat(losses).double()


def choose_candidate(problem, proposals, protocol):
    before = problem.snapshot()
    count = problem.remaining()
    evaluated = []
    by_loss = protocol.candidate_selection == "loss"
    for proposal in proposals:
        problem.restore(before)
        if proposal["apply"]() is False:
            continue
        saved = count - problem.remaining()
        if saved <= 0:
            continue
        if not by_loss:
            cost = proposal.get("fisher_cost_per_removed",
                                proposal.get("fisher_cost", proposal.get("proxy_cost", float("inf"))))
            evaluated.append((proposal, saved, cost, None))
        else:
            values = problem.losses("selection")
            evaluated.append((proposal, saved, float(values.mean()), values))
    problem.restore(before)
    chosen, n_ties = rank_candidates(evaluated, values=lambda item: item[3], key=lambda item: item[2],
                                    tie_key=(lambda item: (-item[1], item[2])) if by_loss else None,
                                    n_sigma=protocol.n_sigma)
    if chosen is None:
        return None
    chosen[0]["apply"]()
    return {key: value for key, value in chosen[0].items() if key != "apply"} | {
        "actual_savings": chosen[1], "n_candidates": len(evaluated), "n_ties": n_ties}
