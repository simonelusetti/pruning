from __future__ import annotations

import math
import time
from pruning.evaluation import loss_change
from pruning.profiling import measure_problem


def targets(schedule):
    if schedule.mode == "target" or schedule.target == 0:
        return [schedule.target]
    count = min(math.ceil(schedule.target / schedule.step_size), schedule.max_steps)
    return [round(min(index * schedule.step_size, schedule.target), 10) for index in range(1, count + 1)]


def advance(problem, method, target, index, cfg, recorder):
    before = previous = problem.remaining()
    details, stop, moves = None, None, 0
    incremental = getattr(method, "incremental", False)
    recorder.active["first_proposal_index"] = index
    while index < cfg.schedule.max_steps:
        state = problem.snapshot() if incremental and moves else None
        recorder.active["last_proposal_index"] = index
        recorder.active.update(problem.prepare(index))
        result = method.propose(problem, target, index, recorder.progress)
        index += 1
        if result is None:
            if state is not None:
                problem.restore(state)
            stop = "candidate_exhaustion"
            break
        details, moves = result, moves + 1
        remaining = problem.remaining()
        if remaining >= previous:
            stop = "no_progress"
            break
        if not incremental or problem.total - remaining >= math.ceil(target * problem.total):
            break
        previous = remaining
    else:
        stop = "max_steps"
    if details is not None and incremental:
        details = {"moves": moves, "last_move": details, "new_removed": before - problem.remaining()}
    return details, index, stop


def run_path(problem, method, cfg, recorder):
    protocol, schedule = cfg.protocol, cfg.schedule
    accepted_state = problem.snapshot()
    denominator, model_total = problem.total, problem.model_parameters()
    validation_reference = problem.losses("validation") if cfg.validation else None
    reporting_reference = problem.losses("reporting")
    dense = measure_problem(problem, cfg)

    def model_removed(remaining):
        return 100 * (denominator - remaining + problem.outside_removed()) / model_total

    def metrics():
        """Held-out classification metrics, for problems that define them."""
        return {f"heldout_{key}": value for key, value in problem.metrics("reporting").items()} if hasattr(problem, "metrics") else {}

    def cleaned(remaining):
        """Removal after function-preserving cleanup, for methods whose path does not already chase it."""
        if getattr(method, "cleanup", False) or not hasattr(problem, "cleanup_removed"):
            return {}
        return {"canonical_removed_percent": 100 * (denominator - remaining + problem.cleanup_removed()) / denominator}

    recorder.result.update(parameter_denominator=denominator, total_model_parameters=model_total,
                           selection={"enabled": cfg.validation, "rho": protocol.rho, "n_sigma": protocol.n_sigma,
                                      **(problem.split_metadata("validation") if cfg.validation else {})},
                           heldout=problem.split_metadata("reporting") | {
                               "reference_loss": float(reporting_reference.mean())})
    accepted = {"step": 0, "target_sparsity": 0., "removed_percent": 0., "frac_removed": 0.,
                "model_removed_percent": model_removed(denominator), "k_eff": problem.remaining(), **cleaned(denominator),
                "inference": dense,
                "accepted": True, "admissible": True if cfg.validation else None,
                "heldout_loss": float(reporting_reference.mean()), "heldout_damage_percent": 0.,
                "heldout_variance": float(reporting_reference.var()), **metrics(), "seconds": 0.}
    if cfg.validation:
        accepted.update(selection_loss=float(validation_reference.mean()), selection_damage_percent=0.)
    if protocol.save_model:
        recorder.checkpoint(problem, accepted)
    recorder.record(accepted)
    reason, proposal_index = "target_reached", 0
    for target in targets(schedule):
        if denominator - problem.remaining() >= math.ceil(target * denominator):
            continue
        if proposal_index >= schedule.max_steps:
            reason = "max_steps"
            break
        index = len(recorder.result["runs"])
        before = accepted_state
        with recorder.proposal(index, target, rollback=lambda: problem.restore(before)) as active:
            active["starting_removed_percent"] = 100 * (denominator - problem.remaining()) / denominator
            started = time.perf_counter()
            details, proposal_index, stop = advance(problem, method, target, proposal_index, cfg, recorder)
            if details is None:
                problem.restore(before)
                active["status"], reason = "no_candidates", stop
                break
            pruning_seconds = time.perf_counter() - started
            measured = time.perf_counter()
            validation = loss_change(problem.losses("validation"), validation_reference) if cfg.validation else None
            selection_seconds = time.perf_counter() - measured
            measured = time.perf_counter()
            reporting = (loss_change(problem.losses("reporting"), reporting_reference)
                         if protocol.reporting_every and (index + 1) % protocol.reporting_every == 0 else None)
            passed = validation is None or validation["delta"] <= (
                protocol.n_sigma * validation["se"] + protocol.rho * float(validation_reference.mean()))
            remaining = problem.remaining()
            row = {"step": index + 1, "target_sparsity": target,
                   "target_reached": denominator - remaining >= math.ceil(target * denominator),
                   "k_eff": remaining, "removed_percent": 100 * (denominator - remaining) / denominator,
                   "frac_removed": (denominator - remaining) / denominator,
                   "model_removed_percent": model_removed(remaining), **cleaned(remaining), "accepted": passed,
                   "admissible": passed if cfg.validation else None, "seconds": pruning_seconds,
                   "selection_seconds": selection_seconds, "heldout_seconds": time.perf_counter() - measured,
                   "total_seconds": time.perf_counter() - started,
                   **{key: value for key, value in details.items() if key != "layers"}}
            for prefix, statistics in (("heldout", reporting), ("selection", validation)):
                if statistics is not None:
                    row.update({f"{prefix}_{key}": value for key, value in statistics.items()})
            if reporting is not None:
                row.update(metrics())
            row["inference"] = measure_problem(problem, cfg)
            if protocol.save_model and reporting is not None:
                recorder.checkpoint(problem, row)
            active.update(status="complete", **row)
            recorder.record(row)
            print(f"{recorder.result['method']} step {index + 1}: {row['removed_percent']:.3f}% removed", flush=True)
            if not passed:
                problem.restore(before)
                active["rolled_back"], reason = True, "loss_limit"
                break
            accepted, accepted_state = row, problem.snapshot()
            if stop:
                reason = stop
                break
    if reason == "target_reached" and denominator - problem.remaining() < math.ceil(schedule.target * denominator):
        reason = "max_steps" if proposal_index >= schedule.max_steps else "target_not_reached"
    if "heldout_loss" not in accepted:
        reporting = loss_change(problem.losses("reporting"), reporting_reference)
        accepted.update({f"heldout_{key}": value for key, value in reporting.items()})
        recorder.run.push_log({"heldout_loss": reporting["loss"],
                               "heldout_damage_percent": reporting["damage_percent"]}, step=accepted["step"])
    if protocol.save_model:
        if "model_artifact" not in accepted:
            recorder.checkpoint(problem, accepted)
        recorder.result["model_artifact"] = accepted["model_artifact"]
    recorder.result["inference"] = {"dense": dense, "endpoint": accepted["inference"]}
    return recorder.finish(reason, accepted)
