from __future__ import annotations

import random
import math
import torch
from omegaconf import OmegaConf
from pruning.engine import run_path
from pruning.results import Recorder

SUPPORTED = {"mnist": {"pruning"}, "opt": {"pruning", "native"}, "llama": {"pruning", "native"}}


def label(branch, *, language=False):
    """Method name in plots, including internal-method settings."""
    if branch.name == "pruning":
        parts = [branch.candidates, branch.scope]
        if language and branch.embedding_head:
            parts += ["embedding/head"]
        parts += ["module curvature"] if branch.module_curvature else []
        if branch.candidates != "weights":
            parts += [f"{branch.moduel_damage} damage"]
        parts += [f"{branch.substeps} substeps"] if branch.get("substeps", 1) > 1 else []
        parts += ["substep curvature"] if branch.get("substep_curvature") else []
        return " · ".join(parts)
    return branch.get("label", branch.name)


def validate(cfg):
    family, method = cfg.benchmark.family, cfg.branch.name
    paper = cfg.protocol.get("mode") == "paper"
    schedule = cfg.schedule
    from pruning.compaction import BACKENDS
    if cfg.compaction.backend not in BACKENDS:
        raise ValueError(f"Unknown compaction backend {cfg.compaction.backend}; available: {tuple(BACKENDS)}")
    if (not isinstance(cfg.profiling.enabled, bool) or not isinstance(cfg.compaction.structural, bool) or
            not isinstance(cfg.profiling.batch_size, int) or cfg.profiling.batch_size < 1 or
            not isinstance(cfg.profiling.warmup, int) or cfg.profiling.warmup < 0 or
            cfg.profiling.dtype not in {"float16", "bfloat16", "float32", "float64"}):
        raise ValueError("profiling needs a positive batch_size, nonnegative warmup and floating-point dtype")
    if any(value is not None and (not math.isfinite(value) or value < 0)
           for value in (cfg.profiling.rtol, cfg.profiling.atol)):
        raise ValueError("profiling rtol/atol must be finite and nonnegative, or null for dtype defaults")
    if (schedule.mode not in {"multi_step", "single_step"} or not 0 <= schedule.target <= 1 or
            not math.isfinite(schedule.target) or not 0 < schedule.step_size <= 1 or
            not isinstance(schedule.max_steps, int) or schedule.max_steps < 1):
        raise ValueError("schedule needs mode=multi_step|single_step, target in [0,1], positive step_size and max_steps")
    if not isinstance(cfg.validation, bool):
        raise ValueError("validation must be true or false")
    if paper and (method != "native" or cfg.validation):
        raise ValueError("protocol=paper needs a native branch and validation=false; use protocol=default for validation")
    if method == "native":
        from pruning.baselines.specs import SPECS
        if schedule.mode == "multi_step" and not SPECS[cfg.branch.options.program].get("multi_step", False):
            raise ValueError("This native launcher supports a single step from dense; use schedule=single_step")
    if not paper and (family not in SUPPORTED or method not in SUPPORTED[family]):
        raise ValueError(f"unsupported benchmark/method: {cfg.benchmark.name}/{method}")
    p, s = cfg.protocol, cfg.sampling
    if p.rho < 0 or p.n_sigma < 0:
        raise ValueError("invalid validation margin")
    if p.reporting_every < 0 or s.refresh not in {"fixed", "estimate"}:
        raise ValueError("invalid reporting cadence or calibration refresh (fixed or estimate)")
    if family in {"opt", "llama"} and cfg.branch.get("estimation", {}).get("n") is not None:
        raise ValueError("language curvature uses the whole calibration sample; size it with sampling.calibration_sequences")
    if min(s.calibration_sequences, s.b_sequences) < 1 or s.b_tokens < 0:
        raise ValueError("calibration counts must be positive and B token cap nonnegative")
    if min(s.context, s.b_context, s.selection_context, s.heldout_context) < 2:
        raise ValueError("sequence contexts must contain at least two tokens")
    if s.heldout_sequences < 2 or (cfg.validation and s.selection_sequences < 2):
        raise ValueError("reporting and enabled selection checks need at least two sequences")
    if min(s.evaluation_batch_size, s.b_batch_size, s.activation_batch_size) < 1:
        raise ValueError("evaluation, activation, and B batch sizes must be positive")


def run_experiment(cfg, run):
    validate(cfg)
    if cfg.protocol.get("mode") == "paper":
        from pruning.baselines.native import run_paper
        return run_paper(cfg, run)
    torch.set_num_threads(cfg.runtime.threads)
    torch.manual_seed(cfg.benchmark.seed)
    random.seed(cfg.benchmark.seed)
    execution = (f"single-step target {100 * cfg.schedule.target:g}%" if cfg.schedule.mode == "single_step" else
                 f"multi-step {100 * cfg.schedule.step_size:g}% to {100 * cfg.schedule.target:g}%")
    branch_label = label(cfg.branch, language=cfg.benchmark.family in {"opt", "llama"})
    if cfg.branch.name == 'pruning' and cfg.branch.candidates != 'weights':
        sharing = cfg.get('sharing', {})
        branch_label += ' · sharing ' + (', '.join(f'{key} {value}' for key, value in sorted(sharing.items())) if sharing else 'off')
    metadata = {"benchmark": cfg.benchmark.name, "method": cfg.branch.name,
                "label": f"{branch_label} · {execution} · " + ("validated" if cfg.validation else "unchecked")}
    if cfg.branch.name == "native":
        from pruning.baselines.native import NativeMethod, NativeProblem
        problem = NativeProblem(cfg, run)
        recorder = Recorder(run, {**metadata, **problem.metadata})
        return run_path(problem, NativeMethod(), cfg, recorder)
    options = OmegaConf.merge(
        OmegaConf.to_container(cfg.benchmark.get("methods", {}).get(cfg.branch.name, OmegaConf.create({})), resolve=True),
        OmegaConf.to_container(cfg.branch.options, resolve=True))
    if cfg.benchmark.family in {"opt", "llama"}:
        from pruning.models.opt import OptProblem
        problem = OptProblem(cfg, options)
    else:
        from pruning.models.mnist import MnistProblem
        problem = MnistProblem(cfg)
    from pruning.methods.pruning import Pruner
    branch = OmegaConf.merge(OmegaConf.to_container(cfg.branch, resolve=True),
                             {"options": options, 'sharing': cfg.get('sharing', {})})
    method = Pruner(problem, branch)
    metadata["experiment_generation"] = "constraint-resolution-v1"
    metadata['sharing_implementation'] = 'linear-equalities-v3'
    metadata['resolution_implementation'] = 'original-coordinates-v1'
    metadata['canonicalization_implementation'] = 'shared-effects-v1'
    if method.extended:
        metadata["constraint_implementation"] = "composed-realizations-v1"
    if method.canonicalization:
        metadata["bias_bookkeeping"] = "folded-v1"
    if cfg.benchmark.family in {"opt", "llama"}:
        metadata.update(pruning_modules=list(problem.names), accounting_modules=list(problem.accounting_names))
        if problem.vocabulary:
            metadata["vocabulary_curvature"] = {"approximation": "diagonal vocabulary; sum of role factors",
                                                "blocks": list(problem.vocabulary), "cross_use_terms": False}
    return run_path(problem, method, cfg, Recorder(run, metadata))
