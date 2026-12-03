from __future__ import annotations

import random
import math
import torch
from omegaconf import OmegaConf
from pruning.engine import run_path
from pruning.results import Recorder
from pruning.configuration import canonical_config

OURS = {"joint", "joint_submodular", "singular"}
SUPPORTED = {"mnist": {"classic", "joint", "berman", "reference"} | OURS,
             "opt": {"classic", "sparsegpt", "wanda", "flap", "reference", "native"} | OURS,
             "llama": {"reference", "native"} | OURS}


def label(branch, *, language=False):
    """Method name in plots: our methods and the reference controls are named by their settings."""
    if branch.name in OURS:
        parts = [branch.name, branch.scope, branch.unit, branch.curvature]
        if language and branch.name in {"singular", "joint_submodular"} and branch.get("embedding_head", False):
            parts += ["embedding/head"]
        parts += ["module curvature"] if branch.module_curvature else []
        parts += [branch.objective] if branch.objective != "kl" else []
        parts += ["uncompensated"] if branch.compensation == "none" else []
        parts += ["labels"] if branch.damage_reference == "labels" else []
        if branch.name == "joint_submodular":
            parts += [f"{branch.moduel_damage} damage"]
        parts += [f"{branch.substeps} substeps"] if branch.get("substeps", 1) > 1 else []
        parts += ["substep curvature"] if branch.get("substep_curvature") else []
        if branch.name == "joint" and (branch.options.update_pool != branch.options.pool or branch.options.lambda_u == 0):
            parts += [f"{branch.options.update_pool} updates" + (" free" if branch.options.lambda_u == 0 else "")]
        return " · ".join(parts)
    if branch.name == "reference":
        return f"reference · {branch.options.score} · {branch.scope}"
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
            raise ValueError("This native launcher supports a single step from dense; use schedule=single_step or an internal method for multi-step pruning")
    if not paper and (family not in SUPPORTED or method not in SUPPORTED[family]):
        raise ValueError(f"unsupported benchmark/method: {cfg.benchmark.name}/{method}")
    p, s = cfg.protocol, cfg.sampling
    if p.rho < 0 or p.n_sigma < 0 or p.candidate_selection not in {"loss", "proxy"}:
        raise ValueError("invalid validation margin or candidate selection")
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
    if method == "classic" and p.candidate_selection == "loss" and s.candidate_sequences < 2:
        raise ValueError("loss-based candidate selection needs at least two sequences")
    if min(s.evaluation_batch_size, s.b_batch_size, s.activation_batch_size) < 1:
        raise ValueError("evaluation, activation, and B batch sizes must be positive")


def problem_for(cfg, options):
    if cfg.benchmark.family in {"opt", "llama"}:
        from pruning.models.opt import OptProblem
        return OptProblem(cfg, options)
    from pruning.models.mnist import MnistProblem
    return MnistProblem(cfg)


def method_for(cfg, problem, options):
    name, family = cfg.branch.name, cfg.benchmark.family
    branch = OmegaConf.merge(OmegaConf.to_container(cfg.branch, resolve=True), {"options": options})
    if name == "joint_submodular":
        from pruning.methods.joint_submodular import JointSubmodular
        return JointSubmodular(problem, branch)
    if name == "singular":
        from pruning.methods.singular import Singular
        return Singular(problem, branch)
    if name == "joint":
        from pruning.methods.joint import Joint
        return Joint(problem, branch)
    if name == "reference":
        from pruning.baselines.reference import ReferenceBaseline
        return ReferenceBaseline(problem, branch)
    if name == "berman":
        from pruning.baselines.berman import Berman
        return Berman(options)
    if name == "classic":
        from pruning.methods.classic import OptClassic, MnistClassic
        return (OptClassic if family == "opt" else MnistClassic)(options, cfg.protocol)
    from pruning.baselines.language import LanguageBaseline
    return LanguageBaseline(name, options)


def run_experiment(cfg, run):
    cfg = canonical_config(cfg)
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
    metadata = {"benchmark": cfg.benchmark.name, "method": cfg.branch.name,
                "label": f"{branch_label} · {execution} · " + ("validated" if cfg.validation else "unchecked"),
                "device": cfg.runtime.device, "branch": OmegaConf.to_container(cfg.branch, resolve=True),
                "schedule": OmegaConf.to_container(cfg.schedule, resolve=True), "validation": cfg.validation,
                "compaction": OmegaConf.to_container(cfg.compaction, resolve=True),
                "profiling": OmegaConf.to_container(cfg.profiling, resolve=True),
                "protocol": OmegaConf.to_container(cfg.protocol, resolve=True)}
    if cfg.branch.name == "native":
        from pruning.baselines.native import NativeMethod, NativeProblem
        problem = NativeProblem(cfg, run)
        recorder = Recorder(run, {**metadata, **problem.metadata})
        return run_path(problem, NativeMethod(problem), cfg, recorder)
    options = OmegaConf.merge(
        OmegaConf.to_container(cfg.benchmark.get("methods", {}).get(cfg.branch.name, OmegaConf.create({})), resolve=True),
        OmegaConf.to_container(cfg.branch.options, resolve=True))
    problem = problem_for(cfg, options)
    method = method_for(cfg, problem, options)
    if cfg.branch.name in {"singular", "joint_submodular"}:
        metadata["experiment_generation"] = "attention-constraints-v1"
    if cfg.branch.name == "joint_submodular" and method.extended:
        metadata["constraint_implementation"] = "fixed-realizations-v1"
    if cfg.branch.name in {"singular", "joint_submodular"} and method.cleanup:
        metadata["bias_bookkeeping"] = "folded-v1"
    if cfg.benchmark.family in {"opt", "llama"}:
        metadata.update(model=cfg.benchmark.model, model_dtype=cfg.benchmark.dtype,
                        sampling=OmegaConf.to_container(cfg.sampling, resolve=True),
                        pruning_modules=list(problem.names), accounting_modules=list(problem.accounting_names))
        if problem.vocabulary:
            metadata["vocabulary_curvature"] = {"approximation": "diagonal vocabulary; sum of role factors",
                                                "blocks": list(problem.vocabulary), "cross_use_terms": False}
    return run_path(problem, method, cfg, Recorder(run, metadata))
