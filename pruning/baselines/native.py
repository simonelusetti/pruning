"""Pinned authors' programs with native evaluation or shared validation of one target."""
from __future__ import annotations

import ast
import gzip
import json
import math
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from pruning.baselines.specs import DATA_SOURCES, SPECS
from pruning.models.opt import language_splits
from pruning.paths import BASELINE_CACHE, BASELINE_VENDOR, CHECKPOINTS, MODEL_CACHE, ROOT
from pruning.engine import targets
from pruning.evaluation import loss_change
from pruning.results import Recorder

COMPAT = Path(__file__).resolve().parent / "compat"
EVALUATE = Path(__file__).resolve().parent / "native_eval.py"
NUMBER = r"([0-9.eE+-]+|nan|inf)"
# The programs' own perplexity reports, kept as a cross-check on our evaluation of their outputs.
REPORTED = {"sparsegpt": "Perplexity: " + NUMBER,
            "wanda": "wikitext perplexity " + NUMBER,
            "flap": "ppl on wikitext " + NUMBER, "slicegpt": "After rotating and slicing " + NUMBER,
            "llm_pruner": r"PPL after pruning: \{'wikitext2': " + NUMBER}


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          check=True, text=True, capture_output=True).stdout.strip()


def package_versions(python: str):
    code = ("import importlib.metadata as m,json; out={}\n"
            "for x in ['torch','transformers','datasets','accelerate','sentencepiece','safetensors','torchvision','nngeometry']:\n"
            " try: out[x]=m.version(x)\n except m.PackageNotFoundError: out[x]=None\n"
            "print(json.dumps(out))")
    try:
        return json.loads(subprocess.run([python, "-c", code], check=True, text=True, capture_output=True).stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def version_mismatches(program: str, versions):
    if versions is None:
        return ["could not inspect packages"]
    return [f"{name}={versions.get(name)!r} (expected {expected})"
            for name, expected in SPECS[program]["versions"].items()
            if versions.get(name) is None or not versions[name].startswith(expected)]


def build_command(program, python, repo, model, target, seed, output, *, save_model=True) -> list[str]:
    spec = SPECS[program]
    script, nsamples = str(repo / spec["script"]), str(spec["nsamples"])
    if program == "sparsegpt":
        return [python, script, model, "c4", "--seed", str(seed), "--nsamples", nsamples,
                "--sparsity", str(target), "--percdamp", "0.01", "--blocksize", "128"] + (
                    ["--save", str(output)] if save_model else [])
    if program == "wanda":
        return [python, script, "--model", model, "--seed", str(seed), "--nsamples", nsamples,
                "--sparsity_ratio", str(target), "--sparsity_type", "unstructured", "--prune_method", "wanda",
                "--cache_dir", str(MODEL_CACHE), "--save", str(output.parent / "metrics")] + (
                    ["--save_model", str(output)] if save_model else [])
    if program == "slicegpt":
        return [python, script, "--model", model, "--cal-dataset", spec["dataset"], "--cal-nsamples", nsamples,
                "--cal-max-seqlen", str(spec["seqlen"]), "--seed", str(seed), "--sparsity", str(target),
                "--device", "cuda:0", "--cal-batch-size", "1", "--ppl-eval-batch-size", "1",
                "--no-wandb"] + (["--save-dir", str(output)] if save_model else [])
    if program == "llm_pruner":
        layers = ["--block_mlp_layer_start", "4", "--block_mlp_layer_end", "30",
                  "--block_attention_layer_start", "4", "--block_attention_layer_end", "30"]
        return [python, script, "--base_model", model, "--pruning_ratio", str(target), "--device", "cpu",
                "--eval_device", "cuda", "--block_wise", *layers, "--save_ckpt_log_name", str(output),
                "--pruner_type", "taylor", "--taylor", "param_first", "--seed", str(seed),
                "--num_examples", nsamples, "--max_seq_len", "128"] + (["--save_model"] if save_model else [])
    return [python, script, "--model", model, "--seed", str(seed), "--nsamples", nsamples,
            "--pruning_ratio", str(target), "--remove_heads", "-1", "--metrics", "WIFV", "--structure", "AL-AM",
            "--prune_method", "flap", "--cache_dir", str(MODEL_CACHE), "--eval"] + (
                ["--save_model", str(output)] if save_model else [])


def prepare_native(cfg, program):
    spec = SPECS[program]
    if program != "berman":
        sampling = cfg.sampling
        if (cfg.benchmark.model != spec["model"] or sampling.dataset != spec["dataset"] or
                sampling.calibration_sequences != spec["nsamples"] or sampling.context != spec["seqlen"]):
            raise ValueError(f"{cfg.benchmark.name} does not match {program}'s model and calibration")
        if not str(cfg.runtime.device).startswith("cuda"):
            raise ValueError("native language programs require runtime.device=cuda:N")
    repo = BASELINE_VENDOR / program
    head = git_head(repo)
    if head != spec["commit"]:
        raise RuntimeError(f"{program} source is {head}, expected {spec['commit']}; run bootstrap.py")
    python = str(ROOT / (cfg.runtime.python or spec["python"]))
    versions = package_versions(python)
    mismatches = version_mismatches(program, versions)
    if mismatches and not cfg.branch.options.get("allow_version_mismatch", False):
        raise RuntimeError("native environment mismatch: " + "; ".join(mismatches))
    paths = [str(COMPAT), str(repo / "src" if program == "slicegpt" else repo), str(ROOT)]
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(cfg.runtime.threads),
               CUDA_VISIBLE_DEVICES=(str(cfg.runtime.device).partition(":")[2] or "0")
               if str(cfg.runtime.device).startswith("cuda") else "",
               HF_HOME=str(BASELINE_CACHE), HF_DATASETS_CACHE=str(BASELINE_CACHE / "datasets"),
               TRANSFORMERS_CACHE=str(MODEL_CACHE), HUGGINGFACE_HUB_CACHE=str(MODEL_CACHE),
               PRUNING_NATIVE_DATA_SOURCES=json.dumps(DATA_SOURCES),
               PYTHONPATH=os.pathsep.join([*paths, *filter(None, [os.environ.get("PYTHONPATH")])]))
    if cfg.get("profiling", {}).get("enabled", False):
        env["PRUNING_INFERENCE"] = json.dumps({key: OmegaConf.to_container(cfg[key], resolve=True)
                                               for key in ("compaction", "profiling")})
    else:
        env.pop("PRUNING_INFERENCE", None)
    metadata = {"source_commit": head, "package_versions": versions, "version_mismatches": mismatches,
                "paper": spec["paper"], "model": spec["model"], "paper_model": spec.get("paper_model", spec["model"]),
                "calibration": {key: spec[key] for key in ("dataset", "nsamples", "seqlen") if key in spec}}
    if program != "berman":
        metadata.update(data_sources=DATA_SOURCES,
                        dataset_compat_sha256=hashlib.sha256((COMPAT / "sitecustomize.py").read_bytes()).hexdigest())
    return repo, python, env, metadata


def run_and_tee(command, cwd, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        return process.wait()


class NativeProblem:
    """The state is the latest scored output; restoring a state needs no model in this process."""

    def __init__(self, cfg, run):
        self.cfg, self.program = cfg, cfg.branch.options.program
        spec = SPECS[self.program]
        self.repo, self.python, self.env, metadata = prepare_native(cfg, self.program)
        tokenizer = AutoTokenizer.from_pretrained(spec["model"], cache_dir=MODEL_CACHE,
                                                  use_fast=cfg.benchmark.get("tokenizer_fast", False))
        positions = AutoConfig.from_pretrained(spec["model"], cache_dir=MODEL_CACHE).max_position_embeddings
        self.splits, self.split_info = language_splits(cfg, tokenizer, positions)
        self.work = run.path / "native"
        self.work.mkdir(exist_ok=True)
        torch.save({name: torch.cat(values) for name, values in self.splits.items() if values}, self.work / "tokens.pt")
        self.metadata = {**metadata,
                         "model_dtype": cfg.benchmark.dtype,
                         "parameter_accounting": "nonzero decoder-layer coefficients, norms excluded",
                         "calibration": {"dataset": spec["dataset"], "nsamples": spec["nsamples"], "seqlen": spec["seqlen"]}}
        self.dense = self.state = self.evaluate("dense", None, None, self.work / "dense.json")
        self.total = self.dense["pool_nonzero"]
        self.extra = {}

    def evaluate(self, kind, path, target, output, point=0):
        command = [self.python, str(EVALUATE), "--kind", kind, "--model", SPECS[self.program]["model"],
                   "--tokens", str(self.work / "tokens.pt"), "--cache", str(MODEL_CACHE),
                   "--dtype", self.cfg.benchmark.dtype, "--output", str(output),
                   "--batch-size", str(self.cfg.sampling.evaluation_batch_size)]
        command += ["--path", str(path), "--target", str(target)] if path is not None else []
        env = self.env.copy()
        if self.cfg.protocol.save_model:
            env.update(PRUNING_CHECKPOINT_DIR=str(self.work.parent / "checkpoints"),
                       PRUNING_CHECKPOINT_POINT=str(point))
        subprocess.run(command, cwd=self.repo, env=env, check=True)
        state = json.loads(output.read_text())
        state["losses"] = {name: torch.tensor(values, dtype=torch.float64) for name, values in state["losses"].items()}
        return state

    def snapshot(self):
        return self.state

    def restore(self, state):
        self.state = state

    def remaining(self):
        return self.state["pool_nonzero"]

    def outside_removed(self):
        return ((self.dense["model_nonzero"] - self.dense["pool_nonzero"]) -
                (self.state["model_nonzero"] - self.state["pool_nonzero"]))

    def model_parameters(self):
        return self.dense["model_parameters"]

    def inference(self):
        return self.state.get("inference", {"status": "disabled"})

    def losses(self, split):
        return self.state["losses"][split]

    def split_metadata(self, split):
        return dict(self.split_info[split])

    def prepare(self, index):
        return {}


class NativeMethod:
    def __init__(self, problem):
        self.problem = problem

    def propose(self, problem, target, index, progress):
        step = problem.work / f"step_{index + 1}"
        output = step / "model"
        command = build_command(problem.program, problem.python, problem.repo, SPECS[problem.program]["model"],
                                target, problem.cfg.benchmark.seed, output)
        if run_and_tee(command, problem.repo, problem.env, step / "stdout.log"):
            raise RuntimeError(f"{problem.program} exited with an error at target {target}; see {step / 'stdout.log'}")
        problem.state = problem.evaluate(problem.program, output, target, step / "scores.json", index + 1)
        shutil.rmtree(output)
        reported = re.findall(REPORTED[problem.program], (step / "stdout.log").read_text(encoding="utf-8"))
        return {"native_reported_ppl": float(reported[-1])} if reported else {}


def perplexities(program, text):
    if program == "sparsegpt":
        found = re.findall(r"(?ms)^(wikitext2|ptb|c4)\s*$.*?^Perplexity:\s*" + NUMBER, text)
        result = {dataset: float(value) for dataset, value in found}
        expected = {"wikitext2", "ptb", "c4"}
    elif program == "llm_pruner":
        found = re.findall(r"PPL after pruning:\s*(\{[^\n]+\})", text)
        result = ast.literal_eval(found[-1]) if found else {}
        expected = {"wikitext2", "ptb"}
    else:
        found = re.findall(REPORTED[program], text)
        result = {"wikitext2": float(found[-1])} if found else {}
        expected = {"wikitext2"}
    if result.keys() != expected or any(not math.isfinite(value) or value <= 0 for value in result.values()):
        raise RuntimeError(f"Missing or invalid native {program} perplexities: {result}")
    return result


def berman_command(cfg, repo, python, output):
    config = OmegaConf.load(repo / "configs/nn_mnist.yaml")
    checkpoint = CHECKPOINTS / "berman/simplenn_mnist_official.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    data = BASELINE_CACHE / "berman"
    # The authors' loader and torchvision each append a MNIST directory.
    raw = data / "MNIST/MNIST/raw"
    raw.mkdir(parents=True, exist_ok=True)
    for compressed in (data / "mnist").glob("*.gz"):
        destination = raw / compressed.stem
        if not destination.exists():
            with gzip.open(compressed, "rb") as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    config.paths.pretrained_model_path = str(checkpoint)
    config.paths.dataset_path = str(data)
    config.paths.results_dir = str(output)
    config.pruning.pruning_scheme = cfg.branch.options.scheme
    config.pruning.sweep.end = targets(cfg.schedule)[-1]
    config.pruning.sweep.step = (cfg.schedule.step_size if cfg.schedule.mode == "progressive" else
                                 cfg.schedule.target or 1.)
    config.training.num_workers = 0
    config.plots.save_plots = False
    config_path = output.parent / "config.yaml"
    OmegaConf.save(config, config_path)
    from pruning.models.mnist import test_splits
    indices = output.parent / "reporting_indices.json"
    indices.write_text(json.dumps(test_splits(cfg, 10_000)["reporting"].tolist()))
    command = [python, str(ROOT / "pruning/baselines/berman_loss.py"), str(config_path), str(indices),
               str(output.parent / "reporting_losses.json")]
    return command, hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def weight_share(model):
    """Share of all parameters held by decoder-layer linear weights, what weight-sparsity programs prune."""
    config = AutoConfig.from_pretrained(model, cache_dir=MODEL_CACHE)
    with torch.device("meta"):
        network = AutoModelForCausalLM.from_config(config)
    layers = network.model.decoder.layers if config.model_type == "opt" else network.model.layers
    pruned = sum(module.weight.numel() for layer in layers for module in layer.modules() if isinstance(module, torch.nn.Linear))
    return pruned / sum(parameter.numel() for parameter in network.parameters())


def total_removed(program, model, target, text):
    """Share of all model parameters an authors' program removed, from its target or its own log."""
    if program in {"sparsegpt", "wanda"}:
        return target * weight_share(model)
    if program == "llm_pruner":
        before, after = map(int, re.findall(r"#Param before: (\d+), #Param after: (\d+)", text)[-1])
        return 1 - after / before
    if program == "slicegpt":
        return float(re.findall(r"sliced fraction (-?[\d.]+)", text)[-1])
    remaining = [float(value) for value in re.findall(r"layer \d+ sparsity ([\d.]+)", text)]
    return (1 - sum(remaining) / len(remaining)) * weight_share(model)


def perplexity_row(target, perplexity, removed):
    """One curve point from an authors' program: its WikiText2 log-perplexity is our held-out loss, placed at the share
    of all model parameters it removed."""
    return {"step": int(target > 0), "target_sparsity": target, "removed_percent": 100 * target,
            "model_removed_percent": 100 * removed, "accepted": True,
            "heldout_loss": math.log(perplexity["wikitext2"]), **{f"perplexity_{key}": value for key, value in perplexity.items()}}


def berman_curve(result, losses):
    """Our held-out loss rows from the authors' sweep: evaluation 0 is their dense baseline, then one per ratio."""
    reference, rows = torch.tensor(losses[0]), []
    for step, (ratio, values) in enumerate(zip(result["results"]["pruning_ratio"], losses[1:])):
        row = {"step": step, "target_sparsity": ratio, "removed_percent": 100 * ratio, "model_removed_percent": 100 * ratio,
               "accepted": True,
               **{f"heldout_{key}": value for key, value in loss_change(torch.tensor(values), reference).items()},
               **{f"heldout_{key}": values_[step] for key, values_ in result["results"].items() if key != "pruning_ratio"}}
        rows.append(row)
    return rows


def run_paper(cfg, run):
    program = cfg.branch.options.program
    if program == "berman" and (cfg.benchmark.name != "berman" or cfg.branch.options.scheme not in SPECS[program]["schemes"]):
        raise ValueError("Native Berman requires benchmark=berman and one valid options.scheme")
    repo, python, env, metadata = prepare_native(cfg, program)
    spec = SPECS[program]
    seed = spec["seed"] if cfg.protocol.seed is None else cfg.protocol.seed
    env.update(FDIST_SEED=str(seed), FDIST_WORKERS="1")
    recorder = Recorder(run, {**metadata, "benchmark": cfg.benchmark.name, "method": program,
                             "label": f"native_{program} · paper", "device": cfg.runtime.device,
                             "schedule": OmegaConf.to_container(cfg.schedule, resolve=True), "validation": False,
                             "compaction": OmegaConf.to_container(cfg.compaction, resolve=True),
                             "profiling": OmegaConf.to_container(cfg.profiling, resolve=True),
                             "protocol": {"mode": "paper", "seed": seed, "save_model": cfg.protocol.save_model,
                                          "reference": spec["reference"],
                                          "evaluation": spec["evaluation"]}, "recovery": spec.get("recovery", "none")})
    directory = run.path / "native"
    directory.mkdir()
    if cfg.protocol.save_model:
        env.update(PRUNING_CHECKPOINT_DIR=str(run.path / "checkpoints"),
                   PRUNING_CHECKPOINT_TARGET=str(cfg.schedule.target))
    with recorder.proposal(0, cfg.schedule.target) as record:
        if program == "berman":
            command, checksum = berman_command(cfg, repo, python, directory / "results")
            recorder.result["checkpoint_sha256"] = checksum
            record["scheme"] = cfg.branch.options.scheme
        else:
            command = build_command(program, python, repo, spec["model"], cfg.schedule.target, seed,
                                    directory / "model", save_model=False)
            if "PRUNING_INFERENCE" in env:
                from pruning.data import wikitext_test_tokens
                tokenizer = AutoTokenizer.from_pretrained(spec["model"], cache_dir=MODEL_CACHE,
                                                          use_fast=cfg.benchmark.get("tokenizer_fast", False))
                context, batch = cfg.sampling.heldout_context, cfg.profiling.batch_size
                ids = wikitext_test_tokens(tokenizer, context * batch).reshape(batch, context)
                tokens = directory / "inference_inputs.pt"
                torch.save(ids, tokens)
                env.update(PRUNING_INFERENCE_INPUT=str(tokens),
                           PRUNING_INFERENCE_OUTPUT=str(directory / "inference.json"),
                           PRUNING_REFERENCE_MODEL=spec["model"],
                           PRUNING_REFERENCE_OUTPUT=str(directory / "bare_inference.json"))
            if "PRUNING_INFERENCE" in env or cfg.protocol.save_model:
                command = [command[0], str(Path(__file__).with_name("native_profile.py")), program, *command[1:]]
        record.update(command=command, stdout=str(directory / "stdout.log"))
        recorder.write()
        if run_and_tee(command, repo, env, directory / "stdout.log"):
            raise RuntimeError(f"{program} failed; see {directory / 'stdout.log'}")
        if program == "berman":
            files = list((directory / "results").rglob(f"{record['scheme']}_results.json"))
            if len(files) != 1:
                raise RuntimeError(f"Expected one native Berman result, found {len(files)}")
            record.update(native_result=str(files[0]), metrics=json.loads(files[0].read_text()))
            metrics = {f"auc_{key}": value for key, value in record["metrics"]["auc"].items()}
            profile_path = directory / "reporting_inference.json"
            profiles = json.loads(profile_path.read_text()) if profile_path.exists() else None
            for row in berman_curve(record["metrics"], json.loads((directory / "reporting_losses.json").read_text())):
                if profiles is not None:
                    row["inference"] = profiles[row["step"]]
                if cfg.protocol.save_model:
                    row["model_artifact"] = f"checkpoints/point_{row['step'] + 1:06d}.pt"
                recorder.record(row)
        else:
            record["perplexity"] = perplexities(program, (directory / "stdout.log").read_text())
            metrics = {f"ppl_{dataset}": value for dataset, value in record["perplexity"].items()}
            text = (directory / "stdout.log").read_text()
            row = perplexity_row(cfg.schedule.target, record["perplexity"],
                                 total_removed(program, spec["model"], cfg.schedule.target, text))
            if (directory / "inference.json").exists():
                row["inference"] = json.loads((directory / "inference.json").read_text())
            if (directory / "bare_inference.json").exists():
                recorder.result["bare_inference"] = json.loads((directory / "bare_inference.json").read_text())
            if cfg.protocol.save_model:
                row["model_artifact"] = "checkpoints/point_000001.pt"
            recorder.record(row)
        run.push_log(metrics, step=0)
        record["status"] = "complete"
    if cfg.protocol.save_model:
        recorder.result["model_artifact"] = recorder.result["curve"][-1]["model_artifact"]
    recorder.finish("max_steps" if targets(cfg.schedule)[-1] < cfg.schedule.target else "target_reached")
    return metrics
