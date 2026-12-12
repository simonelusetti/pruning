"""Pinned authors' programs with their native evaluation."""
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

from pruning.baselines.specs import DATA_SOURCES, SPECS, native_spec
from pruning.models.language import decoder_layers
from pruning.paths import BASELINE_CACHE, BASELINE_VENDOR, CHECKPOINTS, MODEL_CACHE, ROOT
from pruning.runner import targets
from pruning.evaluation import loss_change
from pruning.results import Recorder

COMPAT = ROOT / "pruning" / "compat" / "native"
NUMBER = r"([0-9.eE+-]+|nan|inf)"
# Patterns for the authors' native perplexity reports.
REPORTED = {"sparsegpt": "Perplexity: " + NUMBER,
            "wanda": "wikitext perplexity " + NUMBER,
            "flap": "ppl on wikitext " + NUMBER, "slicegpt": "After rotating and slicing " + NUMBER,
            "llm_pruner": r"PPL after pruning: \{'wikitext2': " + NUMBER}


def package_versions(python: str):
    code = ("import importlib.metadata as m,json; out={}\n"
            "for x in ['torch','transformers','datasets','accelerate','sentencepiece','safetensors','torchvision','nngeometry','numpy','numba','scikit-learn']:\n"
            " try: out[x]=m.version(x)\n except m.PackageNotFoundError: out[x]=None\n"
            "print(json.dumps(out))")
    # Forge exports its sys.path; another Python version cannot use those standard-library paths.
    try:
        return json.loads(subprocess.run([python, "-c", code], check=True, text=True, capture_output=True,
                                         env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"}).stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def version_mismatches(program: str, versions):
    if versions is None:
        return ["could not inspect packages"]
    return [f"{name}={versions.get(name)!r} (expected {expected})"
            for name, expected in SPECS[program]["versions"].items()
            if versions.get(name) is None or not versions[name].startswith(expected)]


def program_spec(cfg, program):
    spec = native_spec(program, cfg.benchmark.name)
    if cfg.protocol.get('mode') == 'shared':
        if program not in {'sparsegpt', 'wanda', 'slicegpt', 'flap', 'surgeon'}:
            raise ValueError(f'The shared language protocol has no adapter for {program}; its native preset remains available')
        spec = {**spec, 'paper_model': spec.get('paper_model', spec['model']),
                'model': cfg.benchmark.model, 'dataset': cfg.sampling.dataset,
                'nsamples': cfg.sampling.calibration_sequences, 'seqlen': cfg.sampling.context,
                'seed': cfg.sampling.seed,
                'evaluation': {'datasets': ['wikitext2_test'], 'context': cfg.sampling.heldout_context}}
        if program == 'sparsegpt':
            spec['script'] = 'llama.py' if cfg.benchmark.family == 'llama' else 'opt.py'
        elif program == 'wanda':
            spec['script'] = 'main.py' if cfg.benchmark.family == 'llama' else 'main_opt.py'
    return spec


def build_command(program, python, repo, model, target, seed, output, options=None, spec=None) -> list[str]:
    spec = spec or SPECS[program]
    options = options or {}
    script, nsamples = str(repo / spec["script"]), str(spec["nsamples"])
    if program == "osscar":
        return [python, script, model, "c4", str(target), "--algo", "OSSCAR_prune", "--seed", str(seed),
                "--nsamples", nsamples, "--testnsamples", "256", "--update_iter", "10", "--update_iter2", "2",
                "--lambda2", "0.01", "--fullseq", "--model_path", str(MODEL_CACHE),
                "--data_path", str(BASELINE_CACHE / "osscar"), "--results_path", str(output.parent / "results"),
                *(["--local_out", "--local_fc"] if options.get("local_search", False) else [])]
    if program == "chita":
        return [python, script, "--arch", "mlpnet", "--dset", "mnist", "--num_workers", "0",
                "--test_batch_size", "500", "--fisher_subsample_size", nsamples, "--fisher_mini_bsz", "1",
                "--num_stages", str(options["num_stages"]), "--num_iterations", str(options["num_iterations"]),
                "--l2", str(options["l2"]), "--first_order_term", str(options["first_order_term"]),
                "--base_level", str(options["base_level"]), "--sparsity_schedule", options["sparsity_schedule"],
                "--sparsity", str(target), "--seed", str(seed), "--algo", "Active_IHTCDLS", "--block_size", "-1"]
    if program == 'cbs':
        return [python, str(ROOT / 'pruning/baselines/cbs.py'), str(repo), str(target), str(seed),
                json.dumps(dict(options))]
    if program == 'surgeon':
        return [python, script, '--model_str', model, '--seed', str(seed), '--nsamples', nsamples,
            '--train_lang', spec['dataset'], '--eval_langs', 'wikitext2', 'c4', '--sparsity', str(target),
                '--curvature', 'kfac', '--structures', 'row', 'column', '--use_iad',
                '--shots', str(options['shots'] if target else 0), '--curvature_dev', 'cpu',
                '--log_root', str(output.parent / 'author')]
    if program == "sparsegpt":
        return [python, script, model, "c4", "--seed", str(seed), "--nsamples", nsamples,
                "--sparsity", str(target), "--percdamp", "0.01", "--blocksize", "128"]
    if program == "wanda":
        return [python, script, "--model", model, "--seed", str(seed), "--nsamples", nsamples,
                "--sparsity_ratio", str(target), "--sparsity_type", "unstructured", "--prune_method", "wanda",
                "--cache_dir", str(MODEL_CACHE), "--save", str(output.parent / "metrics")]
    if program == "slicegpt":
        return [python, script, "--model", model, "--cal-dataset", spec["dataset"], "--cal-nsamples", nsamples,
                "--cal-max-seqlen", str(spec["seqlen"]), "--seed", str(seed), "--sparsity", str(target),
                "--device", "cuda:0", "--cal-batch-size", "1", "--ppl-eval-batch-size", "1",
                "--no-wandb"]
    if program == "llm_pruner":
        layers = ["--block_mlp_layer_start", "4", "--block_mlp_layer_end", "30",
                  "--block_attention_layer_start", "4", "--block_attention_layer_end", "30"]
        return [python, script, "--base_model", model, "--pruning_ratio", str(target), "--device", "cpu",
                "--eval_device", "cuda", "--block_wise", *layers, "--save_ckpt_log_name", str(output),
                "--pruner_type", "taylor", "--taylor", "param_first", "--seed", str(seed),
                "--num_examples", nsamples, "--max_seq_len", "128"]
    return [python, script, "--model", model, "--seed", str(seed), "--nsamples", nsamples,
            "--pruning_ratio", str(target), "--remove_heads", "-1", "--metrics", "WIFV", "--structure", "AL-AM",
            "--prune_method", "flap", "--cache_dir", str(MODEL_CACHE), "--eval"]


def prepare_native(cfg, program):
    spec = program_spec(cfg, program)
    if program == 'cbs' and cfg.benchmark.name != 'berman':
        raise ValueError('Native CBS-S requires benchmark=berman')
    if program == "chita":
        options = cfg.branch.options
        if cfg.benchmark.name not in {"mnist_chita", "berman"}:
            raise ValueError("Native CHITA requires benchmark=mnist_chita or benchmark=berman")
        if cfg.benchmark.name == 'mnist_chita' and (list(cfg.benchmark.hidden_sizes) != [40, 20] or
                cfg.benchmark.bias or ROOT / cfg.benchmark.checkpoint != BASELINE_VENDOR / program / spec['checkpoint']):
            raise ValueError("Native benchmark=mnist_chita requires the authors' MLPNet checkpoint")
        if str(cfg.runtime.device) != "cpu" and not str(cfg.runtime.device).startswith("cuda"):
            raise ValueError("Native CHITA requires runtime.device=cpu|cuda:N")
        if (not isinstance(options.num_stages, int) or options.num_stages < 1 or
                not isinstance(options.num_iterations, int) or options.num_iterations < 1 or
                not math.isfinite(options.l2) or options.l2 <= 0 or
                not isinstance(options.first_order_term, bool) or
                options.sparsity_schedule not in {"exp", "linear", "const"} or
                not 0 <= options.base_level <= 1 or
                options.num_stages > 1 and options.base_level > cfg.schedule.target or cfg.schedule.target == 0):
            raise ValueError("CHITA needs positive stages, iterations, ridge and target; base_level <= target; "
                             "schedule=exp|linear|const. Its dense reference is recorded automatically.")
    elif program not in {"berman", "cbs"}:
        sampling = cfg.sampling
        if (cfg.benchmark.model != spec["model"] or sampling.dataset != spec["dataset"] or
                sampling.calibration_sequences != spec["nsamples"] or sampling.context != spec["seqlen"]):
            raise ValueError(f"{cfg.benchmark.name} does not match {program}'s model and calibration")
        if not str(cfg.runtime.device).startswith("cuda"):
            raise ValueError("native language programs require runtime.device=cuda:N")
    repo = BASELINE_VENDOR / program
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          check=True, text=True, capture_output=True).stdout.strip()
    if head != spec["commit"]:
        raise RuntimeError(f"{program} source is {head}, expected {spec['commit']}; run bootstrap.py")
    python = str(ROOT / (cfg.runtime.python or spec["python"]))
    versions = package_versions(python)
    mismatches = version_mismatches(program, versions)
    if mismatches and not cfg.branch.options.get("allow_version_mismatch", False):
        raise RuntimeError("native environment mismatch: " + "; ".join(mismatches))
    paths = [str(repo / "src" if program == "slicegpt" else repo), str(ROOT)]
    if program not in {"chita", "cbs"}:
        paths.insert(0, str(COMPAT))
    env = os.environ.copy()
    if 'HF_TOKEN' in env:
        # Older pinned Hub clients use the previous token environment name.
        env.setdefault('HUGGING_FACE_HUB_TOKEN', env['HF_TOKEN'])
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    ordinal = int(str(cfg.runtime.device).partition(":")[2] or "0") if str(cfg.runtime.device).startswith("cuda") else -1
    env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(cfg.runtime.threads),
               CUDA_VISIBLE_DEVICES=(visible[ordinal] if visible else str(ordinal)) if ordinal >= 0 else "",
               HF_HOME=str(BASELINE_CACHE), HF_DATASETS_CACHE=str(BASELINE_CACHE / "datasets"),
               TRANSFORMERS_CACHE=str(MODEL_CACHE), HUGGINGFACE_HUB_CACHE=str(MODEL_CACHE),
               PRUNING_NATIVE_DATA_SOURCES=json.dumps(DATA_SOURCES), PRUNING_NATIVE_PROGRAM=program, PRUNING_NATIVE_BENCHMARK=cfg.benchmark.name,
               PRUNING_NATIVE_DEVICE="cuda:0" if str(cfg.runtime.device).startswith("cuda") else "cpu",
               PYTHONPATH=os.pathsep.join(paths))
    if cfg.get("profiling", {}).get("enabled", False):
        env["PRUNING_INFERENCE"] = json.dumps({"profiling": OmegaConf.to_container(cfg.profiling, resolve=True)})
    else:
        env.pop("PRUNING_INFERENCE", None)
    metadata = {"source_commit": head, "package_versions": versions, "version_mismatches": mismatches,
                "paper": spec["paper"], "model": spec["model"], "paper_model": spec.get("paper_model", spec["model"]),
                "calibration": {key: spec[key] for key in ("dataset", "nsamples", "seqlen") if key in spec}}
    if program == "chita":
        metadata["checkpoint_sha256"] = hashlib.sha256(((ROOT if cfg.benchmark.name == 'berman' else repo) / spec["checkpoint"]).read_bytes()).hexdigest()
    elif program == 'cbs':
        metadata['native_adapter'] = 'cbs-s-v1'
        metadata['checkpoint_sha256'] = hashlib.sha256((CHECKPOINTS / 'berman/simplenn_mnist_official.pt').read_bytes()).hexdigest()
    elif program not in {"berman", "cbs"}:
        metadata.update(data_sources=DATA_SOURCES,
                        dataset_compat_sha256=hashlib.sha256((COMPAT / "sitecustomize.py").read_bytes()).hexdigest())
    if program == "osscar":
        if not isinstance(cfg.branch.options.local_search, bool):
            raise ValueError("OSSCAR local_search must be true or false")
        data = BASELINE_CACHE / "osscar"
        required = ("wikitext/wiki-train", "wikitext/wiki-test", "ptbtrain.json", "ptbval.json", "c4/c4-val")
        missing = [name for name in required if not (data / name).exists()]
        if missing:
            raise FileNotFoundError(f"Missing OSSCAR's official cached inputs under {data}: {missing}; "
                                    "see pruning/baselines/README.md")
        metadata["calibration"]["split"] = spec["calibration_split"]
        metadata["data_sources"] = {"authors_archive": spec["data_url"]}
        metadata["native_data_path"] = str(data)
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


def perplexities(program, text):
    if program == "sparsegpt":
        found = re.findall(r"(?ms)^(wikitext2|ptb|c4)\s*$.*?^Perplexity:\s*" + NUMBER, text)
        result = {dataset: float(value) for dataset, value in found}
        expected = {"wikitext2", "ptb", "c4"}
    elif program == 'surgeon':
        found = re.findall(r'PRUNING_WIKITEXT_PPL\s*' + NUMBER, text)
        result = {'wikitext2': float(found[-1])} if found else {}
        expected = {'wikitext2'}
    elif program in {"llm_pruner", "osscar"}:
        prefix = "PPL after pruning:" if program == "llm_pruner" else "Results:"
        found = re.findall(re.escape(prefix) + r"\s*(\{[^\n]+\})", text)
        result = ast.literal_eval(found[-1]) if found else {}
        expected = {"wikitext2", "ptb", "c4"} if program == "osscar" else {"wikitext2", "ptb"}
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
    config.pruning.sweep.step = (cfg.schedule.step_size if cfg.schedule.mode == "multi_step" else
                                 cfg.schedule.target or 1.)
    config.training.num_workers = 0
    config.plots.save_plots = False
    config_path = output.parent / "config.yaml"
    OmegaConf.save(config, config_path)
    from pruning.models.mnist import test_splits
    indices = output.parent / "reporting_indices.json"
    indices.write_text(json.dumps(test_splits(cfg.benchmark, 10_000)["reporting"].tolist()))
    command = [python, str(ROOT / "pruning/baselines/berman_loss.py"), str(config_path), str(indices),
               str(output.parent / "reporting_losses.json")]
    return command, hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def weight_share(model):
    """Share of all parameters held by decoder-layer linear weights, what weight-sparsity programs prune."""
    config = AutoConfig.from_pretrained(model, cache_dir=MODEL_CACHE)
    with torch.device("meta"):
        network = AutoModelForCausalLM.from_config(config)
    pruned = sum(module.weight.numel() for layer in decoder_layers(network)
                 for module in layer.modules() if isinstance(module, torch.nn.Linear))
    return pruned / sum(parameter.numel() for parameter in network.parameters())


def total_removed(program, model, target, text):
    """Share of all model parameters an authors' program removed, from its target or its own log."""
    if program in {"sparsegpt", "wanda"}:
        return target * weight_share(model)
    if program == 'surgeon':
        return float(re.findall(r'PRUNING_REMOVED_FRACTION ([0-9.eE+-]+)', text)[-1])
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
    tuning = cfg.protocol.get("tuning", False)
    if tuning and program != "chita":
        raise ValueError("The tuning protocol requires native CHITA")
    if program == "berman" and (cfg.benchmark.name != "berman" or cfg.branch.options.scheme not in SPECS[program]["schemes"]):
        raise ValueError("Native Berman requires benchmark=berman and one valid options.scheme")
    repo, python, env, metadata = prepare_native(cfg, program)
    spec = program_spec(cfg, program)
    shared = cfg.protocol.get('mode') == 'shared'
    seed = spec["seed"] if cfg.protocol.seed is None else cfg.protocol.seed
    env.update(FDIST_SEED=str(seed), FDIST_WORKERS="1")
    label = f"native_{program} · {'shared' if shared else 'tuning' if tuning else 'paper'}"
    if program in {"osscar", "chita"}:
        label += " · " + " · ".join(f"{key.replace('_', ' ')}={value}" for key, value in cfg.branch.options.items()
                                    if key not in {"program", "allow_version_mismatch"})
    recorder = Recorder(run, {**metadata, "benchmark": cfg.benchmark.name, "method": program,
                             "label": label,
                             "protocol": {"mode": cfg.protocol.mode, "seed": seed, "save_model": cfg.protocol.save_model,
                                          "tuning": tuning,
                                          "reference": spec["reference"],
                                          "evaluation": spec["evaluation"]}, "recovery": spec.get("recovery", "none")})
    recorder.result["native_options"] = OmegaConf.to_container(cfg.branch.options, resolve=True)
    directory = run.path / "native"
    directory.mkdir()
    env.update(PRUNING_NATIVE_OUTPUT=str(directory), PRUNING_CHECKPOINT_TARGET=str(cfg.schedule.target),
               PRUNING_REFERENCE_MODEL=spec['model'])
    if shared:
        from pruning.baselines.shared import prepare
        env['PRUNING_SHARED'] = json.dumps(prepare(cfg, directory))
    if program in {"chita", "cbs"}:
        from pruning.models.mnist import test_splits
        splits = test_splits(cfg.benchmark, 10_000)
        indices = directory / "reporting_indices.json"
        reporting = splits["reporting"].tolist()
        indices.write_text(json.dumps(reporting))
        env["PRUNING_REPORTING_INDICES"] = str(indices)
        recorder.result["reporting"] = {"dataset": "MNIST", "count": len(reporting),
                                        "split_seed": cfg.benchmark.validation_split_seed}
        if tuning:
            validation = splits["validation"].tolist()
            if not validation or set(validation) & set(reporting):
                raise ValueError("CHITA tuning needs a nonempty validation split disjoint from reporting")
            indices = directory / "validation_indices.json"
            indices.write_text(json.dumps(validation))
            env["PRUNING_VALIDATION_INDICES"] = str(indices)
            recorder.result["tuning_selection"] = {"metric": "validation_loss", "direction": "min",
                                                   "count": len(validation),
                                                   "split_seed": cfg.benchmark.validation_split_seed}
    if not shared and (program == 'surgeon' or program == 'osscar' and cfg.benchmark.name == 'opt_osscar125m'):
        from pruning.data import calibration_tokens
        tokenizer = AutoTokenizer.from_pretrained(spec['model'], cache_dir=MODEL_CACHE, use_fast=False)
        samples = calibration_tokens(tokenizer, 'c4', spec['nsamples'], spec['seqlen'], seed)
        path = directory / 'calibration.pt'
        torch.save(samples, path)
        env['PRUNING_CALIBRATION_INPUT'] = str(path)
        recorder.result['calibration']['input_sha256'] = hashlib.sha256(torch.cat(samples).numpy().tobytes()).hexdigest()
    if cfg.protocol.save_model:
        env["PRUNING_CHECKPOINT_DIR"] = str(run.path / "checkpoints")
    with recorder.step(0, cfg.schedule.target) as record:
        if program == "berman":
            command, checksum = berman_command(cfg, repo, python, directory / "results")
            recorder.result["checkpoint_sha256"] = checksum
            record["scheme"] = cfg.branch.options.scheme
        else:
            command = build_command(program, python, repo, spec["model"], cfg.schedule.target, seed,
                                    directory / "model", cfg.branch.options, spec=spec)
            if "PRUNING_INFERENCE" in env and program not in {"chita", "cbs"}:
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
            if program != 'cbs' and ("PRUNING_INFERENCE" in env or cfg.protocol.save_model or program in {"osscar", "chita"}):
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
        elif program in {"chita", "cbs"}:
            observed = json.loads((directory / "mnist.json").read_text())
            files = list((directory / "results").rglob("data*.csv")) if program == 'chita' else []
            if program == 'chita':
                if len(files) != 1:
                    raise RuntimeError(f"Expected one native CHITA result, found {len(files)}")
                record.update(native_result=str(files[0]), metrics=json.loads(files[0].read_text()))
            for row in observed:
                recorder.record(row)
            metrics = {"loss": observed[-1]["heldout_loss"]}
            if observed[-1]["native_accuracy"] is not None:
                metrics["accuracy"] = observed[-1]["native_accuracy"]
            if tuning:
                metrics["validation_loss"] = observed[-1]["validation_loss"]
        else:
            observed = json.loads((directory / 'shared.json').read_text()) if shared else None
            record["perplexity"] = ({'wikitext2': observed['perplexity_wikitext2']} if shared else
                                    perplexities(program, (directory / "stdout.log").read_text()))
            metrics = {f"ppl_{dataset}": value for dataset, value in record["perplexity"].items()}
            text = (directory / "stdout.log").read_text()
            if shared:
                removed = observed['model_removed_percent'] / 100
                recorder.result['shared_protocol'] = {key: value for key, value in observed.items()
                                                      if key.endswith('sha256') or key == 'total_model_parameters'}
            elif program == "osscar" or program == 'slicegpt' and cfg.benchmark.name == 'opt_paper_slicegpt':
                record["removal"] = json.loads((directory / "removal.json").read_text())
                removed = record["removal"]["model_removed_fraction"]
            else:
                removed = total_removed(program, spec["model"], cfg.schedule.target, text)
            row = perplexity_row(cfg.schedule.target, record["perplexity"], removed)
            if shared:
                row['heldout_loss'] = observed['heldout_loss']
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
