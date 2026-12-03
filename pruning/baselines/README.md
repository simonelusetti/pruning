# Baselines

All baseline experiments enter through `train.py` and Forge using the pinned authors' programs (`native_*`). `schedule=single_step schedule.target=0.5` requests one target; native Berman also supports iterative pruning with `schedule=multi_step schedule.step_size=0.05`. `validation=true|false` controls validation independently. `protocol=paper` selects the authors' native evaluation and defaults validation off; it no longer hides a target sweep. Internal baseline re-implementations and the `reference` ranking control are retired; saved results retain their original identities and remain readable.

```bash
forge run benchmark=opt branch=native_sparsegpt protocol=paper runtime.device=cuda:0
forge run benchmark=opt_slicegpt branch=native_slicegpt protocol=paper runtime.device=cuda:0
forge run benchmark=berman branch=native_berman protocol=paper runtime.device=cuda:0
forge run benchmark=llama_wanda branch=native_wanda protocol=paper runtime.device=cuda:0
forge run benchmark=llama_flap branch=native_flap protocol=paper runtime.device=cuda:0
forge run benchmark=llama_llm_pruner branch=native_llm_pruner protocol=paper runtime.device=cuda:0
```

Paper runs use the same schedule configuration and scientific result recorder as comparison runs; Forge manages run lifecycle, while retaining native metrics instead of our loss-window evaluation. Their `result.json` records the command, source revision, package versions and native metrics; the schedule is in Forge's config snapshot; output stays under `native/`. Curves share plots with our methods on the same model/evaluation setting. `protocol.seed` overrides the native seed. `schedule.target` replaces `protocol.targets`; each independent target is a separate experiment. Berman's `branch.options.scheme` replaces `protocol.schemes`. Historical results retain their original configs.

`native_profile.py` observes the final live model after the native program finishes. With `protocol.save_model=true` (default), it saves that model through the shared checkpoint module; Berman's evaluation wrapper saves every sweep point. Saving works independently of profiling. Native checkpoint classes require the pinned environment and its repository on `PYTHONPATH` when loading. With profiling enabled, the observer also uses the shared compaction/profiling modules on a separate inference copy. Profiling uses the benchmark dtype and common fixed batch/context; it records PyTorch's version and any dense fallback when the native runtime cannot execute CSR for that dtype. In particular, the pinned PyTorch 1.10 environment lacks float16 CSR multiplication on CUDA. Such fallback is explicit in the results; it must not be interpreted as an inherent limitation of the pruning method.

A baseline is a published method together with the model and data it was published on. Each paper's benchmark reproduces its model, calibration data, and evaluation; our methods and the authors' own program (`native_*` branches) both run on it:

| Paper | Model, calibration, evaluation | Native `branch=` | `benchmark=` |
| --- | --- | --- | --- |
| SparseGPT | OPT-125M; C4 128×2048; native WikiText2, PTB and C4 validation evaluation | `native_sparsegpt` | `opt` |
| Wanda | LLaMA-7B; C4 128×2048; WikiText2 test, 2048-token windows | `native_wanda` | `llama_wanda` |
| FLAP | LLaMA-7B; WikiText2 1024×128; WikiText2 test, 128-token windows | `native_flap` | `llama_flap` |
| Berman Fisher distance | SimpleNN; MNIST; complete 10,000-example test split | `native_berman` (paper mode) | `berman` |
| SliceGPT | OPT-125M; WikiText2 1024×2048 (paper Table 1); WikiText2 test, 2048-token windows | `native_slicegpt` | `opt_slicegpt` |
| LLM-Pruner | LLaMA-7B; BookCorpus 10×64; WikiText2 and PTB test, 128-token windows; block-wise Taylor on layers 4–29 | `native_llm_pruner` | `llama_llm_pruner` |
| Kwon et al. 2022 | Fine-tuned BERT-base / DistilBERT; GLUE and SQuAD | not available: the authors' fine-tuned checkpoints (Google Drive) return 404 | — |

Baseline presets default to single-step mode: 50% for SparseGPT, Wanda and Berman; 20% for FLAP; 25% for SliceGPT and LLM-Pruner. Native targets retain the authors' argument units: LLM-Pruner's 25% group-pruning argument removes about 20% of model parameters, and SliceGPT's argument is the sliced embedding fraction. These are not interchangeable with measured model-wide parameter removal.

Native Berman defaults to `branch.options.scheme=f_dist_iterative`. Select `magnitude`, `fim`, `f_dist_one_shot`, `f_dist_iterative`, `f_dist_global`, or `f_dist` explicitly. It uses K=3, a 500-example Fisher subset seeded with 42, the official SimpleNN checkpoint, and the complete 10,000-example MNIST test split. Its native metrics are accuracy, precision, F1 and MCC. It needs `torchvision==0.23.0` and `nngeometry==0.4.0` in the project environment, plus the checkpoint and MNIST inputs described in the root README.

```bash
# One native Berman target, with no intermediate pruning points.
forge run benchmark=berman branch=native_berman protocol=paper schedule=single_step schedule.target=0.5 runtime.device=cpu
# The published native iterative sweep, including the 100% endpoint.
forge run benchmark=berman branch=native_berman protocol=paper schedule=multi_step schedule.step_size=0.1 schedule.target=1 runtime.device=cpu
# Independent points from SliceGPT Table 1; each starts from dense.
for target in 0 0.1 0.2 0.25 0.3; do
  forge run benchmark=opt_slicegpt branch=native_slicegpt protocol=paper schedule.target=$target runtime.device=cuda:0
done
```

Native language launchers require single-step mode because they cannot resume arbitrary pruned checkpoints. They reject multi-step mode rather than silently doing an independent dense-model sweep. Native Berman exposes its own multi-step sweep through the shared schedule. Native paper metrics do not provide per-example validation losses, so `validation=true` requires `protocol=default` with a supported native language branch.

These are the published pruning-only settings; LLM-Pruner's LoRA recovery and the papers' zero-shot task suites are not run. LLM-Pruner uses the CPU for importance estimation and CUDA for its native evaluation, following its example command. The LLaMA presets use `huggyllama/llama-7b`, a mirror of the original `decapoda-research/llama-7b-hf` checkpoint; both identifiers are recorded. SparseGPT uses the authors' dtype from `torch_dtype=auto`, Wanda/FLAP use their native float16 loading, and SliceGPT uses its native float16 model with float64 PCA. SliceGPT's 128-sample setup is also published (Appendix Table 4), but the maintained preset now targets the main table's 1024 samples. CUDA memory availability changes scheduling, not the model or calibration budget; allow at least 20 GiB free for the 7B runs.

In controlled-comparison mode, native outputs are additionally scored on our validation and reporting windows in the benchmark's dtype. The LLM-Pruner comparison uses WikiText2 validation because BookCorpus has no held-out split. This extra scoring and our loss-based stopping are project choices, separate from the paper protocol.

The authors' [Wanda example](https://github.com/locuslab/wanda#usage) uses LLaMA-7B with 50% unstructured sparsity. The [FLAP example](https://github.com/CASIA-LMC-Lab/FLAP#configuration-instruction) uses LLaMA-7B with about 20% structured removal, WIFV, AL-AM, and 1,024 calibration examples. Running all methods on one identical checkpoint, data protocol, and removal budget is a separate controlled comparison from reproducing each paper's native setup.

For the authors' pinned programs, bootstrap their repositories:

```bash
python3 -m pruning.baselines.bootstrap
forge run benchmark=opt_slicegpt branch=native_slicegpt runtime.device=cuda:0
```

`specs.py` pins each program's commit, environment, dependency versions, and model and calibration settings; a `native_*` branch refuses a mismatched benchmark. Repositories live in `outputs/vendor/native_baselines/` and environments in `outputs/envs/`: `published_llm` (SparseGPT, Wanda, FLAP; Python 3.9, plus `safetensors` 0.3.3 so the pinned Transformers loads the mirror's safetensors weights), `slicegpt` (Python 3.11; its `pyproject.toml` pins transformers 4.41.0 and datasets 2.18.0 and requires torch ≥ 2.10, which resolved to 2.15; its script also imports `wandb`), and `llm_pruner` (unpinned upstream; Python 3.9 with torch 1.13.1, transformers 4.28.1, datasets 2.11.0, and accelerate 0.18.0, contemporary with its code). SparseGPT's compatible launcher environment uses Transformers 4.28 rather than the original repository's tested 4.21.2. Berman uses the project environment. `runtime.python` overrides the interpreter. Native language programs require CUDA; Berman also supports CPU.

With `protocol=default`, `native.py` makes native language programs methods of the shared engine. A single step runs the program from the dense model at `schedule.target` and saves its output; [`native_eval.py`](native_eval.py) loads that output in the native environment and scores our validation and held-out windows. Validation, rollback, parameter accounting and inference measurement then follow the same protocol as internal methods. Wanda and FLAP outputs are rebuilt with their saved shapes and biases; LLM-Pruner reloads its pickled model and SliceGPT its sliced checkpoint. The considered parameters are nonzero decoder-layer coefficients, norms excluded; the total counts every unique parameter, so SliceGPT's untied OPT head appears as added parameters. Native output stays under `native/`; its own perplexity is kept as `native_reported_ppl`, and saved models are retained when `protocol.save_model=true`.

Native language programs load [`../compat/native/sitecustomize.py`](../compat/native/sitecustomize.py). It selects the exact WikiText-2 raw parquet files, since legacy dataset libraries can silently combine Hub configurations and select WikiText-103 instead. PTB and BookCorpus loading scripts are pinned to recorded Hub revisions. For C4's explicit single-shard requests, the shim skips the metadata split-count check. Corpus contents, tokenization and sampling remain the authors' choices. Paper results record the dataset revisions and shim hash. Models use the shared `outputs/cache/huggingface/hub` cache.
