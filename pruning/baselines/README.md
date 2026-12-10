# Baselines

All baseline experiments enter through `train.py` and Forge using the pinned authors' programs (`native_*`). `schedule=single_step schedule.target=0.5` requests one target; native Berman also supports iterative pruning with `schedule=multi_step schedule.step_size=0.05`. `protocol=paper` selects the authors' native evaluation and requires `validation=false`; it no longer hides a target sweep. Internal baseline re-implementations and the `reference` ranking control are retired; saved results retain their original identities and remain readable.

For the decided large comparison, use `benchmark=llama protocol=shared`. This selects gated `meta-llama/Llama-2-7b-hf`, prepares the same C4 128×2048 token windows through the project loader, and reports only project next-token NLL on complete 2048-token WikiText-2 test windows. The native data adapters consume the saved token tensors directly; they do not resample or retokenize them. Working context is set to 2048 even if the native entry point would choose 4096 or 128. The supported branches are `native_sparsegpt`, `native_wanda`, `native_slicegpt`, `native_flap` and `native_surgeon`. Our method uses the same protocol and evaluator. Native diagnostic evaluations may still execute inside upstream entry points, but do not determine the comparison curve.

`shared.py` owns shared-token preparation/adapters, project evaluation and counting nonzero unique coefficients from the saved checkpoint against the untouched model's unique-parameter denominator. Counts include extra native parameters; baselines receive no project canonicalization or compaction. Zero-target shared runs evaluate/save the untouched model without invoking a pruning routine, avoiding unsupported native zero-shot paths. Configuration records the shared protocol separately from native reproduction. The token digests and denominator are saved with the result.

The selected roster is configuration in `conf/comparison/llama2.yaml`; LLM-Pruner remains implemented with its original native preset and is simply absent from this roster. Original `llama_wanda`, `llama_flap` and `llama_llm_pruner` presets retain LLaMA-1 for reproduction checks. Preview the configured queue with `python -m pruning.sweeps inventory --paper --comparison llama2`; this does not launch jobs or overwrite the beta queue. No Llama-2 pruning, timing or dense-forward validation has been run here. In particular, FLAP's upstream calibration helper still allocates buffers for 2048 samples even when only 128 are requested, so its memory overhead at context 2048 remains a deployment limitation to inspect on the target machine; no pruning routine was rewritten to hide it.

The comparison's `minimum_free_mib` is only a queue admission floor (with the existing additional 2-GiB margin), not an estimate that global 7B pruning fits in that memory. No automatic multi-GPU pooling, offload or experimental configuration changes are introduced by this setting.

```bash
forge run benchmark=opt branch=native_sparsegpt protocol=paper runtime.device=cuda:0
forge run benchmark=opt_slicegpt branch=native_slicegpt protocol=paper runtime.device=cuda:0
forge run benchmark=berman branch=native_berman protocol=paper runtime.device=cuda:0
forge run benchmark=llama_wanda branch=native_wanda protocol=paper runtime.device=cuda:0
forge run benchmark=llama_flap branch=native_flap protocol=paper runtime.device=cuda:0
forge run benchmark=llama_llm_pruner branch=native_llm_pruner protocol=paper runtime.device=cuda:0
forge run benchmark=opt_osscar branch=native_osscar protocol=paper runtime.device=cuda:0
forge run benchmark=mnist_chita branch=native_chita protocol=paper runtime.device=cpu
```

Native runs use the shared schedule configuration and scientific result recorder; Forge manages run lifecycle, while retaining native metrics instead of our loss-window evaluation. Their `result.json` records the command, source revision, package versions and native metrics; the schedule is in Forge's config snapshot; output stays under `native/`. Curves share plots with our methods on the same model/evaluation setting. `protocol.seed` overrides the native seed. `schedule.target` replaces `protocol.targets`; each independent target is a separate experiment. Berman's `branch.options.scheme` replaces `protocol.schemes`. Historical results retain their original configs.

`native_profile.py` observes the final live model after the native program finishes. With `protocol.save_model=true` (default), it saves that model through the shared checkpoint module; Berman's evaluation wrapper saves every sweep point. Saving works independently of profiling. Native checkpoint classes require the pinned environment and its repository on `PYTHONPATH` when loading. Profiling measures a separate copy in the native representation, using the benchmark dtype and common fixed batch/context. Baselines and their untouched references receive no project canonicalization, compaction, sharing dictionaries or sparse conversion. Physical changes made by the native method itself are preserved. Measurements record `backend=native` and a null `compaction_policy`; older baseline measurements with project compaction are excluded from resource plots until remeasured from saved checkpoints.

A baseline is a published method together with the model and data it was published on. Each paper's benchmark reproduces its model, calibration data, and evaluation; our methods and the authors' own program (`native_*` branches) both run on it:

| Paper | Model, calibration, evaluation | Native `branch=` | `benchmark=` |
| --- | --- | --- | --- |
| SparseGPT | OPT-125M; C4 128×2048; native WikiText2, PTB and C4 validation evaluation | `native_sparsegpt` | `opt` |
| Wanda | LLaMA-7B; C4 128×2048; WikiText2 test, 2048-token windows | `native_wanda` | `llama_wanda` |
| FLAP | LLaMA-7B; WikiText2 1024×128; WikiText2 test, 128-token windows | `native_flap` | `llama_flap` |
| Berman Fisher distance | SimpleNN; MNIST; complete 10,000-example test split | `native_berman` (paper mode) | `berman` |
| SliceGPT | OPT-125M; WikiText2 1024×2048 (paper Table 1); WikiText2 test, 2048-token windows | `native_slicegpt` | `opt_slicegpt` |
| LLM-Pruner | LLaMA-7B; BookCorpus 10×64; WikiText2 and PTB test, 128-token windows; block-wise Taylor on layers 4–29 | `native_llm_pruner` | `llama_llm_pruner` |
| OSSCAR | OPT-1.3B; native cached C4 validation 128×2048; WikiText2 test, PTB validation and 256 C4 validation windows | `native_osscar` | `opt_osscar` |
| CHITA++ | Bias-free MLPNet, 784–40–20–10; bundled MNIST checkpoint; 1,000 single-example gradients per stage; complete MNIST test accuracy | `native_chita` | `mnist_chita` |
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

Native language launchers require single-step mode because they cannot resume arbitrary pruned checkpoints. They reject multi-step mode rather than silently doing an independent dense-model sweep. Native Berman exposes its own multi-step sweep through the shared schedule. Native paper metrics do not provide per-example validation losses; the additional common-runner evaluation mode is retired.

These are the published pruning-only settings; LLM-Pruner's LoRA recovery and the papers' zero-shot task suites are not run. LLM-Pruner uses the CPU for importance estimation and CUDA for its native evaluation, following its example command. The LLaMA presets use `huggyllama/llama-7b`, a mirror of the original `decapoda-research/llama-7b-hf` checkpoint; both identifiers are recorded. SparseGPT uses the authors' dtype from `torch_dtype=auto`, Wanda/FLAP use their native float16 loading, and SliceGPT uses its native float16 model with float64 PCA. SliceGPT's 128-sample setup is also published (Appendix Table 4), but the maintained preset now targets the main table's 1024 samples. CUDA memory availability changes scheduling, not the model or calibration budget; allow at least 20 GiB free for the 7B runs.

The authors' [Wanda example](https://github.com/locuslab/wanda#usage) uses LLaMA-7B with 50% unstructured sparsity. The [FLAP example](https://github.com/CASIA-LMC-Lab/FLAP#configuration-instruction) uses LLaMA-7B with about 20% structured removal, WIFV, AL-AM, and 1,024 calibration examples. Running all methods on one identical checkpoint, data protocol, and removal budget is a separate controlled comparison from reproducing each paper's native setup.

For the authors' pinned programs, bootstrap their repositories:

```bash
python3 -m pruning.baselines.bootstrap
forge run benchmark=opt_slicegpt branch=native_slicegpt protocol=paper runtime.device=cuda:0
```

`specs.py` pins each program's commit, environment, dependency versions, and model and calibration settings; a `native_*` branch refuses a mismatched benchmark. Repositories live in `outputs/vendor/native_baselines/` and environments in `outputs/envs/`: `published_llm` (SparseGPT, Wanda, FLAP; Python 3.9, plus `safetensors` 0.3.3 so the pinned Transformers loads the mirror's safetensors weights), `slicegpt` (Python 3.11; its `pyproject.toml` pins transformers 4.41.0 and datasets 2.18.0 and requires torch ≥ 2.10, which resolved to 2.15; its script also imports `wandb`), and `llm_pruner` (unpinned upstream; Python 3.9 with torch 1.13.1, transformers 4.28.1, datasets 2.11.0, and accelerate 0.18.0, contemporary with its code). SparseGPT's compatible launcher environment uses Transformers 4.28 rather than the original repository's tested 4.21.2. Berman uses the project environment. `runtime.python` overrides the interpreter. Native language programs require CUDA; Berman also supports CPU.

Native language programs load [`../compat/native/sitecustomize.py`](../compat/native/sitecustomize.py). It selects the exact WikiText-2 raw parquet files, since legacy dataset libraries can silently combine Hub configurations and select WikiText-103 instead. PTB and BookCorpus loading scripts are pinned to recorded Hub revisions. For C4's explicit single-shard requests, the shim skips the metadata split-count check. Corpus contents, tokenization and sampling remain the authors' choices. Paper results record the dataset revisions and shim hash. Models use the shared `outputs/cache/huggingface/hub` cache.

For a fresh machine, create only the environments you need from the project root after bootstrapping sources:

```bash
conda env create --prefix "$PWD/outputs/envs/published_llm" --file pruning/baselines/envs/wanda.yml
conda env create --prefix "$PWD/outputs/envs/llm_pruner" --file pruning/baselines/envs/llm_pruner.yml
conda env create --prefix "$PWD/outputs/envs/slicegpt" --file pruning/baselines/envs/slicegpt.yml
conda env create --prefix "$PWD/outputs/envs/surgeon" --file pruning/baselines/envs/surgeon.yml
python -m pip install -r pruning/baselines/envs/berman.txt
```

`wanda.yml` covers SparseGPT, Wanda and FLAP's shared interpreter. The SliceGPT recipe supplies the libraries for the pinned source, which the launcher adds to `PYTHONPATH`. CHITA and OSSCAR recipes are below; to add CBS-S to an existing CHITA environment, use `conda env update --prefix "$PWD/outputs/envs/chita" --file pruning/baselines/envs/cbs.yml` without `--prune`. These recipes record the maintained versions; they have not been verified on every GPU. In particular, old PyTorch 1.x CUDA builds may not support a new GPU architecture. Record an incompatibility rather than silently upgrading a native baseline.

## OSSCAR and CHITA++

These launch the pinned authors' entry points, not local solver implementations. They use independent single-step runs; CHITA++'s 15 internal stages belong to its own algorithm. Neither method is added to the experiment grid automatically.

Source and environment setup are separate from running experiments:

```bash
python -m pruning.baselines.bootstrap osscar chita
conda env create --prefix "$PWD/outputs/envs/osscar" --file pruning/baselines/envs/osscar.yml
conda env create --prefix "$PWD/outputs/envs/chita" --file pruning/baselines/envs/chita.yml
```

The environment files use the authors' core dependency versions on Python 3.9. OSSCAR additionally pins compatible Arrow and Hub clients for the legacy dataset library.

**OSSCAR:** the preset uses OPT-1.3B, the smallest OPT model in the paper's main experiments. The repository's OPT-125M example is a different setting and is not substituted to fit this machine. The command keeps sequential dense-reference reconstruction (`--fullseq`), groups of 10 MLP channels or 2 heads per pruning update, and ridge 0.01. The paper's Appendix B.1.2 uses deletion-only updates; optional subsequent swaps are available through `branch.options.local_search=true`, which passes the authors' `--local_out --local_fc` flags. The extra search is not part of the default preset.

Upstream expects pre-existing local inputs. Extract the [authors' dataset archive](https://www.dropbox.com/scl/fi/6xg1voa7go9x2uds1y2mq/scd_data.zip?rlkey=8bwzshamiyvcvpd146ymkp0vc&dl=0) so these paths exist under `outputs/cache/native_baselines/osscar/`:

```text
wikitext/wiki-train/
wikitext/wiki-test/
ptbtrain.json
ptbval.json
c4/c4-val/
```

Cache the model and slow tokenizer in `outputs/cache/huggingface/hub/` before launching: upstream loads them with `local_files_only=true`. The compatibility shim redirects only the tokenizer's cache directory to that shared cache. It does not replace the authors' loader or sampler. In this pinned source, `get_loaders('c4')` calls `get_c4_val`, so calibration uses C4 **validation**, and PTB evaluation uses **validation**, despite broader train/test descriptions in the paper. These facts and the archive URL are recorded; the archive's contents are not claimed to match our other C4 calibration presets. Native perplexities for all three datasets and the native result file remain under `native/`.

OSSCAR's requested ratio applies separately to attention heads and MLP channels, with rounding to whole groups. Plots use measured zero weights in the actual output projections and `fc2`, divided by all unique model parameters. Resource measurements use its native representation without additional cleanup or compaction. The untouched original model supplies the resource reference.

**CHITA++:** uses the authors' `Active_IHTCDLS` solver and multi-stage driver, without fine-tuning or block approximation. Its 15-stage default and 1,000 gradients of batch size one follow Appendix B.1.1 and Table 4. The preset selects 500 iterations, ridge 0.001, a scaled first-order term, and the exponential schedule starting at 20%. The paper reports the best accuracy over a ridge/iteration search; this fixed preset is **untuned**, not a reproduction of those best-over-search numbers. Change `branch.options.l2`, `num_iterations`, `first_order_term`, `base_level` or `sparsity_schedule` explicitly when defining a later experiment. `num_stages=1` selects single-stage CHITA. The positive target must be at least `base_level` for multi-stage pruning; the dense point is saved automatically, so a separate target-zero run is unnecessary.

The bundled checkpoint is pinned with the source and its checksum is recorded. Native MNIST downloads go to `outputs/cache/native_baselines/chita/`; native result files are isolated inside each run. After the native program finishes, the observer removes leftover FLOP-reporting hooks, saves the dense and final bare models, and adds cross-entropy on the same deterministic reporting indices used by our MNIST adapter. Native full-test accuracy and stage records are retained separately. Profiling and model saving can each be disabled independently.

Our internal method can also use `benchmark=mnist_chita`: it loads the same weights and dimensions through the existing MNIST adapter, representing the same categorical distribution with logits. It needs that benchmark's cached MNIST gzip files. It remains a separate setting from Berman's wider SimpleNN. Native CHITA supports CPU or CUDA; native OSSCAR requires CUDA. No solver run or new experiment is performed by source bootstrap or environment setup.

Select the new comparisons explicitly with `python -m pruning.sweeps inventory --benchmarks mnist_chita opt_osscar`; the default Berman/OPT grid stays unchanged. Execution uses the same weights/both, 1/8-substep and single/multi-step combinations. CHITA's comparison curve uses `base_level=0.1` consistently for its nine positive targets; every native run already includes its dense point. `--native-only` excludes internal runs when needed. The `opt_osscar` sampling preset reads the authors' cached C4 validation split for our method too, using the same window sampler and seed. Memory availability must be checked before launching the OPT-1.3B internal grid; global factors and selection state can exceed a 32 GiB GPU.

`python -m pruning.sweeps inventory --chita-tuning` describes a separate CHITA++ sweep: ridge values `10**k` for `k=-5,...,3`, iterations `5,50,500`, and targets `0.1,...,0.9` (243 configurations). Execution uses `cpu --chita-tuning --reuse`. The native solver, checkpoint, 15 stages, 1,000 single-example gradients, seed 0 and starting sparsity 10% stay fixed. Each trial saves the dense/final bare models and inference measurements. `protocol=chita_tuning` adds cross-entropy on the benchmark's deterministic 2,500-example validation split, disjoint from its 5,000-example reporting split. Plots select the minimum validation loss independently at each target from completed trials with matching settings, allowing only ridge and iteration count to vary. Native full-test accuracy is retained as a diagnostic, not used for selection. The resulting validation-selected curve appears separately from the original untuned curve; individual trials and their checkpoints remain unchanged. This is a validation-based adaptation of the paper's search ranges, not a reconstruction of its unspecified discrete grid or best-test-accuracy selection.

## Controlled paper figures

`python -m pruning.sweeps inventory --paper` inventories the Section 4 comparisons. `all --paper` executes only missing scientifically complete curves through Forge. `--verify` restricts execution to the 10% integration checks. The curated queue and failed targets are recorded in `outputs/plots/paper/queue.json`; `python -m pruning.plot_results --paper` draws the two combined figures from its saved run references.

These are controlled adaptations, separate from the original native presets:

| Method | Preset | Adaptation |
| --- | --- | --- |
| Wanda | `opt_wanda`, `native_wanda` | Official `main_opt.py`, OPT-125M, C4 128×2048, seed 0. |
| OSSCAR | `opt_osscar125m`, `native_osscar` | Official OPT solver at 125M. Replace its C4-validation calibration input with the framework's C4-training windows; native evaluation is retained. |
| SliceGPT | `opt_paper_slicegpt`, `native_slicegpt` | Official driver with C4 128×2048, seed 0, and a separate WikiText-2 test loader. Count unique retained parameters against the original pretrained model, including extra parameters introduced by the native representation. |
| LLM Surgeon | `opt`, `native_surgeon` | Official structured row/column solver, 40 shots, IAD K-FAC, C4 128×2048, seed 0; no LoRA recovery. |
| CHITA++ | `berman`, `native_chita_berman` | Replace only the model/checkpoint factory and categorical criterion with Berman's SimpleNN. Keep 15 native stages and 1,000 single-example gradients. Fix ridge 1 and five iterations, selected as a single setting from the preceding MLPNet validation sweep; these are not claimed to be tuned on SimpleNN. Biases remain outside its native pruning vector. |
| CHITA++ (first-order off) | `berman`, `native_chita_berman`, `branch.options.first_order_term=false` | Same SimpleNN, 15 stages, 1,000 labelled-example gradients, ridge 1 and five-iteration budget. Disable only the linear loss-gradient term; empirical-Fisher curvature still uses labels. Keep this curve separate from first-order-on CHITA++. |
| CBS-S | `berman`, `native_cbs` | Official `CombinatorialPruner` and `GreedyPruner` classes on SimpleNN. Collect 1,000 labelled-example gradients (paper Appendix C), then native randomized magnitude initialization and local search: 100 iterations maximum, threshold 1e-4, range 10, 20 failed matches, 10 magnitude perturbations. No CBS-U weight update. |

CBS uses the pinned Python 3.9/torch 1.12 CHITA environment with the extra dependencies in `envs/cbs.yml`; the authors' original torch 1.5 environment predates the supported host. The solver source is unchanged; export materializes the native masks before unwrapping layers. LLM Surgeon has its own `envs/surgeon.yml`. All methods save bare models and use the same profiling implementation. Native inference-dispatch hooks are removed only after the authors' evaluation, before checkpointing/profiling. The OPT-125M OSSCAR adapter converts its full-sequential NumPy target buffer back to a tensor at the native solver boundary. Surgeon and the controlled OSSCAR preset receive recorded C4-training token windows from the framework loader; their pruning algorithms remain upstream code. Scale-free normalization is supported by common structure discovery.

The frozen paper queue created on 7 December 2026 uses `constraint-resolution-v1`, with global allocation, sharing off, validation off, 10% multi-step increments and 1/8 substeps. Current source uses `fisher-targets-v1` for the mixed OPT curves after improving finite-attention targets; its reuse checks distinguish those generations. The existing frozen queue retains its original algorithm. Earlier internal runs are preserved, but not substituted for a different implementation. The queue checks both model artifacts and resource measurements before reusing data. If common profiling code changed, it refreshes resource overlays from the reused bare checkpoints through `pruning.reprofile`; it does not prune those models again. Resource workload metadata records the actual inference input digest. Missing, unsupported and failed targets stay visible in the queue; plots never start experiments. Each new integration must finish its 10% point with saved models and resource measurements before its remaining targets are admitted. Forge jobs launch serially to avoid concurrent configuration composition. The queue checks all GPUs before each launch, preserves the stop-file policy, refreshes both paper figures after each run and records revised timing estimates. Initial internal estimates come from the earlier implementation and are replaced as new runs finish.

No official implementation was found for Thrash et al., *Output-aware Residual Stream Pruning for Large Language Models* (2026), in the supplied paper or the public code searches. It is excluded rather than locally reimplemented.
