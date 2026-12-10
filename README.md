# Pruning experiments

This project studies whether structural pruning can remove more parameters at less loss than pruning individual parameters. We compare our method with published baselines on small MLPs and language models. The research goal is for the structural ranking to outperform the individual ranking and the baselines across settings; that is a goal to investigate, not an assumed result.

There is one maintained internal method. Its candidate pool selects the former **Singular** behavior, the former **submodular** behavior, or structures alone. [Forge](https://github.com/simonelusetti/forge) manages experiment configuration, execution, status, logs and artifacts.

**Start here:** [setup](#setup) · [running](#running) · [methods and settings](#methods-and-settings) · [results](#results-and-plots) · [codebase map](CODEBASE.md). For continuing the research or moving machines, read the [handoff](handoff/README.md). Contributors and agents must also read [AGENTS.md](AGENTS.md).

## Setup

Use Python 3.10 or 3.11, Git and a virtual environment. Forge is fetched at a pinned Git revision by `requirements.txt`; a sibling checkout is not required:

```bash
git clone https://github.com/simonelusetti/pruning.git
cd pruning
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For NVIDIA execution, install the CUDA build before the requirements: `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`. The driver and GPU must support that wheel. Internal algorithms also run on CPU; select `runtime.device=cpu` or `runtime.device=cuda:0`. Native baselines need their separate pinned environments; see the [baseline guide](pruning/baselines/README.md) and [migration guide](handoff/MIGRATION.md).

Prepare the benchmark inputs explicitly, without loading model weights into RAM/GPU or running pruning:

```bash
python -m pruning.prepare berman
python -m pruning.prepare opt
python -m pruning.prepare llama validation=false
# Check the downloaded LLaMA shards, tokenizer and configured datasets offline.
python -m pruning.prepare llama validation=false --check
```

Run only the preparation commands for benchmarks you need. `berman` fetches the official SimpleNN checkpoint and four MNIST files with SHA-256 checks. `opt` and `llama` fetch model weights/tokenizers and prepare calibration/reporting data using the existing loaders. They accept configuration overrides like `forge run`; use the same overrides during preparation and execution. Defaults use C4 calibration and WikiText-2 test reporting. Native Berman additionally needs `python -m pip install -r pruning/baselines/envs/berman.txt`.

`llama` selects `meta-llama/Llama-2-7b-hf`. Its download is gated: accept Meta's licence on the Hugging Face account and supply that account's access token on the destination. Its FP16 weights total roughly 13.5 GB; datasets, curvature and saved checkpoints need additional space. Git contains setup instructions, not weights or credentials. See the [Llama-2 migration instructions](handoff/MIGRATION.md#llama-2-7b) before selecting hardware or launching pruning: the current method uses one device and has substantially higher memory requirements than inference. Original LLaMA-1 native presets remain available for reproduction checks.

On the current host, large output directories point to a separate storage disk. A Git clone alone does not transfer existing runs, checkpoints or caches. Follow the [migration guide](handoff/MIGRATION.md) to carry them over.

## Running

Run commands from the project root with the virtual environment active. Each `forge run` starts an experiment:

```bash
# Individual parameters: former Singular.
forge run benchmark=berman branch.candidates=weights runtime.device=cpu

# Parameters and structures: former submodular, with joint constraint damage.
forge run benchmark=berman branch.candidates=both branch.moduel_damage=constraint runtime.device=cpu

# One step from dense to a 50% deletion target.
forge run benchmark=opt branch.candidates=both branch.moduel_damage=constraint schedule=single_step schedule.target=0.5 runtime.device=cuda:0

# Retain changes through 10%, 20%, ... 90%; use eight substeps per step.
forge run benchmark=opt branch.candidates=both branch.moduel_damage=constraint schedule=multi_step schedule.step_size=0.1 schedule.target=0.9 branch.substeps=8 branch.substep_curvature=true validation=false runtime.device=cuda:0

# A published baseline with its native evaluation.
forge run benchmark=opt branch=native_sparsegpt protocol=paper schedule.target=0.5 runtime.device=cuda:0
```

`validation=true|false` is independent of single-step or multi-step scheduling. When enabled, the default acceptance limit is a 5% loss increase from the original model plus two standard errors of the paired loss difference. Rejection restores the last accepted state and stops the run. With validation off, runs continue toward their target, subject to candidate exhaustion or lack of progress.

Long experiments belong in detached **tmux** sessions. Verify the worker started, then let it run; inspect its logs when needed rather than keeping an agent waiting or polling continuously. [Working conventions](handoff/CONVENTIONS.md) cover launches, queues and experiment authorization.

## Methods and settings

The internal method is `branch=pruning`:

| `branch.candidates` | Candidates in the ranking |
| --- | --- |
| `weights` | Individual parameters, including biases; former Singular |
| `both` | Individual parameters and structural conditions; former submodular |
| `structure` | Structural conditions only |

All modes use model-reference K-FAC/Fisher damage and full compensation. Global budget allocation is the default. Classification uses categorical outputs, including two outputs for binary tasks; the separate Bernoulli path is retired. Old Joint, Classic, spread scoring, label-based damage and uncompensated pruning are retired.

Defaults are individual candidates, one substep per step, additive structural damage (`sum`), module curvature off and sharing off. Request `constraint` damage and between-substep curvature refresh explicitly when you want them.

A structural condition describes a parameter change; its associated canonicalization determines what becomes redundant. Candidates are compared by damage relative to additional parameters freed. Supported effects include ordinary neurons, gated-MLP channels, attention dimensions and heads, plus finite attention identities. This is approximate curvature-based selection, not an exact global loss optimizer or a claim of a submodular guarantee for every current move. Finite attention candidates keep their chosen null subspaces and bias-preservation requirements; scoring computes minimum-K-FAC targets within those requirements. Choosing the subspaces remains heuristic. Language-model runs with these constructions use implementation generation `fisher-targets-v1`.

| Setting | Purpose |
| --- | --- |
| `schedule=single_step\|multi_step` | Start from dense for one target, or retain changes across successive targets |
| `schedule.target`, `schedule.step_size` | Cumulative deletion fraction and increment within the original selected pruning pool |
| `branch.substeps`, `branch.substep_curvature` | Inner cycles per step; optionally refresh curvature between them |
| `branch.scope=global\|local` | One global budget or separate quotas per solve unit |
| `branch.module_curvature` | Estimate each parent module after earlier modules have been pruned; requires local allocation |
| `branch.moduel_damage=sum\|constraint` | Sum individual costs, or jointly price each structural condition; the spelling is intentional in the current config |
| `branch.constraint_patterns=basic\|attention` | Coordinate-zero conditions, or additional finite attention identities in constraint mode |
| `branch.embedding_head` | Include token embeddings and the vocabulary head; tied weights count once |
| `sampling.*`, `branch.estimation.*` | Calibration, reporting data, curvature precision and damping |
| `protocol.save_model`, `profiling.enabled` | Save reported bare models and measure compacted inference copies; both default on |

Curvature ignores cross-module Fisher interactions. Linear blocks use K-FAC; vocabulary blocks use a feasible approximation that accounts for tied embedding/output uses together. Normalization and positional parameters remain outside the candidate pool. See [research agreements](handoff/RESEARCH.md) for the assumptions and comparison rules, and [configuration presets](conf/) for full options.

Internal pruning keeps factors, selection state and rollback snapshots on the model device. Disk-backed factors, separate CPU placement and activation checkpointing are retired. Curvature precision remains configurable; compensation uses residual convergence with configurable tolerance/iteration limits and retains FP32 residual refinement. These numerical choices are separate from the curvature approximations and module scheduling.

Internal deletion targets count exactly the selected pruning pool, including embeddings/head when enabled. There is no separate accounting-module selection. Plots still report removals as a percentage of all unique parameters in the full model.

Optional sharing proposes `X-Y=0` constraints. Add only the granularities you want:

```yaml
sharing:
  row: local
  matrix: global
```

The supported keys are `parameter`, `row`, `column`, `matrix`, `neuron` and `head`; values are `local` or `global`, and absent keys are disabled. CLI additions use, for example, `+sharing.row=local`. Sharing requires structural candidates and `branch.moduel_damage=constraint`; global pairs also require global allocation without module curvature. Pair enumeration is exhaustive, so fine-grained global sharing can be impractical.

Deletions, ties and representation changes accumulate compatible requirements in the scoring substep's original coordinates. Selection stays greedy with fixed constraint prices; it does not search alternative subsets or jointly reprice the selected set. Compensation enforces the combined requirements once, then cleanup aggregates equal computations and composes certified attention reductions. Gains account for overlap, restored coefficients and detached ties. [Research agreements](handoff/RESEARCH.md#sharing) describe the composition rules and local pairing boundaries.

## Terminology

| Term | Meaning |
| --- | --- |
| **Run** | One experiment execution with a fixed configuration |
| **Step** | Reach a cumulative deletion target, then evaluate; step 0 is the original model |
| **Substep** | An inner curvature/scoring/deletion/compensation/cleanup cycle |
| **Module** | A model-specific component; modules may overlap or nest |
| **Structure** | A canonicalization effect with one or more sufficient conditions |
| **Canonicalization** | Preserve the realized function by rewriting values at fixed graph and tensor shapes |
| **Compaction** | Preserve the function while changing physical representation and execution on a separate inference copy |

Without module curvature, each step estimates curvature, runs its substeps, then evaluates. Curvature can be refreshed between substeps. With module curvature, finish a parent module's substeps before advancing. Reporting, validation and resource measurement happen at step boundaries. The [full terminology](handoff/TERMINOLOGY.md) defines each operation precisely.

## Benchmarks and baselines

The quick benchmarks are **Berman / SimpleNN / MNIST** and **OPT-125M**. Larger comparisons use **LLaMA-7B**. A paper-native baseline means the published method on its own model, calibration data and evaluation; a controlled comparison on a common setting is a separate experiment.

| Native method | Benchmark preset | Model |
| --- | --- | --- |
| Berman Fisher distance | `berman` | SimpleNN on MNIST |
| SparseGPT | `opt` | OPT-125M |
| SliceGPT | `opt_slicegpt` | OPT-125M |
| Wanda | `llama_wanda` | LLaMA-7B |
| FLAP | `llama_flap` | LLaMA-7B |
| LLM-Pruner | `llama_llm_pruner` | LLaMA-7B |
| OSSCAR | `opt_osscar` | OPT-1.3B |
| CHITA++ | `mnist_chita` | Authors' MLPNet on MNIST |

Select `branch=native_<method> protocol=paper` with `validation=false` for native reproduction. Native language programs support single-step runs; native Berman also supports its iterative sweep. Baseline target arguments may describe a different sparsity denominator from measured total-model removal. The [baseline guide](pruning/baselines/README.md) records calibration, native metrics, pinned environments and reproduction limits.

The final large comparison uses `benchmark=llama protocol=shared`: the same C4 128×2048 token windows and complete 2048-token WikiText-2 test windows for all methods, project NLL evaluation, and full-model removal counted from saved native checkpoints. Shared adapters change data preparation, working context and reporting; native pruning routines stay unchanged. Upstream programs may still print diagnostic native metrics, which do not supply the comparison curve. Our method alone receives project compaction.

The method list lives in [conf/comparison/llama2.yaml](conf/comparison/llama2.yaml): SparseGPT, Wanda, SliceGPT, FLAP and LLM Surgeon, plus our four weights/mixed × 1/8-substep curves. LLM-Pruner remains implemented but is absent from this list. Thrash et al. remains excluded pending a verified official implementation. OPT-125M remains the beta comparison. Inspect the new plan without downloads, launches or queue changes:

```bash
python -m pruning.sweeps inventory --paper --comparison llama2
```

`protocol=shared` is selectable for both our method and the supported native branches. The Llama-2 comparison has its own queue/figure names and does not replace the OPT/MNIST results. No Llama-2 timing or pruning run has been executed to validate the large setting.

## Results and plots

Forge stores runs under `outputs/xps/<experiment>/<run>/`, with saved configurations, status and scalar logs. `result.json` contains the scientific curve and links to model artifacts. Every evaluated internal step records held-out loss and plot data; reporting cannot be skipped between targets. By default, every evaluated point, including the dense reference and rejected steps, saves a **bare pruning model** in that run's `checkpoints/`. Internal checkpoints retain sharing/mask metadata; native checkpoints retain their own model representation. These are independent of inference compaction and omit curvature and optimizer state.

At evaluated steps, loss is measured on the pruning model. A separate copy uses the same canonicalization engine, then is physically compacted, checked for output equivalence and profiled. Pruning and compaction share model-structure discovery. Later pruning continues from the bare state. Dense/CSR storage and sharing dictionaries are available; physical removal also eliminates supported unused dimensions and attention computations. This is not a universal optimal deployment compiler, and generic rank-factor storage is not implemented.

This compaction applies only to our method. Baseline resource measurements preserve the authors' native representation, including any physical shrinking their method performs. We apply no additional canonicalization or dense/sparse conversion to baselines or their untouched references. Older compacted baseline measurements are excluded from resource plots until their saved checkpoints are remeasured.

There are three charts per model/evaluation setting:

| File | X axis |
| --- | --- |
| `comparison.png` | Total-model parameters removed (%) |
| `memory.png` | Peak inference tensor memory saved against the untouched model (%) |
| `operations.png` | Matrix operations saved against the untouched model (%) |

All show held-out loss increase on Y, with a dotted +5% line. Resource savings are `100 × (1 − evaluated / untouched)`, using our compacted representation or the baseline's native representation: 0% is the original model, positive values are savings, and negative values mean overhead. Additional baseline projections and duplicated weights count toward memory. Operations measure matrix FLOPs, **not wall-clock latency**; peak memory is measured inference tensor memory, not process RSS or total GPU occupancy. Failed measurements remain recorded and are omitted from resource curves.

Output equivalence is checked before profiling, with TF32 disabled consistently across runtimes. If an FP32 comparison fails, the same realized weights are rechecked in FP64 at stricter tolerances (`rtol=1e-7`, `atol=1e-9`) to distinguish roundoff from an incorrect rewrite. Both comparisons are recorded; profiling still uses the requested dtype. Failed representations fall back to fixed-shape sparse storage, then an uncompacted dense copy. Resource plots show fallback points as hollow diamonds and break the curve at them. CSR kernels write into the final output layout when the runtime supports it, avoiding a second full vocabulary-logit tensor.

```bash
forge metrics benchmark.name=berman
python -m pruning.plot_results
python -m pruning.plot_results mnist_chita
python -m pruning.plot_results --paper
python -m pruning.sweeps inventory
```

Default figures live in `outputs/plots/<setting>/`. They show the maintained global 1/8-substep grid and saved native baselines. Archived methods and the retired 1/16-substep grid are excluded; their raw runs remain saved. Only varying settings appear in each method's legend; individual-parameter curves use cool colors, structural curves warm colors, and baselines black/gray. Plotting never launches missing experiments.

Sweep inventory is read-only. Execution modes (`all`, `cpu`, `gpu`) start fresh runs unless `--reuse` is explicit. A reusable result needs the requested targets and saved models, not merely a completed status. The [current handoff state](handoff/STATE.md) records which queue and algorithm generation were active when these documents were prepared.

To remeasure an existing language-model plot from bare checkpoints, use `python -m pruning.reprofile opt-125m_wikitext2_2048 --device cuda:0`. This performs inference only, including baselines in their pinned environments, then redraws the setting's plots. Versioned `profiles/*.json` artifacts supplement each source run; raw results, losses, configurations and checkpoints stay unchanged. Plot readers use the latest profile and require matching measurement policies within a resource curve.

## Continuing the project

Read [AGENTS.md](AGENTS.md) and the [handoff](handoff/README.md) before changing algorithms or launching experiments. The standing preference is a small framework, shared implementations for repeated patterns, and straightforward code. Code changes do not authorize reruns.

[`sources/`](sources/) preserves papers, project source notes and the original implementation archive. Consult it for published methods and distinguish papers from project notes. Preserve raw runs and historical handoff bundles. Retired project commands, result formats and checkpoint import paths are no longer translated. `pruning/compat/` contains only the calling conventions needed by supported dependency versions and native baselines.
