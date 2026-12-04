# Pruning experiments

`train.py` is the single experiment entry point, called by Forge. Hydra configs select the benchmark, method, sampling, and evaluation protocol. Internal methods run through direct Python calls and one shared execution loop. Forge owns configuration identity, run status, scalar logs, metrics, and artifacts under `outputs/xps/`.

Reference papers, original notes, and the archived original implementation live in [`sources/`](sources/). Consult this archive when working with published methods; its original code is reference material rather than part of the active framework.

## Setup

Use Python 3.10 or later and install Forge as a sibling checkout:

```bash
git clone https://github.com/simonelusetti/pruning.git
git clone https://github.com/simonelusetti/forge.git
cd pruning
python3 -m pip install -r requirements.txt
python3 -m pip install -e ../forge
```

OPT downloads `facebook/opt-125m` and C4 through Hugging Face. The historical Berman/MNIST comparison needs `outputs/checkpoints/berman/simplenn_mnist_official.pt` and the four MNIST gzip files in `outputs/cache/native_baselines/berman/mnist/`; these inputs are not bundled.

CPU and CUDA use the same tensor algorithms. Select the device with `runtime.device=cpu` or `runtime.device=cuda:0`; CUDA requires a CUDA-enabled build of the pinned PyTorch version and a working NVIDIA driver. Tokenization, reporting, and some module activation buffers remain on CPU.

## Running

```bash
forge run
forge run benchmark=berman branch=pruning branch.candidates=weights runtime.device=cpu
forge run benchmark=berman branch=pruning branch.candidates=both
forge run benchmark=opt branch=pruning branch.candidates=weights sampling.calibration_sequences=32 sampling.b_sequences=32
forge run benchmark=opt branch=native_sparsegpt protocol=paper
forge run benchmark=llama_wanda branch=native_wanda protocol=paper
forge run benchmark=llama_wanda branch=pruning branch.candidates=weights branch.factor_backend=streaming runtime=llama
forge run benchmark=opt_slicegpt branch=native_slicegpt runtime.device=cuda:0
```

`llama_wanda` and `llama_flap` run our methods on the Wanda and FLAP papers' LLaMA-7B model, calibration data, and WikiText2 evaluation; see [baselines](pruning/baselines/README.md). Language models are cached in `outputs/cache/huggingface/hub`.

To run an author's baseline with native evaluation, select `protocol=paper`, for example `forge run benchmark=opt branch=native_sparsegpt protocol=paper schedule=single_step schedule.target=0.5 runtime.device=cuda:0`. The [baseline guide](pruning/baselines/README.md) lists all six presets, their targets, dependencies and reproduction limits.

Launch long runs inside detached tmux sessions and verify the worker remains active. Work on `main`; leave changes uncommitted unless explicitly instructed otherwise.

## Terminology and scheduling

| Term | Meaning |
| --- | --- |
| Run | One experiment execution, starting from the original model with a fixed configuration. |
| Step | Reach a cumulative deletion target, then evaluate. The original model is the step-0 reference. |
| Target | The requested cumulative deletion fraction at a step; 0.3 means 30% of the original denominator. Step size is the increase between targets. |
| Substep | One inner pruning cycle, formerly called a round. |
| Module | A model-specific component, such as a linear layer, an MLP or a transformer block. Modules may overlap or nest. |
| Module curvature | Estimate each parent module's curvature when it is reached, after earlier modules have been pruned. With `module_curvature=true`, complete its configured substeps before advancing to the next parent module. |
| Curvature substep | Estimate Fisher/K-FAC curvature. Reuse it when a fresh estimate is not scheduled. |
| Scoring substep | Compute candidate damage from current parameters and available curvature. |
| Deletion substep | Select logical deletion constraints, including structural overlap accounting. It does not resize tensors or remove modules. |
| Compensation substep | Solve for surviving parameters while constraining the deletion set to zero. |
| Cleanup step | Install solved values and logical deletion masks, canonicalize where applicable at fixed shapes, and update accounting. This operation is inside a substep, not another evaluated step. |
| Canonicalization | Function-preserving algebraic parameter rewrites, including zeroing irrelevant coefficients, folding constants, changing bases and combining contributions. Model graph and tensor shapes stay fixed. |
| Compaction | Function-preserving physical changes to representation and execution: remove unused dimensions/heads/operations and choose dense/sparse storage and kernels on a separate inference copy. |

Evaluation means reporting loss, optional validation, and resource measurement at step boundaries. Curvature estimation and method-internal candidate scoring can also require data passes; those are not reporting evaluations. A substep can select many deletion actions before one compensation solve per changed curvature block. These operations remain coupled in code; naming them does not add separate deletion/compensation frequency settings.

Internal pruning keeps the original architecture and tensor shapes. Logical deletion is represented by actual zero coefficients and constraint/live masks; canonicalization can also change surviving values, for example by folding a constant into a bias. Imposing constraints and compensation may change the function; canonicalization preserves the resulting function. Logical removal percentages describe this parameterization, not its allocated storage.

At each evaluated step, including step 0, loss and validation use the pruning state. When resource evaluation is enabled, a separate inference copy is canonicalized at fixed shapes, physically compacted, checked against the source output and measured. Compacted modules never return to curvature/scoring/compensation, subsequent pruning steps, rollback snapshots or bare model checkpoints. `nnprune/canonicalize/` owns algebraic rewrites; `compaction.py` and `attention_compaction.py` own physical representations. The pruning function is fixed before compaction chooses its execution.

With `module_curvature=false`, the order is **run → step → substep → scoring → deletion → compensation → cleanup**. Curvature is estimated before the first substep and refreshed between substeps when `substep_curvature=true`. With `module_curvature=true`, insert a parent-module loop between step and substep: finish all substeps for that module, then estimate and prune the next module. Evaluate after the full step, not after each module. Module processing order, curvature approximation and budget allocation are distinct concepts; the implementation currently requires `scope=local` for module curvature.

```bash
forge run benchmark=opt branch=pruning branch.candidates=weights schedule=single_step schedule.target=0.5 branch.substeps=16 branch.substep_curvature=true
forge run benchmark=opt branch=pruning branch.candidates=both schedule=multi_step schedule.step_size=0.1 schedule.target=0.9 branch.substeps=16 branch.substep_curvature=true
```

Historical config names, labels and experiment comparisons are translated only in [`pruning/compat/`](pruning/compat/). Its Hydra aliases let existing Singular/submodular commands resolve to the current method without retaining separate algorithms. Unsupported retired behavior is rejected when executing; archived results remain readable without rewriting them. The `handoff/` bundle is a historical snapshot.

## Methods

There is one internal method, `branch=pruning`. Its `branch.candidates` setting controls what enters each deletion ranking:

| Candidates | Behavior |
| --- | --- |
| `weights` (default) | Individual parameters, including biases; the former Singular algorithm |
| `both` | Individual parameters and structural conditions, with unique removal gains; the former submodular algorithm |
| `structure` | Structural conditions only |

All modes use K-FAC model-reference damage and full AXB compensation. These are mandatory operations, not configuration alternatives. Old Joint, Classic, spread scoring, label-based scoring and uncompensated pruning have been retired.

Shared settings are defined in [`conf/branch/pruning.yaml`](conf/branch/pruning.yaml):

| Setting | Values | Meaning |
| --- | --- | --- |
| `scope` | `global` (default), `local` | One model-wide deletion budget, or a separate quota per solve unit. Compensation remains independent per curvature block. |
| `module_curvature` | `false` (default), `true` | With local allocation, estimate each parent module after earlier modules have been pruned. |
| `embedding_head` | `true` (default), `false` | Include token embeddings and the vocabulary head as scalar candidates. Tied weights form one block and count once. Requires scalar candidates. |
| `moduel_damage` | `sum` (default), `constraint` | Sum singleton costs over the remaining structural cut, or price each condition jointly. Applies to structural candidate modes. |
| `constraint_patterns` | `attention` (default), `basic` | Include the finite attention identities described below, or only coordinate-zero conditions. Applies to constraint damage. |
| `substeps` | integer ≥ 1 | Divide each evaluated step into scoring, deletion, compensation and cleanup cycles. |
| `substep_curvature` | `false` (default), `true` | Re-estimate curvature between substeps. Requires more than one substep. |
| `factor_backend` | `memory` (default), `streaming` | Keep factors in memory, or estimate them per parent module on an unchanged model and spill them to disk. |
| `estimation.*` | | Calibration sample, likelihood, variance, A/B damping and precision. |
| `options.cg_*` | | Compensation residual tolerance, iteration limit, and stopping by residual or predicted-damage improvement. |

Biases always participate in scoring, deletion and compensation. Structural gains subtract previously freed bias slots that may be reused by constant folding. Such slots offer no additional removal gain in the current selection; after installation, actual nonzero values determine retention, and reused biases are scoreable again in the next substep. Planning conservatively assumes a nonzero folded offset where compensation could produce one; final accounting uses the actual folded result. A row cut leaves its bias free for compensation before folding its constant output. The former `branch.affine` switch is removed; archived frozen-bias results retain their historical labels.

The comparison grid uses global allocation with module curvature disabled. Its 8-substep configurations refresh curvature between substeps; 1-substep configurations estimate it once per evaluated step.

A solve unit is one affine module for `weights`, or a canonical group (MLP chain, gated MLP or attention block) for structural candidate modes. Local quotas therefore have different granularities across candidate modes. Global selection compares candidates across all solve units before installing their updates.

`weights` ranks singleton OBS costs `0.5 w² / (B⁻¹ᵢᵢ A⁻¹ⱼⱼ)` and selects a quota threshold. Structural modes additionally account for everything canonicalization frees. Sum damage discounts selected scalar parameters from affected structural cuts; selecting a structure retires covered parameters. All alternative conditions remain available, including nested attention heads and dimensions. Each changed curvature block receives one converged compensation solve.

Structural modes install canonicalization during cleanup. The weights-only model keeps its own deletions and separately reports `canonical_removed_percent` from cleaning a copy. Deployment compaction also acts on a separate copy. Initially zero coefficients do not count as new removals.

With `branch.moduel_damage=constraint`, each condition is priced jointly: selected rows (optionally leaving the bias free) or selected columns must become zero. Its selector Jacobian is implicit, so no dense constraint matrix or parameter-square Fisher is constructed. For constraints selecting coordinates D, compensated damage is `0.5 theta_D.T @ inverse((F^-1)[D,D]) @ theta_D`. Prices are joint within each condition, computed once per scoring substep, then frozen: they are not conditional marginal costs given previously selected actions, and partial overlap does not subtract singleton scores. Gains still count only new removals, and satisfied conditions still trigger free canonicalization. Factors exclude completely dead rows/columns but approximate arbitrary pre-existing holes, as in singleton scoring; final masked compensation enforces all old and new deletions.

[`nnprune/structures.py`](pruning/nnprune/structures.py) defines each `Structure` as one canonicalization effect with an array of sufficient `conditions`. It owns the parameter footprint and the removal/folding operation; conditions own only the parameter changes needed to satisfy them. Each condition gets its own damage value and inherits its structure's reward, including existing net bias-slot accounting. Fan-in removal and fan-out removal are separate effects: the former folds the constant contribution, while the latter removes a disconnected neuron. The current conditions are `ZeroCondition` selectors. Selection imposes the chosen condition before compensation; automatic MLP, gated-MLP and attention cleanup calls these same effect definitions when their conditions become satisfied. Cleanup still runs after compensation within each substep, before step evaluation.

Conditions with the same footprint share an internal ranking entry as an optimization; their individual prices and selected condition remain distinct. This preserves the existing member and alternative tie order. Adding a copy of an existing condition to its structure reproduces the same behavior; no new scoring or cleanup implementation is required:

```python
from dataclasses import replace

same_effect = replace(structure, conditions=(*structure.conditions, replace(structure.conditions[0])))
```

| Canonicalization pattern | Alternative linear constraints priced separately |
| --- | --- |
| Ordinary hidden neuron | Incoming weight row zero (bias left free for folding), or outgoing column zero |
| Gated MLP channel | Gate row zero, up row zero, or down column zero |
| Attention value/output dimension | V input row zero (bias left free when present), or output-projection column zero |
| Attention query/key dimension | Full Q row zero, or K input row zero with its redundant bias left free; rotary models constrain each paired set of rows together |
| Attention head | All V input rows for the head zero, or all corresponding output-projection columns zero; cleanup also frees Q/K |

Only forced coordinates are charged; biases and paired parameters removed by exact cleanup contribute to net gains. Attention key-bias removal remains unconditional exact cleanup, rather than a paid constraint candidate; constraint mode leaves that bias free while legacy sum mode retains its original full-key-row cut. The basic condition set contains no nonlinear, inequality, or infinite-limit moves.

```bash
forge run benchmark=berman branch=pruning branch.candidates=both branch.moduel_damage=constraint runtime.device=cpu
```

With `moduel_damage=constraint`, `constraint_patterns=attention` enables finite attention identities through the same global ranking. `constraint_patterns=basic` retains the preceding coordinate-zero candidate set; sum mode is unchanged. `CanonicalRewrite` owns an array of conditions and one canonicalization operation. A `FixedCondition` supplies concrete row/column assignments realizing an identity, including nonzero targets. Its initial price is the K-FAC quadratic with the remaining coordinates allowed to compensate. These constructions are feasible realizations, not global solutions of a nonlinear nearest-point problem.

The attention conditions cover complementary value/output subspaces (`OV=0`), one-coordinate rank reduction from either value/output factor, and, for OPT, uniform attention, query-only elimination, query-bias nullspaces and Q/K rank reduction. Head merging and cancellation now come from the optional sharing group below. Q/K basis changes and score-product identities are disabled under RoPE; value/output and identically parameterized head identities remain valid. Biases in the value projection are folded into the output bias before curvature estimation. Already-zero normalization scales make Q/K/V input columns constant and receive exact cleanup; normalization scales themselves remain outside the prunable parameter pool.

When a representation-changing rewrite reaches the front of the ranking, masked CG realizes its assignments, its canonicalization is applied to a temporary parameter state, and both the actual quadratic price and net removal count are checked before selection. Restored coordinates subtract from the reward. Such a rewrite can replace earlier deletion proposals in its solve unit, refunding their coverage, then reserves that unit for the rest of the substep. This prevents incompatible changes from invalidating the identity; ordinary scalar and zero-cut selections continue elsewhere. Coordinate masks are rebuilt after a basis change. No calibration-activation saturation conditions or infinite-valued parameters are used. Identities and rewrites are algebraically function-preserving after the condition is realized; numerical factorizations have ordinary floating-point roundoff.

The `sharing` config group controls equality candidates. It defaults to `{}`: absent granularities propose no pairs. Each present key takes `local` or `global`:

| Key | Object X or Y | Local pairing boundary |
| --- | --- | --- |
| `parameter` | One scalar, including biases | One affine module |
| `row` | One affine row, including its bias | One matrix |
| `column` | One affine column, including the bias column | One matrix |
| `matrix` | The complete affine matrix `[W,b]` (or W without a bias) | The containing module, such as an attention or gated-MLP block |
| `neuron` | Incoming row and bias of an ordinary MLP neuron | One hidden layer |
| `head` | The Q/K/V affine projections computing one head, before its output projection | One attention block |

`global` enumerates every compatible pair in the prunable parameter pool across the model; shapes must match. This does not add normalization or positional parameters to that pool. Global pairs require global budget allocation and `module_curvature=false`. Equality candidates require `branch.candidates=both|structure` and `branch.moduel_damage=constraint`. In structure-only mode, embedding/head blocks need parameter, row, column or matrix sharing; otherwise set `branch.embedding_head=false`.

```bash
forge run benchmark=berman branch.candidates=both branch.moduel_damage=constraint +sharing.neuron=local
forge run benchmark=opt branch.candidates=both branch.moduel_damage=constraint +sharing.head=local +sharing.matrix=global
```

An equality condition is `X-Y=0`; it leaves their common value free. Matrix-free curvature solves price each condition once per scoring substep. Plain equality candidates keep those prices during selection; only gains and compatibility change. Transitive ties and zero deletions accumulate, then one joint compensation per connected component enforces them. The common value is not fixed to an arithmetic mean. Pair enumeration is exhaustive, without a hidden nearest-neighbor filter or candidate cap; scalar/global configurations are quadratic in the number of eligible scalars and can be impractical.

Plain sharing does not reserve solve units. Candidates touching coordinates owned by pending canonicalization or folding are excluded; overlapping equalities alone are compatible and their rewards are counted once. Representation-changing rewrites, including local neuron/head merging, head cancellation and basis changes, retain atomic solve-unit reservations. Selecting plain ties excludes those atomic rewrites in the affected units for the rest of the substep.

At subsequent scoring substeps, singleton ranking sums coordinate prices within each existing tied class; it does not compute new inverse diagonals of the equality-restricted Fisher. Zero-cut ranking retains its existing live-factor approximation. Final compensation jointly enforces all surviving ties and deletion masks; selection does not recompute the damage of accumulated plain sharing conditions.

Within the same hidden layer, equal neurons merge by summing their outgoing columns. Within the same attention block, equal Q/K/V heads merge by summing their output columns. Head cancellation uses the same Q/K/V equality plus a concrete opposite-output assignment. Across different inputs or layers, equality shares parameters without merging their computations. The preceding fixed-mean head candidates are removed.

Pruning still keeps the original graph and tensor shapes. Ties live in pruning-state metadata, persist through compensation and snapshots, and contribute independent-parameter savings once per equivalence class. Coordinates changed by a canonical rewrite can detach from a class; remaining equal members retain their sharing. Step rows record `shared_parameters`. Inference compaction can use shared block dictionaries for matrices, rows, columns or scalar values, counting both dictionaries and index tensors. It keeps dense/CSR storage when the dictionary would not save space. Row/column dictionaries reuse the corresponding linear computations, and embedding lookup gathers only requested entries. Dictionary execution can still introduce temporary allocations; the resource profiler measures them rather than assuming logical sharing is a memory or speed saving. Bare checkpoints retain the dense pruning state and sharing metadata.

`embedding_head=true` adds scalar candidates, not token-removal or residual-width structural moves. Normalization and learned positional embeddings remain outside the pool. Each vocabulary block uses diagonal vocabulary factors and dense hidden factors. For tied weights the quadratic sums lookup and output-head contributions, dropping cross-use and cross-vocabulary correlations. This tied-role sum is a project approximation, not an exact Fisher extension. Lookup frequencies and sampled output-gradient variances are accumulated without one-hot or vocabulary-square tensors. Damping is applied to each role's factors as for ordinary K-FAC. A generalized eigendecomposition of the two hidden factors supplies inverse products and singleton inverse diagonals without storing a dense block per token. Singleton prices, like the existing linear scorer, restrict fully dead rows/columns but approximate individual prior holes; masked CG enforces every deletion in compensation. Under module curvature an input/shared block is processed before decoder layers, and a separate untied output block afterward. Factor statistics use the same calibration, batching, seeds and token cap as decoder curvature. All candidate modes share this representation and unique-parameter accounting. Existing decoder-only results retain separate labels/configuration identity.

Baselines use the authors' pinned `native_*` programs, including Berman's six schemes. Internal baseline copies and ranking controls are retired. See [baseline definitions and setup](pruning/baselines/README.md).

## Configuration

| Config | Responsibility |
| --- | --- |
| `benchmark.*` | Model/data definition, split sizes, seeds, model-specific method defaults |
| `branch.*` | Method settings (`candidates`, `scope`, ...); `branch.options.*` holds algorithm settings, overriding `benchmark.methods.<method>` |
| `schedule.*` | Shared execution mode, final target, step size, and solver-call limit |
| `validation` | Enable or disable the paired validation gate, independently of the execution mode |
| `sampling.*` | Language-model calibration and evaluation sequence counts, contexts, seeds |
| `protocol.*` | Candidate selection, validation stopping, reporting cadence, final model saving |
| `runtime.*` | Device, CPU threads, external baseline interpreter; excluded from experiment identity |

`schedule=single_step schedule.target=0.5` requests a single step targeting 50% removal from the dense model. `schedule=multi_step schedule.step_size=0.05 schedule.target=0.5` retains each accepted step and works through cumulative goals of 5%, 10%, …, 50%. Fractions are relative to the run's original parameter denominator, not fractions of what remains. Methods can overshoot a goal when deleting a whole structure, or return an approximate target; actual removal and `target_reached` are recorded. Already exceeded intermediate goals are skipped.

`validation=true|false` is independent of this choice. When enabled, each completed step is checked against the original dense model using `protocol.rho` (default 0.05) and `protocol.n_sigma` (default 2); rejection restores the last accepted model and stops. When disabled, pruning continues to the requested goal, candidate exhaustion, lack of progress, or `schedule.max_steps`. Reporting does not accept or reject steps.

Each internal proposal reaches one evaluated step through its configured substeps. Internal runs default to multi-step execution; baseline presets default to one target. Native branches' `execution` and `sparsity` fields supply defaults to the shared schedule.

```bash
forge run benchmark=berman branch=pruning branch.candidates=both schedule=multi_step schedule.step_size=0.02 validation=true
forge run benchmark=berman branch=pruning branch.candidates=weights schedule=single_step schedule.target=0.5 validation=false
forge run benchmark=opt branch=native_sparsegpt protocol=paper schedule=single_step schedule.target=0.5 validation=false
```

The authors' language-model scripts cannot resume an arbitrary pruned checkpoint, so their native branches explicitly require single-step mode. Native Berman's own sweep supports multi-step execution with the same schedule settings. Paper evaluation has no per-example validation gate; use `protocol=default` with a supported native language branch when validation is needed.

The old `branch.schedule`, `protocol.selection_check`, `protocol.max_removed`, `protocol.max_steps`, `stop_mode`, fine/coarse spacing and implicit independent sweeps are removed. Use `schedule`, `validation`, and separate Forge experiments for different independent targets. Historical configs and results are not rewritten.

For OPT, `branch.options.modules` restricts the linear modules being pruned. Optional `branch.options.accounting_modules` selects the percentage denominator and must include those modules; it defaults to the pruning scope. For example, `modules="fc1,fc2"` with `accounting_modules=all` prunes only MLPs but measures removal against all transformer-block linear parameters.

For example, tune weights-only sampling without editing code:

```bash
forge run benchmark=opt branch=pruning branch.candidates=weights sampling.calibration_sequences=16 sampling.b_sequences=16 sampling.heldout_sequences=32
forge run benchmark=opt branch=pruning branch.candidates=weights schedule=multi_step schedule.step_size=0.05 schedule.target=0.15 protocol.save_model=true
```

Language-model sampling controls:

| Purpose | Count | Context | Seed |
| --- | --- | --- | --- |
| A / activation estimation | `sampling.calibration_sequences` | `sampling.context` | `sampling.seed` |
| B estimation | `sampling.b_sequences` | `sampling.b_context` | Same calibration pool |
| Validation acceptance | `sampling.selection_sequences` | `sampling.selection_context` | `sampling.selection_seed` |
| Independent reporting | `sampling.heldout_sequences` | `sampling.heldout_context` | `sampling.heldout_seed` |

OPT defaults to full 2,048-token contexts. A and B use independently sized prefixes of one calibration pool. `sampling.b_tokens=0` uses every valid gradient position: 128 sequences give 262,016 positions per module. A positive value explicitly caps gradient positions. `sampling.evaluation_batch_size` controls language-loss batching. Local supervised benchmarks use their configured example splits instead of these sequence settings.

`sampling.b_batch_size` and `sampling.activation_batch_size` control Fisher-backward and module activation batches, respectively; both default to 1 to bound memory use. Increasing them changes batching, not the sequence budget or token cap. `sampling.b_checkpoint=true` recomputes decoder layers during the Fisher backward instead of storing their activations: same factors, about 9 GiB less on LLaMA-7B at 2048 tokens, one extra forward per sequence. `runtime.threads` caps PyTorch CPU parallelism (default 8); more threads can help full contexts and hurt small operations, so utilization alone is not a speed measure. B estimation accumulates covariances in `estimation.dtype` on the model device and stops backward propagation before the earliest requested block.

`sampling.refresh` belongs to curvature: `fixed` (default) gives every curvature estimate the same calibration sample; `estimate` draws a fresh one for each estimate (each step, each layer under module curvature, each substep with `substep_curvature`), with seed `sampling.seed + draw index`. On language benchmarks curvature always uses the whole sample, sized by `sampling.calibration_sequences` (`estimation.n` is for supervised problems). Without module curvature, K-FAC factors come from one snapshot of the accepted model at the start of each step, and again between substeps when requested. Selection and reporting windows remain fixed throughout a run.

C4 sampling uses the first English training shard, chooses documents with replacement, rejects short documents, and draws contiguous windows. The shard loads once per process. Separate seeds do not guarantee document-disjoint samples; current C4 reporting uses training-shard windows, not the official validation split. Every result records its actual split metadata and calibration seeds. Historical results retain their original settings.

`validation=false` skips validation evaluation and its data loading on OPT. Calibration seeds advance only at curvature estimates according to `sampling.refresh`; reporting windows remain fixed.


Reporting runs every `protocol.reporting_every` steps, default 1; 0 reports only the dense model and final accepted endpoint. Standard errors use sequence means. `protocol.save_model=true` (default) saves every reported model, including the dense reference and rejected reported steps, in the run's `checkpoints/point_*.pt`. Each curve row links its `model_artifact`; the top-level link identifies the accepted endpoint. Native baselines save their plotted models in their pinned environments, including every point in Berman's sweep. Set `protocol.save_model=false` to disable model saving.

Checkpoints contain the full pruning model, preserving resized modules and shared tensors, plus structural masks for internal methods and point metadata. They are independent of CSR or other inference representations, so saved points can be compacted and measured again without rerunning pruning. They omit curvature factors and optimizer state. Load trusted artifacts with `pruning.checkpoints.load_checkpoint(path)` and use its `model` entry; native artifacts require the original pinned environment and model classes on `PYTHONPATH`. Run configs and results remain alongside the checkpoints. Existing results and already-running processes are not retroactively checkpointed.

`python -m pruning.sweeps inventory` lists the comparison grid; execution creates fresh runs unless `--reuse` is explicit. Queue completion requires every reported point to link a nonempty model artifact and all requested targets to be present. Loss-only historical results remain available for plots but do not satisfy this requirement. Cleanup-based coefficient runs also require `bias_bookkeeping=folded-v1`; archived runs using blanket bias protection do not satisfy the updated algorithm, and new curves are labelled `net folding gains`. Saving/profiling/compaction settings do not distinguish pruning configurations when reusing bare models. The authorized grid retains its experiment parameters and launch priority; refactoring does not authorize reruns. Jobs waiting for GPU memory allow lower-priority jobs that fit to proceed.

## Code layout and artifacts

```text
train.py                 Hydra + Forge lifecycle
pruning/compat/         Historical config/result/label translation, Hydra aliases, native library shims
pruning/runner.py        Resolve configs; construct model adapter and method
pruning/engine.py        Shared step/evaluation/acceptance/rollback loop
pruning/models/          Model loading, state snapshots, split evaluation, accounting
pruning/methods/         Unified candidate selection; kfac.py owns curvature, budgets, compensation and cleanup
pruning/nnprune/         Tensor solvers, canonicalization, shared tensor packing/hooks, local model primitives
pruning/nnprune/structures.py Canonicalization effects and their sufficient conditions, shared by selection and cleanup
pruning/data.py           Shared language-data sampling
pruning/evaluation.py     Shared losses, batching, paired statistics and candidate ranking
pruning/results.py        Scientific curves, step details and checkpoint links; scalar logs go through Forge
pruning/checkpoints.py    Atomic model saving and loading, independent of compaction
pruning/baselines/        Pinned authors' programs, evaluation and artifact integrations
conf/                    All experiment presets
sources/                 Reference papers, original notes, and archived original code
outputs/                 Runs, caches, checkpoints, figures, historical reports
```

Forge owns process isolation for internal grid experiments. Project subprocess calls launch the authors' external baseline programs, inspect their pinned environments, or query GPU availability; there is no project worker or per-method argument parser.

On this machine, bulky output entries (`outputs/xps`, caches, environments, vendor code and checkpoints) are symlinks into `/mnt/storage/simonelusetti/pruning/outputs/`. Keep the Git-tracked `outputs/plots` and `outputs/reports` directories local. Experiment paths and commands remain the same; new checkpoints go to the storage disk.

`models/base.py` owns fixed-shape pruning state and canonicalization; `models/mnist.py` owns MNIST's sampling, supervised evaluation and split definitions. `methods/kfac.py` supplies curvature batches to the pruning method: module curvature estimates each parent module just before pruning it; snapshot mode estimates all factors before any pruning.

New internal OPT runs count decoder-linear weights and biases in a shared denominator; zero biases already present in the dense model are not credited as pruning. Historical CPU baseline artifacts used a weights-only sparsity field and retain that accounting.

Each run writes scientific data in `result.json`: `curve` contains evaluated points and `steps` contains in-progress pruning details (`module_updates` identify their module and substep). `stop_index` identifies the retained curve point; rejected points remain in the curve. Each reported row links its saved model through `model_artifact`. Forge owns run status, full configuration snapshots, scalar logs and final metrics. Compatibility readers derive the older endpoint/summary fields instead of storing copies.

Forge's `on_finish` command automatically refreshes the run's setting under `outputs/plots/{old,new}/<setting>/` after a successful run. The default `[python3, pruning/plot_results.py]` is resolved by `train.py` to the current interpreter and an absolute script path before Forge changes directories. Set `forge.on_finish=null` to disable it, or supply a different command argument list. The command is excluded from experiment identity; plotting failure does not change a run's outcome.

Single-step runs have one step. Multi-step runs retain accepted changes until their final goal or a stopping condition. Both use the same optional validation gate, result recording and rollback. New results use schema 9; their schedule and validation settings come from Forge's config snapshot. The canonical loss fields are `heldout_*` and `selection_*`. A terminal completion marker is written only for already-running legacy launchers; current readers use Forge status.

`pruning/compaction.py` owns physical inference representations; `pruning/profiling.py` owns their evaluation. Every new curve point, including the dense reference, records `inference`. Its explicit preparation pipeline calls `canonicalize_model` on a temporary CPU copy, then calls `compact` to shrink modules and select weight storage. The default `compaction=csr` exports eligible linear and embedding matrices as CSR only when values plus indices use fewer bytes than dense storage. Shared weights remain shared: a tied embedding and output projection reuse one CSR storage module, with sparse lookup and sparse matrix multiplication for the two roles. Unsupported device/dtype combinations retain dense execution with a recorded reason. OPT/LLaMA attention compaction removes unused heads and Q/K or V coordinates independently, grouping heads with matching widths for execution. Residual widths retain their original layout. `compaction=dense` selects dense execution after the same preparation and shrinking; `compaction.structural=false` disables inference-copy canonicalization and structural shrinking, retaining only the selected storage backend. Backends register in `compaction.BACKENDS` and return a model plus representation metadata; custom matrix modules expose `inference_flops(inputs)` to the independent profiler.

Attention export lives in `pruning/attention_compaction.py`, independently of dense/CSR weight storage. It preserves the original score scaling and RoPE frequency indices, removes constant-value heads into output offsets, skips Q/K projections for uniform or constant-query attention, and uses prefix averages for unmasked causal uniform attention. Equal temporary Q/K/V widths retain fused SDPA eligibility; any padding counts as executed work. The maintained scope is uncached OPT/LLaMA self-attention with equal Q/K/V head counts; grouped-query or custom attention modules retain their original implementation. Compacted attention rejects KV caching and attention-map reconstruction explicitly. Its metadata records removed heads and projection coordinates. Library-version calling conventions live under `pruning/compat/`.

`profiling.batch_size=1` fixes the inference workload; language context is the setting's held-out context, caching is disabled, and `profiling.dtype` defaults to the benchmark dtype (float32 for MNIST). Measurements use actual executable matrix shapes or CSR nonzeros, at two FLOPs per multiply-add, including attention products and the vocabulary head. `matrix_flops` excludes pointwise operations and uses dense-equivalent attention products; it is computational work, not latency. Operation counting and memory tracing use separate forward passes, since recording shapes can retain intermediates. `model_bytes` includes unique parameter/buffer storage and sparse indices. `peak_memory_bytes` adds fixed inputs and peak traced PyTorch allocations; CUDA resident allocations are attributed through allocator snapshots so alignment padding is included. Outputs and transient allocator-visible workspaces are included; pruning state, persistent library caches, profiler bookkeeping, CUDA context and allocations outside PyTorch are excluded. This is inference tensor memory, not process RSS or machine-wide GPU usage. Measurements record the compaction/profiling implementation fingerprints, PyTorch version, output dtype and attention implementation.

The pruning model is offloaded while its inference copy is measured, then restored on its original devices. Export does not write model checkpoints or change pruning state or RNG states. Compacted outputs must agree with the unconverted copy on the same fixed input; tolerances default by dtype and can be set with `profiling.rtol`/`profiling.atol`. Profiling failures are recorded without discarding pruning results. `profiling.enabled=false` disables export and measurement. Native paper launchers observe the final live model in the authors' environment; Berman's evaluation wrapper measures every sweep point. Their pruning, native metrics, and pinned source repositories are unchanged.

[`pruning/plots.py`](pruning/plots.py) draws three line charts per setting: `comparison.png` plots held-out loss increase against total model parameters removed, `memory.png` against peak inference memory saved (%), and `operations.png` against matrix operations saved (%). The default plot command separates the Singular/submodular grid into `old/` and `new/`: `old` includes 1 or 16 substeps; `new` includes the current 1 or 8 substeps. Both use single-step targets from 10% to 90% and multi-step runs with 10% steps to 90%. `old` selects the preceding local/module-curvature configuration without embedding/head pruning and with legacy folding accounting; `new` selects global allocation without module curvature, with bias scoring, embedding/head pruning enabled and corrected folding accounting. Classification uses configurations, bookkeeping metadata and the `attention-constraints-v1` generation marker, not execution dates. The same saved baseline curves appear in both generations. Other historical internal-method configurations remain saved but are excluded from these grid plots. Future matching runs appear in their generation automatically; missing points are not rerun by plotting.

Resource savings are `100 × (1 − compacted / untouched-model measurement)`: 0% is the full model, 50% uses half its memory or operations, and negative values indicate an increase. The dense reference must match the workload, runtime, measurement implementation and representation policy; points without a compatible reference are omitted. Works sharing a model/evaluation setting share plots whatever their calibration. A multi-step method draws its latest run; single-step runs join into one curve from runs sharing the newest run's configuration. Resource curves use successful per-point measurements with a consistent workload; historical percentages and old endpoint timings are not substituted for missing measurements. The general plot reader still supports native baseline results, normalized against `bare_inference` so additional projections and duplicated weights count as overhead. Concurrent hooks serialize plot updates and replace images atomically.

```bash
forge grid --subprocess benchmark=berman --run branch.candidates=weights --run branch.candidates=both
forge metrics benchmark.name=berman
forge artifact 'result.json'
python3 -m pruning.plot_results                          # every setting; or one: opt-125m_wikitext2_2048
python3 -m pruning.plot_results opt-125m_wikitext2_2048 --include-running
python3 -m pruning.plot_results --generation new          # updated grid only
python3 -m pruning.plot_results --run outputs/xps/<experiment>/<run>
```

Plotting reads the current `curve` result schema; older `history` results are not drawn. Historical static figures and the [supervisor report](outputs/reports/supervisor_progress.md) remain under `outputs/`; their descriptions reflect the implementation at the time they were written. Pre-Forge results were not imported where exact configuration and artifact provenance could not be reconstructed.

All x axes increase left to right. Lines follow pruning-target order; equal savings can stack loss values vertically. Weights-only variants use cool blues, purples and teals; structural modes use warm reds, oranges and golds; baselines use black and gray. Each candidate mode's legend shows only settings that vary among its curves actually drawn in that figure; shared settings such as K-FAC, candidate type or calibration disappear. Varying boolean settings show explicit on/off values. A candidate mode with one curve uses its header as the legend entry. Full run labels and saved configs remain intact. Square markers indicate multi-step curves and circles indicate single-step curves. CUDA memory comparisons use allocator-based accounting when available, omitting earlier logical-storage measurements instead of joining incompatible counters.

The authorized Berman/OPT grid is launched explicitly with `.venv/bin/python -m pruning.sweeps all`. It creates 111 fresh runs: 80 Singular/submodular jobs (1/8 substeps, both schedules), 11 native Berman jobs, and 10 each for native SparseGPT and SliceGPT. Submodular uses constraint scoring with attention patterns. The nine multi-step jobs run before any single-step job, even when waiting for GPU memory. Native baseline algorithms retain their own iteration schedules; the substep setting is not applied to them. Every evaluated model is saved and profiled. `inventory` only lists jobs; `--reuse` explicitly opts into reusing complete matching saved curves. Creating `outputs/sweep.stop` stops the queue after its current experiment; remove that marker only when authorizing another launch. Full reruns validate newly created run artifacts, not previous completions.

Sweep admission retains GPU-memory gating, priority and stop-file policy. Forge handles configuration composition, run/artifact discovery, process isolation (`grid(..., subprocess=True)`) and execution outcomes. The project still validates requested curve targets and model artifacts before considering a run reusable. Reuse compares saved configuration values, preserving historical discovery across Forge signature changes; raw signatures are not regenerated. `forge.attach=true` instead selects the latest done run under the current exact signature, without the sweep's scientific completeness checks.
