# Codebase map and simplicity audit

The project asks whether choosing structures can prune a model more effectively than choosing individual weights. It needs one internal pruning method, comparable published baselines, loss evaluation and honest resource measurements. A general model compiler or experiment framework is outside that goal.

`requirements.txt` fetches the pinned Forge dependency without a sibling checkout. `pruning.prepare` downloads or checks the maintained benchmark inputs without running a model or experiment; the root README and migration guide describe clean-machine setup.

This map covers maintained code. Read the [execution flow](#execution-flow-and-layout) and [audit](#does-all-of-this-need-to-exist) first; the tables are a lookup guide to each file and its internal responsibilities.

## Execution flow and layout

`train.py` → `runner.run_experiment` → model adapter + `runner.Pruner` → `runner.run_path`.

The runner owns step/substep scheduling. A structural substep calls `scoring.score` → `ranking.rank` → `compensation.compensate` → `canonicalization.canonicalize` → `state.install`. Ranking receives captured tensor context and precomputed costs and returns the selected requirements. The runner supplies each connected solve component to compensation, then explicitly canonicalizes and installs its returned values. `ParameterSnapshot` carries captured tensors and topology across these boundaries; it contains no model adapter or configuration.

The weight-only path uses `score_weights` and `rank_weights` in the same phase modules. It scans score tensors in chunks and returns threshold-selected masks without constructing a model-wide constraint snapshot. Both paths use the same compensation and cleanup operations. Compensation has one residual-based convergence rule. Targets count the selected pruning pool; plotted removal counts all unique parameters in the full model.

At evaluation, loss uses the pruning model. `profiling.measure_model` makes a separate copy, canonicalizes it, physically compacts it, verifies its outputs and measures resources. The next pruning step continues from the original pruning state. Bare checkpoints also contain that state, never the compacted copy.

Baseline profiling passes no compaction policy: it measures the authors' native representation without project cleanup, shrinking or sparse conversion. Saved native checkpoints can be remeasured without repeating pruning.

```text
pruning/
├── runner.py               setup and step/substep coordination
├── state.py                model access, masks and installation
├── scoring.py              individual candidate damage
├── ranking.py              selection and interaction bookkeeping
├── constraints.py          equalities and requirement propagation
├── compensation.py         constrained quadratic solves
├── canonicalization.py     fixed-shape algebraic cleanup
├── evaluation.py           predictive metrics
├── profiling.py            inference verification and measurement
├── candidates/
│   ├── structures.py       structural requirements and effects
│   ├── attention.py        finite attention identities
│   └── sharing.py          sharing candidates
├── curvature/
│   ├── kfac.py             K-FAC estimation and metric
│   ├── vocabulary.py       vocabulary approximation
│   └── solve.py            shared metric linear algebra
├── compaction/
│   ├── compact.py          physical transformation coordination
│   ├── sparse.py           sparse execution and storage accounting
│   ├── attention.py        smaller attention execution
│   └── sharing.py          dictionary storage and execution
├── models/                 model adapters and shared discovery
├── baselines/              pinned author-program adapters
├── compat/                 supported library and native calling conventions
└── data/results/checkpoint/plot/sweep utilities listed below
```

Each package has multiple distinct implementations. Single-stage implementations remain individual files; package markers contain no dispatch machinery.

## Pruning phases and mathematics

All paths below are relative to `pruning/`.

| File | What it implements internally |
| --- | --- |
| [scoring.py](pruning/scoring.py) | `score` prices structural, finite attention and sharing candidates from a `ParameterSnapshot` snapshot, stored factors and explicit phase settings. `ScoredCandidates` carries the snapshot, solve units, scalar prices, structural alternatives, joint prices, rewrites and whether scalar candidates are enabled. `parameter_costs` handles scalar prices and existing ties; `constraint_costs_for`, `conditioned`, `blocks` and `structure_costs` calculate zero-cut prices. `subspace_assignment` realizes curvature-minimal targets for declared attention subspaces; `fixed_cost` and `equality_cost` own finite/equality pricing. Sharing proposals are grouped by scope to reuse curvature preparation, then restored to their original tie order. `score_weights` writes chunkable weight-only scores. Scoring never reads a model, pruning-state object or full configuration. |
| [ranking.py](pruning/ranking.py) | `rank` creates the selection ledger and returns chosen original-coordinate requirements. `Ranking` compares damage per additional removal, updates a heap and affected entries, resolves feasibility and implications through `Resolution`, and batches scalar choices. `Remaining` caches active coordinates, masked prices and the row/column costs and counts that ranking actually queries. `kth` finds thresholds over chunks without concatenation. `rank_weights` returns threshold-selected weight masks. Ranking receives no model, full configuration or curvature object. |
| [constraints.py](pruning/constraints.py) | `Part` addresses coefficients; `Equalities` implements equality classes, feasibility, projection, independent-parameter discounts and detachment after coordinate changes. `retained`/`removed` validate ties and count logical removals; `closure`, `connected` and `connected_units` determine scope. `Resolution` owns selection requirements captured from a tensor snapshot. `propose` propagates assignments, rejects contradictions, previews conservative cleanup gain and detects implications; `accept` records choices. Preview values and uncertainty masks are temporary; only requirements, resulting activity and gain survive in candidate proposals. `count_removed` and `constraint_rank` support gain and implication calculations. No subset search or joint repricing occurs during selection. |
| [compensation.py](pruning/compensation.py) | `compensate` receives a metric, reference/target tensors, free masks, equalities and solver settings; it returns compensated values and predicted damage. It neither reads nor installs model state. `masked_cg` enforces requirements, checks convergence and refines low-precision solves when needed. The metric owns precision conversion; compensation does not instantiate K-FAC. `damage` evaluates the quadratic change. |
| [state.py](pruning/state.py) | `PruningState` owns affine tensor access, live/deletion masks, ties and logical removal accounting. `capture` produces a `ParameterSnapshot` snapshot containing values, masks, fans, topology and ties; native-precision activity is retained before casting. `install` writes an explicit canonicalization result and updates masks/ties, including selected fixed coordinates. `account` updates counts and checkpoint metadata; `removed` reads realized logical removal. State has no configuration, candidate-selection policy, curvature construction, solver or scheduling. |
| [canonicalization.py](pruning/canonicalization.py) | One fixed-shape cleanup engine. `CanonicalState` tracks values, known/unknown coordinates, activity and changed/retired coordinates; its operations zero, add, rotate and fold. `compose` aggregates computation merges, routes effects to surviving heads and combines certified reductions. `basis`, `intersection` and `reduce_pair` do subspace arithmetic. `cleanup` applies enabled rules until stable. `canonicalize` handles tensor dictionaries; `canonicalize_model` handles inference copies. `count_removed` measures additional logical cleanup on copies without changing pruning state. |
| [candidates/structures.py](pruning/candidates/structures.py) | `ParameterSlice` describes a footprint; `ZeroCondition` supplies sufficient zero requirements; `Structure` owns their common cleanup/folding operation. Factories and `structure_pool` assemble neurons, gated channels, attention coordinates and heads for scoring and cleanup. `solve_units` represents each solve unit with its module names and attention groups; `condition_groups` preserves footprint grouping and tie order. `Assignment`, `FixedCondition`, `Rewrite`, `Merge`, `Bilinear` and `QueryBias` describe requirements/effects. These definitions do not price candidates. |
| [candidates/attention.py](pruning/candidates/attention.py) | `attention_rewrites` declares finite attention subspace requirements, uses scoring's assignment factory to realize their targets, and supplies certified basis-reduction effects: uniform or constant attention behavior, query-bias identities and score/value null directions. `_basis` and `_split` construct the identity subspaces. It does not infer extra deletions from small singular values of model weights. |
| [candidates/sharing.py](pruning/candidates/sharing.py) | `EqualityCondition` supplies equality geometry (`difference`/`adjoint`) and device conversion. `objects`/`rewrites` enumerate enabled parameter, row, column, matrix, neuron or head pairs and head cancellation from a tensor snapshot. `Object` records a matching view and computation context. Pricing belongs to scoring; persistent equality machinery belongs to constraints. This module imports neither solvers nor scoring/curvature implementations. |
| [curvature/kfac.py](pruning/curvature/kfac.py) | `kronecker_factors` collects activation/output-gradient moments using hooks and DataLoader batches, handles separate activation/gradient samples and damping, and delegates vocabulary statistics. `KFAC` supplies products, inverse diagonals, restricted inverses, preconditioning and precision conversion; `inverse` constructs restricted factor inverses. `load_metric` constructs a live-restricted metric from stored factors and explicit masks/device. It does not choose calibration refresh timing. |
| [curvature/solve.py](pruning/curvature/solve.py) | `project_null` realizes a chosen null subspace with minimum metric change. `conjugate_gradient` and chunked `dot` are shared metric linear-algebra operations used by scoring and compensation. They accept explicit tensors/metrics, without configuration, models or phase scheduling. |
| [curvature/vocabulary.py](pruning/curvature/vocabulary.py) | `VocabularyStatistics` accumulates role-specific moments; `VocabularyCurvature` implements their approximate metric, inverse diagonal and preconditioner without constructing a vocabulary-sized dense Fisher matrix. `damp` applies factor damping. Model discovery and tied-weight views are in `models/vocabulary.py`. |

Canonicalization has explicit timing: extended attention preparation before a step; previews on copied tensors during selection; actual cleanup after compensation in each structural substep; and inference-copy preparation before compaction. Weight-only pruning retains its existing logical-deletion behavior and separately reports extra canonical removals.

## Models, data and loss

| File | What it implements internally |
| --- | --- |
| [models/structure.py](pruning/models/structure.py) | `discover` identifies linear/activation chains, gated MLPs and supported OPT/LLaMA attention groups, including constant inputs caused by zero normalization scales. `_traced_pairs` handles traceable functional activations; `independent_linears` guards exclusive use. `GatedGroup`/`AttentionGroup` record topology. `full`/`write` read and install an affine matrix including its bias column. Discovery does not canonicalize or physically shrink anything. |
| [models/vocabulary.py](pruning/models/vocabulary.py) | `VocabularyView` is a plain parameter view presenting embedding/output uses of one weight as one pruning block; it is not an executable PyTorch module. `vocabulary_modules` detects ties so a shared weight is counted and constrained once. |
| [models/base.py](pruning/models/base.py) | `TorchProblem` supplies snapshot/restore, affine access, cached topology discovery and logical parameter counts. Restoring preserves the metadata dictionary shared with `PruningState`. The short default `prepare` is an adapter hook. The adapter does not canonicalize tensors or decide pruning policy. |
| [models/mnist.py](pruning/models/mnist.py) | Defines the two-hidden-layer MNIST MLP, with Berman's SimpleNN or CHITA's bias-free MLPNet dimensions and checkpoint. Reads local MNIST IDX files and exposes `MnistProblem`. It owns deterministic disjoint test splits, training examples for curvature, inference inputs, per-example losses and classification metrics. `nonzero` supplies its initial/current count. |
| [models/language.py](pruning/models/language.py) | `LanguageProblem` loads supported OPT/LLaMA models/tokenizers from model/data settings and explicit scope/device options. It exposes selected affine blocks, calibration tensors, loss batches and inference inputs. Layer helpers and `parameter_count` define one scope for pruning and its target denominator; embeddings/head count once when enabled. `language_splits` builds internal validation/reporting windows. `prepare` loads the initial calibration draw; `draw(index)` loads a requested draw. The runner decides refresh timing and draw indices. No full experiment configuration is retained. |
| [data.py](pruning/data.py) | Loads C4, BookCorpus and WikiText/PTB token sources; constructs calibration and evaluation windows with the requested seeds, offsets and contexts. Separate source loaders reflect actual dataset layouts. |
| [evaluation.py](pruning/evaluation.py) | `prediction_loss` computes categorical classification or Gaussian regression loss; `auto` selects categorical and there is no separate binary likelihood. `supervised_losses` and `language_losses` collect per-example/per-sequence losses. `classification_metrics` computes classification summaries. `loss_change` gives paired loss differences and uncertainty; `tensor_batches` creates a deterministic DataLoader. These routines measure loss, not resource costs. |

## Physical inference representation

| File | What it implements internally |
| --- | --- |
| [compaction/compact.py](pruning/compaction/compact.py) | `slim` physically slices canonicalized MLP/gated channels and delegates attention replacement. `compact` combines structural, dictionary and dense/CSR choices. `inference_copy` manages temporary copies, device restoration and RNG preservation; `replace_module` installs replacements. Backend dispatch has only the implemented dense and CSR choices. |
| [compaction/sparse.py](pruning/compaction/sparse.py) | `CSRWeight`, `CSRLinear` and `CSREmbedding` store/execute sparse weights while preserving supported aliases. `csr` checks runtime kernel support and only converts when storage decreases. `tensor_storage`, `storage_bytes` and `model_bytes` count unique dense/sparse storage, including indices and shared aliases. |
| [compaction/attention.py](pruning/compaction/attention.py) | `slice_linear` constructs smaller projections. `compact_attention` removes unused head dimensions and groups heads by execution needs. `HeadGroup` executes standard, uniform, constant-query or constant-value attention with the appropriate masks, rotary positions and original scaling. `CompactAttention` combines groups and returns the expected API tuple. `metadata` reports physical reductions. This module consumes canonicalized values; it does not own algebraic cleanup. |
| [compaction/sharing.py](pruning/compaction/sharing.py) | `compact_sharing` considers dictionary storage for affected equal matrices/rows/columns/scalars, including index cost and competing CSR size. `Dictionary` holds shared values; `SharedMatrix` performs embedding/linear execution, reusing row computations or summing equal-column inputs where possible. General scalar dictionaries reconstruct a matrix during execution. `index_dtype` chooses index storage. |
| [profiling.py](pruning/profiling.py) | `measure_model` coordinates copy → canonicalization → compaction → output verification → resource measurement. It records unsuccessful attempts and tries supported simpler representations. `verify_float64` rechecks failed FP32 comparisons; `ieee_matmul` controls TF32. `profile` counts matrix products and traces peak tensor allocations, honoring sparse-operation counts. `_resident_bytes`/`_ancestor` handle storage attribution and nested-event counting. `measure_problem` adapts internal model inputs; native wrappers call `measure_model` directly. Implementation fingerprints separate unlike measurements. |

## Execution, results and commands

| File | What it implements internally |
| --- | --- |
| [../train.py](train.py) | Hydra/Forge entry point: accepts current configuration names, starts a Forge run, calls the runner and finishes the run. The completion hook uses the active Python environment for plotting. |
| [runner.py](pruning/runner.py) | `validate`/`validate_pruning` check settings. `run_experiment` dispatches native baselines to their native runner; otherwise it creates internal adapters/methods and records scientific metadata. `label` formats internal descriptions. `Pruner` owns the step loop directly: solve-unit scheduling, factor preparation, quotas, calibration refresh and scoring → ranking → compensation → canonicalization → installation. A plain dictionary holds factors/scores for the current curvature scope on the model device. `targets` expands schedules. `run_path` evaluates step 0 and every later step, owns acceptance and rollback on rejection or exception, records held-out metrics at every point and requests bare checkpoints. Forge owns run status. |
| [results.py](pruning/results.py) | `Recorder` atomically writes `result.json`, records evaluated points/progress/failures, logs finite scalars through Forge and links checkpoints. Readers discover maintained runs through Forge, overlay saved resource profiles, and assemble matching comparison curves. `comparable` compares saved scientific settings without project-format translation; `saved_curve` checks completeness. CHITA tuning selects minimum validation loss per target. `current_generation` identifies the active pricing implementation for run metadata/reuse; `legend_settings` shows varying saved settings. Forge owns run status; the runner owns rollback. |
| [checkpoints.py](pruning/checkpoints.py) | `save_model` atomically saves a bare model, structure metadata and point metadata. `load_checkpoint` handles the PyTorch loading signatures used by maintained native environments. Kept independent of Forge so native subprocesses share the artifact format. |
| [paths.py](pruning/paths.py) | Central repository, output, cache, checkpoint and vendor locations. No execution logic. |
| [plot_results.py](pruning/plot_results.py) | Plot command and renderer together. `main` selects saved settings and serializes refreshes. `--paper` combines the existing parameter and memory axes into the two curated figures with a shared legend and Y axis. `plot` renders loss versus removal, peak memory or matrix operations, requiring compatible measurement policies and marking fallback points. `family`, `setting`, `ordered` and `styles` organize labels and colors. Plotting only reads saved experiments. |
| [reprofile.py](pruning/reprofile.py) | `measure` loads a saved bare checkpoint in the appropriate environment and calls the resource pipeline; classification jobs supply empty forward kwargs. `main` selects runs, measures points and untouched references, writes versioned profile overlays and redraws plots. It does not prune again or overwrite source results. |
| [sweeps.py](pruning/sweeps.py) | `jobs` describes comparison grids for selected benchmarks, plus the explicit CHITA ridge/iteration sweep. `completed` checks saved curves/checkpoints through Forge artifacts. `paper_jobs`, `paper_inventory`, `paper_profiles` and `paper_queue` define the controlled Section 4 comparisons, reuse complete current data, preserve failures, refresh resources from saved models when necessary and refresh the paired figures. `run` either inventories jobs or submits them with `forge.grid(..., subprocess=True)`, applying resource thresholds, priorities and the stop file. `stamp` timestamps queue messages. Execution is explicit; default inventory launches nothing. |

## Published baseline adapters

These files run pinned author programs; they do not contain alternative internal pruning implementations. Details of the environments and inputs are in [baselines/README.md](pruning/baselines/README.md).

| File under `pruning/baselines/` | What it implements internally |
| --- | --- |
| [specs.py](pruning/baselines/specs.py) | Pinned repositories, commits, environment versions, model/data settings, native evaluation settings and dataset revisions. |
| [bootstrap.py](pruning/baselines/bootstrap.py) | `command_plan` and `main` inspect/fetch/check out the pinned source trees. Source setup is separate from experiments and environment installation. |
| [native.py](pruning/baselines/native.py) | Environment/version checks, command construction, source preparation and subprocess output capture. `program_spec` selects native or configured shared inputs without changing pruning algorithms. `run_paper` records native metrics for `protocol=paper`, or project metrics/checkpoint counts for `protocol=shared`. `berman_command` handles that program's distinct CLI and evaluation hook. |
| [shared.py](pruning/baselines/shared.py) | Prepares identical calibration/reporting token tensors, adapts native data loaders and working context, evaluates the final model with `evaluation.language_losses`, and counts its saved checkpoint against the common denominator. It contains no pruning or compaction algorithm. |
| [native_profile.py](pruning/baselines/native_profile.py) | Runs an author script and observes its live model through an evaluation call or the returned script scope, then checkpoints/profiles it. Records OSSCAR's actual zeroed projection weights. For CHITA, isolates native result files, redirects MNIST storage, removes leftover reporting hooks after pruning, and records the dense/final models and held-out losses. Tuning trials additionally record loss on a disjoint validation split. |
| [native_reference.py](pruning/baselines/native_reference.py) | `measure_reference` profiles the untouched pretrained model inside the same pinned environment; `main` exposes that operation to subprocess callers. |
| [berman_loss.py](pruning/baselines/berman_loss.py) | Script-only wrapper around the author's evaluation callback. Adds per-example held-out losses, bare checkpoints and optional inference measurements at native evaluations. It executes the author's pruning entry point. |
| [cbs.py](pruning/baselines/cbs.py) | Adapts the shared SimpleNN checkpoint and gradient inputs to the pinned official CBS-S classes, then uses the common MNIST observer. No local CBS solver. |
| [envs/](pruning/baselines/envs/) | Native environment recipes for shared SparseGPT/Wanda/FLAP, SliceGPT, LLM-Pruner, OSSCAR, CHITA/CBS-S and Surgeon, plus Berman's optional dependencies. Observed environment inventories and migration instructions live in `handoff/`. |

## Dependency support and configuration

| File/directory | What it implements internally |
| --- | --- |
| [compat/attention.py](pruning/compat/attention.py) | Differences between supported Transformers versions: returned tuple length, uncached-inference checks and rotary-embedding calling conventions. Attention mathematics stays in the canonicalization/compaction modules. |
| [compat/native/sitecustomize.py](pruning/compat/native/sitecustomize.py) | Loaded in pinned native subprocesses to adapt their old dataset-loading calls to pinned dataset sources. It is not a general application startup hook. |
| [../conf/](conf/) | Hydra configuration only: root composition plus benchmark, branch, runtime, sampling, schedule, protocol, sharing, compaction and profiling groups. Native presets retain their program-specific settings. |
| `__init__.py` files | Package markers/docstrings in `pruning`, `models`, `candidates`, `curvature`, `compaction`, `baselines` and `compat`; no registry, plugin discovery or hidden initialization. |

`README.md` explains use; `AGENTS.md` records repository rules; `handoff/` records agreements and dated operational context. `sources/` preserves papers, project source notes and original code. `outputs/` holds external inputs and artifacts. Archives and saved runs are intentionally retained; their contents are not maintained framework code.

## Does all of this need to exist?

A component earns its place by implementing an agreed feature, protecting a concrete invariant or avoiding repeated work. Its current location is not a justification.

**The small core is justified:** model/data access, curvature, candidate scoring, selection with one constraint ledger, compensation, one fixed-shape canonicalizer, physical inference compaction and evaluation. Structures and conditions are concrete tensor rules. The phase modules expose concrete operations and data; there is no plugin framework or general model IR.

Sharing is an intentional project feature, alongside finite attention identities, embedding/head pruning, module curvature, validation/rollback and native baselines. Their implementation costs should be judged against those agreed requirements. Unused large-model capacity paths—disk-backed factors, CPU state/snapshot placement and activation checkpointing—have been removed. Archived configurations remain readable through compatibility code.

The placement audit still identifies these pressure points:

| Area | Assessment |
| --- | --- |
| Phase inputs | Candidate generation, scoring, ranking and compensation use captured tensors, geometry and explicit settings. Live model access and installation remain at the state/runner and inference boundaries. Shared tensor algebra is a dependency, not permission to call another phase or reach through its owner. |
| Sampling policy | Adapters load explicitly requested calibration draws. The runner owns refresh counters, timing and curvature batches. `prepare` only initializes data on first use. |
| Ranking caches | `Remaining` holds queried costs/counts, `Ranking` holds candidate priorities and `Resolution` holds authoritative requirements. Heap versions discard stale priorities without sorting everything again. Cached proposals retain requirements and activity, not full canonicalized preview copies. These caches have real consumers, although their invalidation remains a maintenance hotspot. |
| Candidate forms | Ordinary zero cuts are batched across many members; finite/equality rewrites are individual objects. Both feed the same requirements and canonicalization engine. Unifying storage could simplify ranking, but expanding ordinary cuts into Python objects would increase memory and lose batching. The weight-only threshold path likewise avoids a full selection snapshot. |
| Candidate geometry | Definitions own requirements, matching views and canonicalization effects. All damage calculations live in scoring; shared numerical solves live under curvature. This keeps adding a candidate from introducing another pricing/selection path. |
| Sharing execution | Equality scoring, persistent ties, logical counts and physical dictionaries are distinct responsibilities. Fine-grained global pair enumeration can be impractical. Scalar dictionary execution can reconstruct dense weights, so less stored memory does not guarantee faster execution or lower peak memory. |
| Attention execution | Different score/value widths and uniform/constant heads require different execution. Supporting pinned Transformers versions adds API branches. This remains a specialized inference implementation. |
| Resource verification | Output checks, memory attribution, alias accounting and recorded fallbacks protect resource comparisons. Matrix FLOPs do not measure latency. Generic rank-factor compaction and deployment autotuning are absent. |
| Native environments/history | Adapters preserve incompatible author CLIs/checkpoints and historical experiments. They belong at entry/loading boundaries. Current ranking and cleanup do not contain historical method-name branches. |

### What earns its place

| Component | Why retain it |
| --- | --- |
| Phase records and entry points | `ParameterSnapshot` and `ScoredCandidates` make the scoring/selection boundary explicit without passing a live owner. `score`, `rank` and `compensate` remain useful operations even with one orchestrating caller. |
| Batched structures and scalar thresholds | Arrays keep ordinary candidates cheap; finite rewrites carry individual requirements. The radix threshold bounds temporary allocations instead of concatenating all score tensors. Factors themselves stay in memory. |
| Equality classes and conservative cleanup state | Transitive requirements, conflicts, changed coordinates and unknown values need distinct bookkeeping. Removing it would miscount implied removals, restored coefficients or detached ties. |
| Shared mathematical helpers | Schur complements, restricted inverse blocks, equality projection and subspace intersection are coherent calculations. Naming them keeps callers readable and provides one definition of each rule. |
| Small framework/adapter methods | PyTorch calls `_apply`, `forward` and custom profiling hooks indirectly. The common runner calls model snapshot/loss/input methods. A source search showing few direct calls does not make these dead code. |
| Sparse/shared storage owners | Shared buffer modules preserve aliases during device/dtype transfers. Their small classes own real storage; replacing them with independent tensor attributes could duplicate it. The vocabulary view owns no storage and remains a plain object. |
| Verification and resource lifetime | Equivalence checks, precision rechecks and inference-copy lifetime management protect numerical and memory guarantees. FP32 compensation can refine stalled solves; FP64 output checks distinguish roundoff from an incorrect compaction. These should not become generic fallback or workflow frameworks. |
| Compatibility and native adapters | Existing experiments and pinned author environments require these translations. They remain outside current pruning algorithms. |

Unsupported alternatives and unused state have no corresponding justification. Ranking should cache only quantities it consumes; previews should retain only data needed to select/apply requirements; solve-unit metadata should have one shape; and a named helper should not merely forward one call. Curvature copies without prepared inverses only provide products for residual refinement; they do not carry a second preconditioning path.

The remaining complexity lies mainly in ranking invalidation, certified attention composition, physical attention execution and native artifact formats. Simplifying those requires replacing their mechanisms with equally complete rules, rather than deleting the supported behavior they implement.
