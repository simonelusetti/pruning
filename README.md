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

`joint` additionally requires `gurobipy` and a working license. OPT downloads `facebook/opt-125m` and C4 through Hugging Face. The historical Berman/MNIST comparison needs `outputs/checkpoints/berman/simplenn_mnist_official.pt` and the four MNIST gzip files in `outputs/cache/native_baselines/berman/mnist/`; these inputs are not bundled.

CPU and CUDA use the same tensor algorithms. Select the device with `runtime.device=cpu` or `runtime.device=cuda:0`; CUDA requires a CUDA-enabled build of the pinned PyTorch version and a working NVIDIA driver. Tokenization, reporting, and some module activation buffers remain on CPU. Gurobi's combinatorial solve remains on CPU even when Fisher estimation uses CUDA.

## Running

```bash
forge run
forge run benchmark=berman branch=singular runtime.device=cpu
forge run benchmark=berman branch=joint branch.curvature=kfac
forge run benchmark=opt branch=singular sampling.calibration_sequences=32 sampling.b_sequences=32
forge run benchmark=opt branch=sparsegpt
forge run benchmark=opt branch=reference branch.options.score=wanda branch.scope=local
forge run benchmark=llama_wanda branch=singular branch.factor_backend=streaming runtime=llama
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
| Deletion substep | Select the deletion set, including structural overlap accounting. Selection and deletion name the same planned operation. |
| Compensation substep | Solve for surviving parameters while constraining the deletion set to zero. |
| Cleanup step | Install the solved values and deletions, canonicalize where applicable, and update accounting. This operation is inside a substep, not another evaluated step. |

Evaluation means reporting loss, optional validation, and resource measurement at step boundaries. Curvature estimation and method-internal candidate scoring can also require data passes; those are not reporting evaluations. A substep can select many deletion actions before one compensation solve per changed curvature block. These operations remain coupled in code; naming them does not add separate deletion/compensation frequency settings.

With `module_curvature=false`, the order is **run → step → substep → scoring → deletion → compensation → cleanup**. Curvature is estimated before the first substep and refreshed between substeps when `substep_curvature=true`. With `module_curvature=true`, insert a parent-module loop between step and substep: finish all substeps for that module, then estimate and prune the next module. Evaluate after the full step, not after each module. Module processing order, curvature approximation and budget allocation are distinct concepts; the implementation currently requires `scope=local` for module curvature.

```bash
forge run benchmark=opt branch=singular schedule=single_step schedule.target=0.5 branch.substeps=16 branch.substep_curvature=true
forge run benchmark=opt branch=joint_submodular schedule=multi_step schedule.step_size=0.1 schedule.target=0.9 branch.substeps=16 branch.substep_curvature=true
```

Archived settings are translated when comparing runs and drawing plots: `rounds` → `substeps`, `round_curvature` or `curvature_per_substep` → `substep_curvature`, `replay` or `module_substeps` → `module_curvature`, and `branch.target` → `branch.damage_reference`. Schedule modes `target` and `progressive` become `single_step` and `multi_step`; the old schedule preset names remain aliases. New CLI overrides use the canonical branch keys. Config normalization preserves algorithm identity across these renames, and archived labels are displayed with current terminology without rewriting saved experiments. Published baseline identifiers such as `f_dist_one_shot` retain their upstream spelling. The `handoff/` bundle is a historical snapshot; this README and the current `AGENTS.md` define present terminology.

## Methods

Our curvature methods are one branch each; their variants are shared settings ([`conf/settings/default.yaml`](conf/settings/default.yaml)) that mean the same thing in every method:

| Setting | Values | Meaning |
| --- | --- | --- |
| `scope` | `global` (default), `local` | `global`: candidates compete for one model-wide budget; compensation remains independent per curvature block. `local`: each solve unit removes the target fraction of its own parameters. |
| `module_curvature` | `false` (default), `true` | With `scope=local` and K-FAC: units are pruned block by block, each measured on the already pruned model (A and B re-estimated per block). |
| `unit` | `both`, `weight`, `neuron` | Deletion candidates: single coefficients, removable structures, or either with structure savings credited. Structures are hidden neurons (MLP chains, gated MLPs) and, in attention, value/output dimensions and query/key dimensions (rotary pairs on LLaMA); `joint_submodular` also removes whole heads. |
| `embedding_head` | `true` (default), `false` | On OPT/LLaMA, Singular and submodular also prune input embeddings and the vocabulary head. Tied weights form one block and count once. Disable for decoder-only comparisons or neuron-only mode. |
| `curvature` | `kfac`, `fisher` | Block-diagonal K-FAC (no cross-curvature-block terms) or the exact model Fisher (cross-module terms; small models only). |
| `objective` | `kl`, `spread` | With K-FAC on supervised benchmarks, `spread` reweights the Fisher sample toward examples the pruned model already distorts most (mean + β·std of the per-example KL). |
| `compensation` | `full`, `none` | Surviving coefficients are re-solved after each deletion substep, or left as they are (`singular`, `joint_submodular`). |
| `damage_reference` | `model`, `labels` | `labels` adds `gᵀδ` to deletion costs (`singular`, `joint_submodular`, supervised benchmarks, `unit=weight`): `g` is the true-label loss gradient on the held-out selection split, `δ` the deletion plus, under compensation, its quadratic response. Compensation never follows `g`. Each step is tried with the A/B damping scaled by every value in `trust` and keeps the lowest selection-split loss. |
| `moduel_damage` | `sum` (default), `constraint` | Submodular only: sum singleton scores over the remaining cut, or price each linear zero constraint jointly under K-FAC. Constraint prices stay fixed within a deletion substep while net gains track overlap. |
| `substeps` | integer ≥ 1 | K-FAC branches split each schedule step into this many scoring → deletion → compensation → cleanup cycles, each taking an equal share of what is still needed (`singular` 1, `joint_submodular` 4, as their existing runs). |
| `substep_curvature` | `false`, `true` | With `substeps` > 1, re-estimate K-FAC factors between substeps: across all units without module curvature, or within the current parent module with module curvature. |
| `factor_backend` | `memory`, `streaming` | Without module curvature, streaming estimates K-FAC factors one decoder block at a time on the unchanged model and keeps factors and scores in `runtime.scratch` (module curvature already holds one layer at a time). |
| `estimation.*` | | Fisher sample (`n`, `seed`, `batch`), likelihood, variance, A/B damping and K-FAC precision (`dtype`, default `float64`; `float32` is far faster on GPUs with weak double precision), shared by every method. |

Biases always participate in scoring, deletion and compensation. Structural gains subtract previously freed bias slots that may be reused by constant folding. Such slots offer no additional removal gain in the current selection; after installation, actual nonzero values determine retention, and reused biases are scoreable again in the next substep. Planning conservatively assumes a nonzero folded offset where compensation could produce one; final accounting uses the actual folded result. A row cut leaves its bias free for compensation before folding its constant output. The former `branch.affine` switch is removed; archived frozen-bias results retain their historical labels.

Singular and submodular sweeps inherit global allocation with module curvature disabled. Their 8-substep grid configurations refresh curvature across the model between substeps; 1-substep configurations estimate it once per schedule step. Local allocation remains available explicitly.

A solve unit is one affine module, or a whole canonical group (an MLP chain, a gated LLaMA MLP or an attention block) when structures are candidates. With `scope=local`, the current quota is `ceil(target × group size) − removals already in that group`, divided across the remaining substeps. Weight-only units are individual linear modules; structural units are canonical groups. This makes local budget granularity depend on the candidate type and remains a comparison inconsistency. With `scope=global`, selection compares candidates across all units before applying the selected deletions module by module; module curvature is disabled. A shared numerical remainder during sequential pruning alone would not provide that cross-module competition. Function-preserving cleanup (dead neurons and folded constants in MLPs; in attention, dead value/output and query/key dimensions, heads without outputs, and the key bias, which softmax ignores) is installed during each cleanup step by the methods that chase the savings K (`joint_submodular`, `joint`, and `singular` with neuron candidates, whose neuron moves rely on it), so their points are already cleaned. Every other method keeps only its own deletions and additionally reports `canonical_removed_percent`, the removal after cleanup of a copy. Accounting counts initially nonzero coefficients that are zero. Plot labels are built from these settings, e.g. `singular · global · both · kfac`.

| Branch | Curvature | Supported settings |
| --- | --- | --- |
| `singular` | K-FAC | all scopes; `weight` (default) or `neuron` units; module curvature, backends |
| `joint` | exact Fisher (default) or K-FAC | `scope=global`; all units |
| `joint_submodular` | K-FAC | all scopes, units, module curvature, backends |

- `singular` ranks candidates by singleton K-FAC OBS cost per removed parameter: `0.5 w² / (B⁻¹ᵢᵢ A⁻¹ⱼⱼ)` for a weight, and for a structure the cheaper of its cuts, the exact K-FAC cost of deleting the cut's rows or columns together (row cuts use the input moments with the row's bias left free), over everything cleanup then frees. It selects the cheapest candidates up to the budget, then solves every surviving coefficient of each changed module in one converged, preconditioned CG (the full AXB complement). Deletions stay fixed. Selection ignores interactions between the chosen candidates, so it takes either weights or disjoint structures, never both (overlapping weights and structures would be counted twice; that is `joint_submodular`'s coverage) and never whole heads; the compensation is exact under K-FAC.
- `joint` solves a Fisher MIQP with Gurobi over a small pool: `pool` blocks of `window` coefficients screened by `0.5 θ² F_ii`, plus `group_pool` outgoing neuron columns (`unit=neuron` uses only columns, `unit=weight` only blocks and no structural reward). `update_pool` coordinates chosen by Fisher correlation compensate. Gurobi's restricted pip licence covers these pools.

- `joint_submodular` uses structural ranking with `moduel_damage=sum` by default: each substep scores scalar parameters with the same OBS/OBD formula as `singular`. A structural move costs the sum of those scores over its remaining cut, and gains every additional parameter cleanup frees. Selecting parameters discounts affected cuts; selecting structures also retires their covered parameters. All alternative cuts remain available, so the cheapest side can change during selection. Row/column sums update only affected structural entries, including shared neurons in MLP chains and dimensions nested inside attention heads. Coverage simulates free cleanup and cascades when cuts complete, including at the substep's quota; the cleanup step installs the resulting model. One converged AXB solve per changed module compensates the final selection. More substeps re-score the compensated weights. Historical `options.pricing=additive` configurations normalize to `moduel_damage=sum`; earlier submodular implementations remain archived and excluded from plots.

With `branch.moduel_damage=constraint`, each condition is priced jointly: selected rows (optionally leaving the bias free) or selected columns must become zero. Its selector Jacobian is implicit, so no dense constraint matrix or parameter-square Fisher is constructed. For constraints selecting coordinates D, compensated damage is `0.5 theta_D.T @ inverse((F^-1)[D,D]) @ theta_D`; uncompensated damage uses `0.5 theta_D.T @ F[D,D] @ theta_D`. The shared row/column formulas also serve Singular's structural mode. Prices are joint within each condition, computed once per scoring substep, then frozen: they are not conditional marginal costs given previously selected actions, and partial overlap does not subtract singleton scores. Gains still count only new removals, and satisfied conditions still trigger free canonicalization. Factors exclude completely dead rows/columns but approximate arbitrary pre-existing holes, as in singleton scoring; final masked compensation enforces all old and new deletions.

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
forge run benchmark=berman branch=joint_submodular branch.moduel_damage=constraint runtime.device=cpu
```

With `moduel_damage=constraint`, `constraint_patterns=attention` enables finite attention identities through the same global ranking. `constraint_patterns=basic` retains the preceding coordinate-zero candidate set; sum mode is unchanged. `CanonicalRewrite` owns an array of conditions and one canonicalization operation. A `FixedCondition` supplies concrete row/column assignments realizing an identity, including nonzero targets. Its initial price is the K-FAC quadratic with the remaining coordinates allowed to compensate. These constructions are feasible realizations, not global solutions of a nonlinear nearest-point problem.

The attention conditions cover complementary value/output subspaces (`OV=0`), one-coordinate rank reduction from either value/output factor, paired-head merging and cancellation, and, for OPT, uniform attention, query-only elimination, query-bias nullspaces and Q/K rank reduction. Q/K basis changes and score-product identities are disabled under RoPE; value/output and identically parameterized head identities remain valid. Biases in the value projection are folded into the output bias before curvature estimation. Already-zero normalization scales make Q/K/V input columns constant and receive exact cleanup; normalization scales themselves remain outside the prunable parameter pool.

When a rewrite reaches the front of the ranking, masked CG realizes its assignments, its canonicalization is applied to a temporary parameter state, and both the actual quadratic price and net removal count are checked before selection. Restored coordinates subtract from the reward. A rewrite can replace earlier deletion proposals in its solve unit, refunding their coverage, then reserves that unit for the rest of the substep. This prevents incompatible changes from invalidating the identity; ordinary scalar and zero-cut selections continue elsewhere. Coordinate masks are rebuilt after a basis change. No calibration-activation saturation conditions or infinite-valued parameters are used. Identities and rewrites are algebraically function-preserving after the condition is realized; numerical factorizations have ordinary floating-point roundoff.

`embedding_head=true` adds scalar candidates, not token-removal or residual-width structural moves. Normalization and learned positional embeddings remain outside the pool. Each vocabulary block uses diagonal vocabulary factors and dense hidden factors. For tied weights the quadratic sums lookup and output-head contributions, dropping cross-use and cross-vocabulary correlations. This tied-role sum is a project approximation, not an exact Fisher extension. Lookup frequencies and sampled output-gradient variances are accumulated without one-hot or vocabulary-square tensors. Damping is applied to each role's factors as for ordinary K-FAC. A generalized eigendecomposition of the two hidden factors supplies inverse products and singleton inverse diagonals without storing a dense block per token. Singleton prices, like the existing linear scorer, restrict fully dead rows/columns but approximate individual prior holes; masked CG enforces every deletion in compensation. Under module curvature an input/shared block is processed before decoder layers, and a separate untied output block afterward. Factor statistics use the same calibration, batching, seeds and token cap as decoder curvature. The two branches share this representation and unique-parameter accounting. Existing decoder-only results retain separate labels/configuration identity.

Two branches keep their own behaviour:

- `classic` is our neural extension of the supervisor's boundary-pruning framework (`classic_weights` adds scalar zeroing).
- Baselines: Berman's six schemes, our re-implementations of SparseGPT, Wanda and FLAP, the authors' own programs (`native_*`), and `reference`, an uncompensated ranking control with `options.score` magnitude, wanda (`|W|·‖x‖`) or random and its own `scope`. See [baseline definitions and setup](pruning/baselines/README.md).

## Configuration

| Config | Responsibility |
| --- | --- |
| `benchmark.*` | Model/data definition, split sizes, seeds, model-specific method defaults |
| `branch.*` | Shared method settings (`scope`, `unit`, ...); `branch.options.*` holds algorithm settings, overriding `benchmark.methods.<method>` |
| `schedule.*` | Shared execution mode, final target, step size, and solver-call limit |
| `validation` | Enable or disable the paired validation gate, independently of the execution mode |
| `sampling.*` | Language-model calibration and evaluation sequence counts, contexts, seeds |
| `protocol.*` | Candidate selection, validation stopping, reporting cadence, final model saving |
| `runtime.*` | Device, CPU threads, external baseline interpreter; excluded from experiment identity |

`schedule=single_step schedule.target=0.5` requests a single step targeting 50% removal from the dense model. `schedule=multi_step schedule.step_size=0.05 schedule.target=0.5` retains each accepted step and works through cumulative goals of 5%, 10%, …, 50%. Fractions are relative to the run's original parameter denominator, not fractions of what remains. Methods can overshoot a goal when deleting a whole structure, or return an approximate target; actual removal and `target_reached` are recorded. Already exceeded intermediate goals are skipped.

`validation=true|false` is independent of this choice. When enabled, each completed step is checked against the original dense model using `protocol.rho` (default 0.05) and `protocol.n_sigma` (default 2); rejection restores the last accepted model and stops. When disabled, pruning continues to the requested goal, candidate exhaustion, lack of progress, or `schedule.max_steps`. Reporting does not accept or reject steps. `protocol.candidate_selection=loss|proxy` controls candidate ranking separately; no method has a second hidden admissibility gate.

Classic and MIQP choose small native moves. The shared driver accumulates those moves to the next goal, then validates once; a single step may therefore contain several native moves. `schedule.max_steps` bounds the schedule and the total number of native solver calls. Curvature, canonicalization and compensation stay method-specific. Most internal methods default to multi-step execution; baseline presets default to one target. Their `execution` and `sparsity` fields only supply defaults to the shared schedule. Override the schedule to change execution without changing algorithms.

```bash
forge run benchmark=berman branch=classic schedule=multi_step schedule.step_size=0.02 validation=true
forge run benchmark=berman branch=singular schedule=single_step schedule.target=0.5 validation=false
forge run benchmark=opt branch=sparsegpt schedule=single_step schedule.target=0.5 validation=false
```

The authors' language-model scripts cannot resume an arbitrary pruned checkpoint, so their native branches explicitly require single-step mode. Use internal implementations for multi-step comparisons. Native Berman's own sweep supports multi-step execution with the same schedule settings. Paper evaluation has no per-example validation gate; use `protocol=default` with a supported native language branch when validation is needed.

The old `branch.schedule`, `protocol.selection_check`, `protocol.max_removed`, `protocol.max_steps`, `stop_mode`, fine/coarse spacing and implicit independent sweeps are removed. Use `schedule`, `validation`, and separate Forge experiments for different independent targets. Historical configs and results are not rewritten.

For OPT, `branch.options.modules` restricts the linear modules being pruned. Optional `branch.options.accounting_modules` selects the percentage denominator and must include those modules; it defaults to the pruning scope. For example, `modules="fc1,fc2"` with `accounting_modules=all` prunes only MLPs but measures removal against all transformer-block linear parameters.

For example, tune singular sampling without editing code:

```bash
forge run benchmark=opt branch=singular sampling.calibration_sequences=16 sampling.b_sequences=16 sampling.heldout_sequences=32
forge run benchmark=opt branch=singular schedule=multi_step schedule.step_size=0.05 schedule.target=0.15 protocol.save_model=true
```

Language-model sampling controls:

| Purpose | Count | Context | Seed |
| --- | --- | --- | --- |
| A / activation estimation | `sampling.calibration_sequences` | `sampling.context` | `sampling.seed` |
| B estimation | `sampling.b_sequences` | `sampling.b_context` | Same calibration pool |
| Classic candidate comparison | `sampling.candidate_sequences` | `sampling.selection_context` | `sampling.candidate_seed` |
| Validation acceptance | `sampling.selection_sequences` | `sampling.selection_context` | `sampling.selection_seed` |
| Independent reporting | `sampling.heldout_sequences` | `sampling.heldout_context` | `sampling.heldout_seed` |

OPT defaults to full 2,048-token contexts. A and B use independently sized prefixes of one calibration pool. `sampling.b_tokens=0` uses every valid gradient position: 128 sequences give 262,016 positions per module. A positive value explicitly caps gradient positions. `sampling.evaluation_batch_size` controls language-loss batching. Local supervised benchmarks use their configured example splits instead of these sequence settings.

`sampling.b_batch_size` and `sampling.activation_batch_size` control Fisher-backward and module activation batches, respectively; both default to 1 to bound memory use. Increasing them changes batching, not the sequence budget or token cap. `sampling.b_checkpoint=true` recomputes decoder layers during the Fisher backward instead of storing their activations: same factors, about 9 GiB less on LLaMA-7B at 2048 tokens, one extra forward per sequence. `runtime.threads` caps PyTorch CPU parallelism (default 8); more threads can help full contexts and hurt small operations, so utilization alone is not a speed measure. B estimation accumulates covariances in `estimation.dtype` on the model device and stops backward propagation before the earliest requested block.

`sampling.refresh` belongs to curvature: `fixed` (default) gives every curvature estimate the same calibration sample; `estimate` draws a fresh one for each estimate (each step, each layer under module curvature, each substep with `substep_curvature`), with seed `sampling.seed + draw index`. On language benchmarks curvature always uses the whole sample, sized by `sampling.calibration_sequences` (`estimation.n` is for supervised problems). Without module curvature, K-FAC factors come from one snapshot of the accepted model at the start of each step, and again between substeps when requested. Selection and reporting windows remain fixed throughout a run.

C4 sampling uses the first English training shard, chooses documents with replacement, rejects short documents, and draws contiguous windows. The shard loads once per process. Separate seeds do not guarantee document-disjoint samples; current C4 reporting uses training-shard windows, not the official validation split. Classic candidate and acceptance sets use separate windows. Every result records its actual split metadata and calibration seeds. Historical results retain their original settings.

`validation=false` skips validation evaluation and its data loading on OPT. Classic candidate comparison remains a separate choice: `protocol.candidate_selection=loss` or `proxy`. Calibration seeds advance per native solver call, including internal moves in a grouped classic/MIQP step; each run records the first and last solver-call indices and the final calibration seed for that step.

Reporting runs every `protocol.reporting_every` steps, default 1; 0 reports only the dense model and final accepted endpoint. The historical `opt_classic` preset uses endpoint reporting to avoid a full test evaluation for every small move. Standard errors use sequence means. `protocol.save_model=true` (default) saves every reported model, including the dense reference and rejected reported steps, in the run's `checkpoints/point_*.pt`. Each curve row links its `model_artifact`; the top-level link identifies the accepted endpoint. Native baselines save their plotted models in their pinned environments, including every point in Berman's sweep. Set `protocol.save_model=false` to disable model saving.

Checkpoints contain the full pruning model, preserving resized modules and shared tensors, plus structural masks for internal methods and point metadata. They are independent of CSR or other inference representations, so saved points can be compacted and measured again without rerunning pruning. They omit curvature factors and optimizer state. Load trusted artifacts with `pruning.checkpoints.load_checkpoint(path)` and use its `model` entry; native artifacts require the original pinned environment and model classes on `PYTHONPATH`. Run configs and results remain alongside the checkpoints. Existing results and already-running processes are not retroactively checkpointed.

`python -m pruning.sweeps inventory` audits the full comparison grid; `python -m pruning.sweeps all` executes missing runs. Queue completion requires every reported point to link a nonempty model artifact and all requested targets to be present. Loss-only historical results remain available for plots but do not satisfy this requirement. Cleanup-based coefficient runs also require `bias_bookkeeping=folded-v1`; archived runs using blanket bias protection do not satisfy the updated algorithm, and new curves are labelled `net folding gains`. Saving/profiling/compaction settings do not distinguish pruning configurations when reusing bare models. Priorities are native SparseGPT/SliceGPT, multi-step Singular/submodular on the SparseGPT OPT preset (1 and 16 substeps), the corresponding single-step curves, native LLaMA baselines, then other runs. Jobs waiting for GPU memory allow lower-priority jobs that fit to proceed.

## Code layout and artifacts

```text
train.py                 Hydra + Forge lifecycle
pruning/configuration.py Canonical terminology and archived config translation
pruning/runner.py        Resolve configs; construct model adapter and method
pruning/engine.py        Shared step/evaluation/acceptance/rollback loop
pruning/models/          Model loading, state snapshots, split evaluation, accounting
pruning/methods/         Our methods; kfac.py holds what they share (settings, units, cleanup, curvature)
pruning/nnprune/         Tensor solvers, canonicalization, shared tensor packing/hooks, local model primitives
pruning/nnprune/structures.py Canonicalization effects and their sufficient conditions, shared by selection and cleanup
pruning/data.py           Shared language-data sampling
pruning/evaluation.py     Shared losses, batching, paired statistics and candidate ranking
pruning/results.py        Forge logs, result.json, curve-to-checkpoint links
pruning/checkpoints.py    Atomic model saving and loading, independent of compaction
pruning/baselines/        Baseline algorithms and pinned external integrations
conf/                    All experiment presets
sources/                 Reference papers, original notes, and archived original code
outputs/                 Runs, caches, checkpoints, figures, historical reports
```

There are no internal experiment subprocesses or per-method argument parsers. Subprocesses are used only to launch the authors' external baseline programs and inspect their pinned environments.

On this machine, bulky output entries (`outputs/xps`, caches, environments, vendor code and checkpoints) are symlinks into `/mnt/storage/simonelusetti/pruning/outputs/`. Keep the Git-tracked `outputs/plots` and `outputs/reports` directories local. Experiment paths and commands remain the same; new checkpoints go to the storage disk.

`models/base.py` owns supervised evaluation and validation splitting. `methods/kfac.py` supplies curvature batches to the coefficient methods: module curvature estimates each parent module just before pruning it; snapshot mode estimates all factors before any pruning. Candidate ranking shares paired tie statistics while retaining each method's tie-break priorities and tensor eligibility rules.

New internal OPT runs count decoder-linear weights and biases in a shared denominator; zero biases already present in the dense model are not credited as pruning. Historical CPU baseline artifacts used a weights-only sparsity field and retain that accounting.

Each new internal run writes a common versioned `result.json`: `curve` contains evaluated step points, `steps` includes in-progress step details (`module_updates` entries identify their `module` and `substep`), `accepted_endpoint` identifies the retained state, and `rejected_candidate` preserves the first step rejected by validation. Each reported row links its saved model through `model_artifact` when checkpointing is enabled. Full configs and metrics are managed by Forge.

Forge's `on_finish` command automatically refreshes the run's setting under `outputs/plots/{old,new}/<setting>/` after a successful run. The default `[python3, pruning/plot_results.py]` is resolved by `train.py` to the current interpreter and an absolute script path before Forge changes directories. Set `forge.on_finish=null` to disable it, or supply a different command argument list. The command is excluded from experiment identity; plotting failure does not change a run's outcome.

Single-step runs have one step. Multi-step runs retain accepted changes until their final goal or a stopping condition. Both use the same optional validation gate, result recording and rollback. New results use schema 8 (`steps`, `module_updates`, `completed_module_updates` and `substep` replace the old `runs`, `layers`, `completed_layers` and `round` fields) and record the resolved schedule and validation flag; the canonical loss fields are `heldout_*` and `selection_*`, without duplicated `test_loss`/`val_loss` aliases.

`pruning/compaction.py` owns inference representations; `pruning/profiling.py` owns their measurement. Every new curve point, including the dense reference, records `inference`. The default `compaction=csr` folds constants and removes dead MLP units on a temporary CPU copy, then exports eligible linear and embedding matrices as CSR only when values plus indices use fewer bytes than dense storage. Shared weights remain shared: a tied embedding and output projection reuse one CSR storage module, with sparse lookup and sparse matrix multiplication for the two roles. Unsupported device/dtype combinations retain dense execution with a recorded reason. Attention coordinates and residual widths retain their original layout. `compaction=dense` selects dense execution after the same structural cleanup; `compaction.structural=false` disables that cleanup. Backends register in `compaction.BACKENDS` and return a model plus representation metadata; custom matrix modules expose `inference_flops(inputs)` to the independent profiler.

`profiling.batch_size=1` fixes the inference workload; language context is the setting's held-out context, caching is disabled, and `profiling.dtype` defaults to the benchmark dtype (float32 for MNIST). Measurements use actual executable matrix shapes or CSR nonzeros, at two FLOPs per multiply-add, including attention products and the vocabulary head. `matrix_flops` excludes pointwise operations and uses dense-equivalent attention products; it is computational work, not latency. Operation counting and memory tracing use separate forward passes, since recording shapes can retain intermediates. `model_bytes` includes unique parameter/buffer storage and sparse indices. `peak_memory_bytes` adds fixed inputs and peak traced PyTorch allocations; CUDA resident allocations are attributed through allocator snapshots so alignment padding is included. Outputs and transient allocator-visible workspaces are included; pruning state, persistent library caches, profiler bookkeeping, CUDA context and allocations outside PyTorch are excluded. This is inference tensor memory, not process RSS or machine-wide GPU usage. Measurements record the compaction/profiling implementation fingerprints, PyTorch version, output dtype and attention implementation.

The pruning model is offloaded while its inference copy is measured, then restored on its original devices. Export does not write model checkpoints or change pruning state or RNG states. Compacted outputs must agree with the unconverted copy on the same fixed input; tolerances default by dtype and can be set with `profiling.rtol`/`profiling.atol`. Profiling failures are recorded without discarding pruning results. `profiling.enabled=false` disables export and measurement. Native paper launchers observe the final live model in the authors' environment; Berman's evaluation wrapper measures every sweep point. Their pruning, native metrics, and pinned source repositories are unchanged.

[`pruning/plots.py`](pruning/plots.py) draws three line charts per setting: `comparison.png` plots held-out loss increase against total model parameters removed, `memory.png` against peak inference memory saved (%), and `operations.png` against matrix operations saved (%). The default plot command separates the Singular/submodular grid into `old/` and `new/`: `old` includes 1 or 16 substeps; `new` includes the current 1 or 8 substeps. Both use single-step targets from 10% to 90% and multi-step runs with 10% steps to 90%. `old` selects the preceding local/module-curvature configuration without embedding/head pruning and with legacy folding accounting; `new` selects global allocation without module curvature, with bias scoring, embedding/head pruning enabled and corrected folding accounting. Classification uses configurations, bookkeeping metadata and the `attention-constraints-v1` generation marker, not execution dates. The same saved baseline curves appear in both generations. Other historical internal-method configurations remain saved but are excluded from these grid plots. Future matching runs appear in their generation automatically; missing points are not rerun by plotting.

Resource savings are `100 × (1 − compacted / untouched-model measurement)`: 0% is the full model, 50% uses half its memory or operations, and negative values indicate an increase. The dense reference must match the workload, runtime, measurement implementation and representation policy; points without a compatible reference are omitted. Works sharing a model/evaluation setting share plots whatever their calibration. A multi-step method draws its latest run; single-step runs join into one curve from runs sharing the newest run's configuration. Resource curves use successful per-point measurements with a consistent workload; historical percentages and old endpoint timings are not substituted for missing measurements. The general plot reader still supports native baseline results, normalized against `bare_inference` so additional projections and duplicated weights count as overhead. Concurrent hooks serialize plot updates and replace images atomically.

```bash
forge grid benchmark=berman --run branch=classic --run branch=classic_weights --run branch=joint
forge metrics benchmark.name=berman
forge artifact 'result.json'
python3 -m pruning.plot_results                          # every setting; or one: opt-125m_wikitext2_2048
python3 -m pruning.plot_results opt-125m_wikitext2_2048 --include-running
python3 -m pruning.plot_results --generation new          # updated grid only
python3 -m pruning.plot_results --run outputs/xps/<experiment>/<run>
```

Plotting reads the current `curve` result schema; older `history` results are not drawn. Historical static figures and the [supervisor report](outputs/reports/supervisor_progress.md) remain under `outputs/`; their descriptions reflect the implementation at the time they were written. Pre-Forge results were not imported where exact configuration and artifact provenance could not be reconstructed.

All x axes increase left to right. Lines follow pruning-target order; equal savings can stack loss values vertically. Singular variants use cool blues, purples and teals; submodular uses warm reds, oranges and golds; baselines use black and gray. Each branch's legend shows only settings that vary among its curves actually drawn in that figure; shared settings such as K-FAC, candidate type or calibration disappear. Varying boolean settings show explicit on/off values. A branch with one curve uses its header as the legend entry. Full run labels and saved configs remain intact. Square markers indicate multi-step curves and circles indicate single-step curves. CUDA memory comparisons use allocator-based accounting when available, omitting earlier logical-storage measurements instead of joining incompatible counters.

The authorized Berman/OPT grid is launched explicitly with `.venv/bin/python -m pruning.sweeps all`. It creates 111 fresh runs: 80 Singular/submodular jobs (1/8 substeps, both schedules), 11 native Berman jobs, and 10 each for native SparseGPT and SliceGPT. Submodular uses constraint scoring with attention patterns. The nine multi-step jobs run before any single-step job, even when waiting for GPU memory. Native baseline algorithms retain their own iteration schedules; the substep setting is not applied to them. Every evaluated model is saved and profiled. `inventory` only lists jobs; `--reuse` explicitly opts into reusing complete matching saved curves. Creating `outputs/sweep.stop` stops the queue after its current experiment; remove that marker only when authorizing another launch. Full reruns validate newly created run artifacts, not previous completions.
