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

CPU and CUDA use the same tensor algorithms. Select the device with `runtime.device=cpu` or `runtime.device=cuda:0`; CUDA requires a CUDA-enabled build of the pinned PyTorch version and a working NVIDIA driver. Tokenization, reporting, and some layer-replay buffers remain on CPU. Gurobi's combinatorial solve remains on CPU even when Fisher estimation uses CUDA.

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

To run an author's baseline with native evaluation, select `protocol=paper`, for example `forge run benchmark=opt branch=native_sparsegpt protocol=paper schedule=target schedule.target=0.5 runtime.device=cuda:0`. The [baseline guide](pruning/baselines/README.md) lists all six presets, their targets, dependencies and reproduction limits.

Launch long runs inside detached tmux sessions and verify the worker remains active. Work on `main`; leave changes uncommitted unless explicitly instructed otherwise.

## Methods

Our curvature methods are one branch each; their variants are shared settings ([`conf/settings/default.yaml`](conf/settings/default.yaml)) that mean the same thing in every method:

| Setting | Values | Meaning |
| --- | --- | --- |
| `scope` | `global`, `local` | `global`: one model-wide budget and problem. `local`: each solve unit removes the target fraction of its own parameters. |
| `replay` | `false`, `true` | With `scope=local` and K-FAC: units are pruned block by block, each measured on the already pruned model (A and B re-estimated per block). |
| `unit` | `both`, `weight`, `neuron` | Deletion candidates: single coefficients, removable structures, or either with structure savings credited. Structures are hidden neurons (MLP chains, gated MLPs) and, in attention, value/output dimensions and query/key dimensions (rotary pairs on LLaMA); `joint_submodular` also removes whole heads. |
| `affine` | `true`, `false` | Biases are deletion candidates and compensation variables, or frozen. Under `true` a structure's row cut keeps its bias free, so compensation sets the constant that cleanup folds downstream (a curvature-optimal mean ablation). |
| `curvature` | `kfac`, `fisher` | Block-diagonal K-FAC (no cross-module terms) or the exact model Fisher (cross-module terms; small models only). |
| `objective` | `kl`, `spread` | With K-FAC on supervised benchmarks, `spread` reweights the Fisher sample toward examples the pruned model already distorts most (mean + β·std of the per-example KL). |
| `compensation` | `full`, `none` | Surviving coefficients are re-solved after each deletion, or left as they are (`singular`, `joint_submodular`). |
| `target` | `model`, `labels` | `labels` adds `gᵀδ` to deletion costs (`singular`, `joint_submodular`, supervised benchmarks, `unit=weight`): `g` is the true-label loss gradient on the held-out selection split, `δ` the deletion plus, under compensation, its quadratic response. Compensation never follows `g`. Each step is tried with the A/B damping scaled by every value in `trust` and keeps the lowest selection-split loss. |
| `rounds` | integer ≥ 1 | K-FAC branches split each schedule step into this many score → select → compensate passes, each taking an equal share of what is still needed (`singular` 1, `joint_submodular` 4, as their existing runs). |
| `round_curvature` | `false`, `true` | With replay and `rounds` > 1, re-estimate each layer's K-FAC factors between its passes. Without replay the same re-estimation is a smaller schedule step, so it is refused. |
| `factor_backend` | `memory`, `streaming` | Without replay, streaming estimates K-FAC factors one decoder block at a time on the unchanged model and keeps factors and scores in `runtime.scratch` (replay already holds one layer at a time). |
| `estimation.*` | | Fisher sample (`n`, `seed`, `batch`), likelihood, variance, A/B damping and K-FAC precision (`dtype`, default `float64`; `float32` is far faster on GPUs with weak double precision), shared by every method. |

A solve unit is one affine module, or a whole canonical group (an MLP chain, a gated LLaMA MLP or an attention block) when structures are candidates. Under K-FAC a global problem separates into per-unit problems linked by one shared price per deletion, so `global` differs from `local` only in how the budget is shared. Function-preserving cleanup (dead neurons and folded constants in MLPs; in attention, dead value/output and query/key dimensions, heads without outputs, and the key bias, which softmax ignores) is installed after every step by the methods that chase the savings K (`joint_submodular`, `joint`, and `singular` with neuron candidates, whose neuron moves rely on it), so their points are already cleaned. Every other method keeps only its own deletions and additionally reports `canonical_removed_percent`, the removal after cleanup of a copy. Accounting counts initially nonzero coefficients that are zero. Plot labels are built from these settings, e.g. `singular · global · both · affine · kfac`.

| Branch | Curvature | Supported settings |
| --- | --- | --- |
| `singular` | K-FAC | all scopes; `weight` (default) or `neuron` units; affine, replay, backends |
| `joint` | exact Fisher (default) or K-FAC | `scope=global`; all units and affine |
| `joint_submodular` | K-FAC | all scopes, units, affine, replay, backends |

- `singular` ranks candidates by singleton K-FAC OBS cost per removed parameter: `0.5 w² / (B⁻¹ᵢᵢ A⁻¹ⱼⱼ)` for a weight, and for a structure the cheaper of its cuts, the exact K-FAC cost of deleting the cut's rows or columns together (row cuts use the input moments with the row's bias left free), over everything cleanup then frees. It selects the cheapest candidates up to the budget, then solves every surviving coefficient of each changed module in one converged, preconditioned CG (the full AXB complement). Deletions stay fixed. Selection ignores interactions between the chosen candidates, so it takes either weights or disjoint structures, never both (overlapping weights and structures would be counted twice; that is `joint_submodular`'s coverage) and never whole heads; the compensation is exact under K-FAC.
- `joint` solves a Fisher MIQP with Gurobi over a small pool: `pool` blocks of `window` coefficients screened by `0.5 θ² F_ii`, plus `group_pool` outgoing neuron columns (`unit=neuron` uses only columns, `unit=weight` only blocks and no structural reward). `update_pool` coordinates chosen by Fisher correlation compensate. Gurobi's restricted pip licence covers these pools.

- `joint_submodular` is a greedy cover over every deletable weight plus every removable structure (hidden neurons, attention value/output and query/key dimensions, whole heads), each removed by any one of its cuts. A candidate's reward is the parameters it newly covers, so the savings K are a coverage function, exact for cleanup; its cost is the K-FAC damage. Each step runs `rounds` passes; a pass takes the lowest damage per newly covered parameter, structures one at a time with their exact compensation (a rank-one update per deleted row or column, with Schur-complement downdates of the restricted factor inverses) and weights in the order scored at the start of the pass, then gives every changed module a converged AXB solve.

Two branches keep their own behaviour:

- `classic` is our neural extension of the supervisor's boundary-pruning framework (`classic_weights` adds scalar zeroing).
- Baselines: Berman's six schemes, our re-implementations of SparseGPT, Wanda and FLAP, the authors' own programs (`native_*`), and `reference`, an uncompensated ranking control with `options.score` magnitude, wanda (`|W|·‖x‖`) or random and its own `scope`. See [baseline definitions and setup](pruning/baselines/README.md).

## Configuration

| Config | Responsibility |
| --- | --- |
| `benchmark.*` | Model/data definition, split sizes, seeds, model-specific method defaults |
| `branch.*` | Shared method settings (`scope`, `unit`, ...); `branch.options.*` holds algorithm settings, overriding `benchmark.methods.<method>` |
| `schedule.*` | Shared execution mode, final target, progressive step size, and proposal limit |
| `validation` | Enable or disable the paired validation gate, independently of the execution mode |
| `sampling.*` | Language-model calibration and evaluation sequence counts, contexts, seeds |
| `protocol.*` | Candidate selection, validation stopping, reporting cadence, final model saving |
| `runtime.*` | Device, CPU threads, external baseline interpreter; excluded from experiment identity |

`schedule=target schedule.target=0.5` requests one pruning proposal toward 50% removal from the dense model. `schedule=progressive schedule.step_size=0.05 schedule.target=0.5` retains each accepted proposal and works through cumulative goals of 5%, 10%, …, 50%. Fractions are relative to the run's original parameter denominator, not fractions of what remains. Methods can overshoot a goal when deleting a whole structure, or return an approximate target; actual removal and `target_reached` are recorded. Already exceeded intermediate goals are skipped.

`validation=true|false` is independent of this choice. When enabled, each outer proposal is checked against the original dense model using `protocol.rho` (default 0.05) and `protocol.n_sigma` (default 2); rejection restores the last accepted model and stops. When disabled, pruning continues to the requested goal, candidate exhaustion, lack of progress, or `schedule.max_steps`. Reporting does not accept or reject proposals. `protocol.candidate_selection=loss|proxy` controls candidate ranking separately; no method has a second hidden admissibility gate.

Classic and MIQP choose small native moves. The shared driver accumulates those moves to the next goal, then validates once; a target-mode proposal may therefore contain several native moves. `schedule.max_steps` bounds the schedule and the total number of native solver calls. Curvature, canonicalization and compensation stay method-specific. Most internal methods default to progressive execution; baseline presets default to one target. Their `execution` and `sparsity` fields only supply defaults to the shared schedule. Override the schedule to change execution without changing algorithms.

```bash
forge run benchmark=berman branch=classic schedule=progressive schedule.step_size=0.02 validation=true
forge run benchmark=berman branch=singular schedule=target schedule.target=0.5 validation=false
forge run benchmark=opt branch=sparsegpt schedule=target schedule.target=0.5 validation=false
```

The authors' language-model scripts cannot resume an arbitrary pruned checkpoint, so their native branches explicitly require target mode. Use internal implementations for progressive comparisons. Native Berman's own sweep supports progressive execution with the same schedule settings. Paper evaluation has no per-example validation gate; use `protocol=default` with a supported native language branch when validation is needed.

The old `branch.schedule`, `protocol.selection_check`, `protocol.max_removed`, `protocol.max_steps`, `stop_mode`, fine/coarse spacing and implicit independent sweeps are removed. Use `schedule`, `validation`, and separate Forge experiments for different independent targets. Historical configs and results are not rewritten.

For OPT, `branch.options.modules` restricts the linear modules being pruned. Optional `branch.options.accounting_modules` selects the percentage denominator and must include those modules; it defaults to the pruning scope. For example, `modules="fc1,fc2"` with `accounting_modules=all` prunes only MLPs but measures removal against all transformer-block linear parameters.

For example, tune singular sampling without editing code:

```bash
forge run benchmark=opt branch=singular sampling.calibration_sequences=16 sampling.b_sequences=16 sampling.heldout_sequences=32
forge run benchmark=opt branch=singular schedule=progressive schedule.step_size=0.05 schedule.target=0.15 protocol.save_model=true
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

`sampling.b_batch_size` and `sampling.activation_batch_size` control Fisher-backward and layer-replay batches, respectively; both default to 1 to bound memory use. Increasing them changes batching, not the sequence budget or token cap. `sampling.b_checkpoint=true` recomputes decoder layers during the Fisher backward instead of storing their activations: same factors, about 9 GiB less on LLaMA-7B at 2048 tokens, one extra forward per sequence. `runtime.threads` caps PyTorch CPU parallelism (default 8); more threads can help full contexts and hurt small operations, so utilization alone is not a speed measure. B estimation accumulates covariances in `estimation.dtype` on the model device and stops backward propagation before the earliest requested block.

`sampling.refresh` belongs to curvature: `fixed` (default) gives every curvature estimate the same calibration sample; `estimate` draws a fresh one for each estimate (each step, each layer under replay, each pass with `round_curvature`), with seed `sampling.seed + draw index`. On language benchmarks curvature always uses the whole sample, sized by `sampling.calibration_sequences` (`estimation.n` is for supervised problems). Without replay, K-FAC factors come from one snapshot of the accepted model per proposal. Selection and reporting windows remain fixed throughout a run.

C4 sampling uses the first English training shard, chooses documents with replacement, rejects short documents, and draws contiguous windows. The shard loads once per process. Separate seeds do not guarantee document-disjoint samples; current C4 reporting uses training-shard windows, not the official validation split. Classic candidate and acceptance sets use separate windows. Every result records its actual split metadata and calibration seeds. Historical results retain their original settings.

`validation=false` skips validation evaluation and its data loading on OPT. Classic candidate comparison remains a separate choice: `protocol.candidate_selection=loss` or `proxy`. Calibration seeds advance per native proposal, including internal moves in a grouped classic/MIQP step; each run records the first and last proposal indices and the final calibration seed for that step.

Reporting runs every `protocol.reporting_every` proposals, default 1; 0 reports only the dense model and final accepted endpoint. The historical `opt_classic` preset uses endpoint reporting to avoid a full test evaluation for every small move. Standard errors use sequence means. `protocol.save_model=true` saves the final accepted state, including structural masks.

## Code layout and artifacts

```text
train.py                 Hydra + Forge lifecycle
pruning/runner.py        Resolve configs; construct model adapter and method
pruning/engine.py        Shared proposal/evaluation/acceptance/rollback loop
pruning/models/          Model loading, state snapshots, split evaluation, accounting
pruning/methods/         Our methods; kfac.py holds what they share (settings, units, cleanup, curvature)
pruning/nnprune/         Tensor solvers, canonicalization, shared tensor packing/hooks, local model primitives
pruning/data.py           Shared language-data sampling
pruning/evaluation.py     Shared losses, batching, paired statistics and candidate ranking
pruning/results.py        Forge logs, result.json, optional model.pt
pruning/baselines/        Baseline algorithms and pinned external integrations
conf/                    All experiment presets
sources/                 Reference papers, original notes, and archived original code
outputs/                 Runs, caches, checkpoints, figures, historical reports
```

There are no internal experiment subprocesses or per-method argument parsers. Subprocesses are used only to launch the authors' external baseline programs and inspect their pinned environments.

`models/base.py` owns supervised evaluation and validation splitting. `methods/kfac.py` supplies curvature batches to the coefficient methods: replay estimates a stage just before pruning it; snapshot mode estimates all factors before any pruning. Candidate ranking shares paired tie statistics while retaining each method's tie-break priorities and tensor eligibility rules.

New internal OPT runs count decoder-linear weights and biases in a shared denominator; zero biases already present in the dense model are not credited as pruning. Historical CPU baseline artifacts used a weights-only sparsity field and retain that accounting.

Each new internal run writes a common versioned `result.json`: `curve` contains evaluated proposals, `runs` includes in-progress method details, `accepted_endpoint` identifies the retained state, and `rejected_candidate` preserves the first failed validation proposal. `model.pt`, when requested, contains `state`, `target_sparsity`, and `removed_percent`; a PyTorch adapter's state contains `parameters` and `structure`, while local adapters retain their `State` object. Full configs and metrics are managed by Forge.

Forge's `on_finish` command automatically refreshes the run's setting, `outputs/plots/<setting>/comparison.png`, after a successful run. The default `[python3, pruning/plot_results.py]` is resolved by `train.py` to the current interpreter and an absolute script path before Forge changes directories. Set `forge.on_finish=null` to disable it, or supply a different command argument list. The command is excluded from experiment identity; plotting failure does not change a run's outcome.

Target runs make one outer proposal. Progressive runs retain accepted changes until their final goal or a stopping condition. Both use the same optional validation gate, result recording and rollback. New results use schema 6 and record the resolved schedule and validation flag; the canonical loss fields are `heldout_*` and `selection_*`, without duplicated `test_loss`/`val_loss` aliases.

After stopping, the engine drops fully dead units from that accepted state (an MLP unit whose output weights are zero, or whose input weights and bias are zero before an activation with f(0)=0) and times the held-out evaluation. The same measurement taken on the dense model at the start of the run gives the reference. `result.json` records both under `inference`, with the parameter bytes of the compacted model and the held-out loss change caused by compaction (zero up to floating-point reordering). Zeros scattered inside a matrix stay in dense storage, so they change neither measurement.

[`pruning/plots.py`](pruning/plots.py) draws one figure per setting, the pruned model and what it is evaluated on (evaluation set and context; berman keeps its own name), so works sharing a setting share a plot whatever their calibration: held-out loss increase against the share of all unique model parameters removed. A progressive method draws its latest run; one-shot runs, the authors' programs included, join into one curve from runs sharing the newest run's configuration. Authors' programs are placed by their own parameter counts (structured and sliced models can differ from their nominal ratio). Concurrent hooks serialize plot updates and replace images atomically.

```bash
forge grid benchmark=berman --run branch=classic --run branch=classic_weights --run branch=joint
forge metrics benchmark.name=berman
forge artifact 'result.json'
python3 -m pruning.plot_results                          # every setting; or one: opt-125m_wikitext2_2048
python3 -m pruning.plot_results opt-125m_wikitext2_2048 --include-running
python3 -m pruning.plot_results --run outputs/xps/<experiment>/<run>
```

Plotting reads the current `curve` result schema; older `history` results are not drawn. Historical static figures and the [supervisor report](outputs/reports/supervisor_progress.md) remain under `outputs/`; their descriptions reflect the implementation at the time they were written. Pre-Forge results were not imported where exact configuration and artifact provenance could not be reconstructed.
