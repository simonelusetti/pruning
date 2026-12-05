# Pruning codebase map

Current working tree, 5 December 2026, including the shared discovery and canonicalization cleanup.

**Pruning keeps the architecture and tensor shapes fixed. Compaction physically shrinks a separate inference copy at evaluation boundaries.** Canonicalization preserves the already-pruned function; imposing new pruning constraints can change it.

## Architecture contract

- **Model access and discovery** describe parameters, MLPs, gated channels, attention and shared ownership once. Pruning selects its allowed scope; compaction uses the inference copy's scope.
- **Pruning** owns targets, substeps, candidate prices, selection, original-coordinate requirements, compensation and persistent masks/ties. Numerical curvature and solver functions serve this process.
- **Canonicalization** owns function-preserving algebra at fixed shapes. Prediction and execution share effect operations; uncertainty bookkeeping determines which gains can be promised. Cleanup reports retired/restored coordinates and changes of representation.
- **Compaction** changes shapes, storage and execution only on an evaluation copy. It consumes canonicalized values and never feeds its modules back into pruning or bare checkpoints.
- **Evaluation** measures quality on pruning state, verifies the inference copy, and measures its resources. Representation attempts fail independently. Stored bytes, peak memory and matrix FLOPs are distinct metrics; latency requires its own measurement.
- **Forge and recording** retain configuration, run management, scientific results and artifacts. Refactoring these boundaries does not authorize experiments or alter saved runs.

## The flow of an internal run

```mermaid
flowchart TD
    A["Configuration and Forge run"] --> B["runner.py: choose model and method"]
    B --> C["engine.py: evaluated step loop"]
    C --> D["Score, select, jointly compensate"]
    D --> E["Canonicalize at fixed shapes; update masks"]
    E --> C
    C --> F["Evaluate loss on the pruning model"]
    F --> G["Copy model; canonicalize; physically compact"]
    G --> H["Check outputs; measure memory and matrix operations"]
    H --> I["Record results and save the bare pruning model"]
```

A **step** reaches a deletion target and evaluates. Its **substeps** perform scoring, selection, compensation and cleanup. The compacted copy is discarded; subsequent pruning continues from the fixed-shape state. Step 0 also receives resource evaluation.

## Where each part lives

### Setup and model access

| Files | Job |
| --- | --- |
| [conf/](conf/) | Settings for models, methods, data, schedules, devices, compaction and profiling. |
| [train.py](train.py) | Command entry point: compose settings, translate old arguments, start the Forge run. |
| [runner.py](pruning/runner.py) | Validate settings, construct the model/method, select internal or native execution, record implementation versions. |
| [models/base.py](pruning/models/base.py) | Common model access, snapshots, rollback, logical counts and a thin adapter to shared canonicalization. |
| [models/mnist.py](pruning/models/mnist.py), [models/opt.py](pruning/models/opt.py) | Model/data adapters. `mnist.py` handles Berman's SimpleNN; `opt.py` handles both OPT and LLaMA, including their structural groups. |
| [data.py](pruning/data.py), [evaluation.py](pruning/evaluation.py) | Data loading/window selection; loss, accuracy and validation statistics. These measure model quality. |

### Pruning at fixed shapes

| Files | Job |
| --- | --- |
| [engine.py](pruning/engine.py) | Outer target/step loop: prune, evaluate, accept or roll back, request resource measurements, save reported points. |
| [methods/pruning.py](pruning/methods/pruning.py) | Score the candidate pool and greedily choose additional removal. Uses the resolver to check combined requirements and gains. |
| [methods/state.py](pruning/methods/state.py) | `PruningState` owns curvature collection, substeps, pruning masks, damage prices, joint compensation and cleanup installation. Numerical curvature remains in `kronecker.py`. |
| [nnprune/kronecker.py](pruning/nnprune/kronecker.py), [vocabulary.py](pruning/nnprune/vocabulary.py) | Numerical curvature estimates and products, constrained quadratic solves, and the special approximation for embedding/output weights. |
| [nnprune/structures.py](pruning/nnprune/structures.py) | Shared definitions: sufficient conditions, structural effects, parameter assignments, merges and attention null-direction descriptions. |
| [nnprune/attention_conditions.py](pruning/nnprune/attention_conditions.py) | Construct finite attention assignments and their certified cleanup effects. No physical shrinking. |
| [nnprune/sharing.py](pruning/nnprune/sharing.py) | Propose equalities, build transitive equality classes, check feasibility and count independent retained coefficients. |
| [nnprune/resolution.py](pruning/nnprune/resolution.py) | Combine requirements in original scoring-substep coordinates. Reject contradictions, propagate implications and calculate conservative gains. |
| [nnprune/canonicalize/](pruning/nnprune/canonicalize/) | `__init__.py`: one cleanup engine, structural-condition factory and model adapter. `effects.py`: the shared value/bookkeeping operations for zeroing, folding, merging and basis reduction. |
| [nnprune/network.py](pruning/nnprune/network.py), [streaming.py](pruning/nnprune/streaming.py) | `network.py` discovers all supported groups and checks safe ownership. `streaming.py` stores factors/scores in memory or scratch files and finds selection thresholds. |

### Physical compaction and resource evaluation

| Files | Job |
| --- | --- |
| [profiling.py](pruning/profiling.py) | Manage the inference copy, call canonicalization/compaction, verify outputs, try fallback representations and measure resources. |
| [compaction.py](pruning/compaction.py) | Physically shrink MLP/gated dimensions; choose dense or CSR storage; provide sparse linear/embedding execution and storage accounting. |
| [attention_compaction.py](pruning/attention_compaction.py) | Build smaller attention projections and head groups. Handle reduced Q/K and value widths, masks and rotary positions. Current execution supports uncached self-attention. |
| [sharing_compaction.py](pruning/sharing_compaction.py) | Replace repeated coefficients/rows/columns/matrices with dictionaries and executable lookup/reduction operations. |

### Results, baselines and utilities

| Files | Job |
| --- | --- |
| [results.py](pruning/results.py), [checkpoints.py](pruning/checkpoints.py) | Record scientific curves and checkpoint links; save bare models and mask/sharing metadata. Forge owns run lifecycle and scalar logging. |
| [plot_results.py](pruning/plot_results.py), [plots.py](pruning/plots.py) | Read saved runs and draw loss versus removal, peak memory savings and matrix-operation savings. No pruning launches. |
| [reprofile.py](pruning/reprofile.py) | Remeasure saved language-model checkpoints through the shared profiler; write supplementary profiles without rerunning pruning. |
| [sweeps.py](pruning/sweeps.py) | Define the benchmark grid, check completeness, apply resource/priority/stop-file policy and delegate execution to Forge. Defaults to inventory. |
| [baselines/](pruning/baselines/) | `specs.py` pins author code/environments; `bootstrap.py` fetches it; `native.py` launches it. `native_eval.py` scores outputs; `native_profile.py` and `native_reference.py` use the shared profiler. `berman_loss.py` observes native Berman metrics/checkpoints. |
| [compat/](pruning/compat/) | Translate historical settings/results and adapt older PyTorch/attention/dataset interfaces. `results.py` also owns run discovery, saved-curve completeness and old/new plot cohort selection. |
| [paths.py](pruning/paths.py), [requirements.txt](requirements.txt) | Shared storage paths and project dependency pins. Forge is a separate sibling checkout. |

### Stored material

| Location | Contents |
| --- | --- |
| `outputs/xps/` | Forge runs: saved settings, results, bare model checkpoints and supplementary profiles. |
| `outputs/cache/`, `outputs/checkpoints/`, `outputs/vendor/`, `outputs/envs/` | Datasets/model caches, starting checkpoints, pinned author repositories and native environments. |
| `outputs/plots/`, `outputs/run_source/` | Generated figures and frozen source snapshots for experiment provenance. |
| [handoff/](handoff/) | Standing agreements, terminology, research assumptions, dated operational context and migration instructions. |
| [sources/](sources/) | Papers, project notes and archival original code. This archive is intentionally preserved, not maintained duplicate framework code. |

## Current boundaries and remaining issues

Discovery has one owner: `network.discover`. Pruning, evaluation-copy canonicalization and physical shrinking consume its groups. Pruning restricts discovery to its configured modules; inference sees the whole copy.

Canonicalization has one execution path: `canonicalize` creates a `CanonicalState`, composes effects and applies structural cleanup. The resolver supplies uncertainty masks for planning; actual cleanup uses known values. Both use `Structure.apply` and the same fold/zero operations. `canonicalize_model` adapts module tensors to this engine one group at a time to bound temporary memory, then installs its result. Installation consumes an existing cleanup report without running another canonicalizer.

The profiler records errors per representation attempt and proceeds to its next fallback. Failure records identify whether copying, canonicalization, compaction, verification, warmup or profiling failed.

**Execution policy remains limited.** CSR/dictionary choices primarily compare stored bytes. Per-parameter sharing can rebuild a dense matrix during every forward. Attention pads reduced dimensions for kernels and may split heads into several calls. Smaller storage can therefore add temporary memory and execution overhead.

**Elapsed speed is still unmeasured.** Resource evaluation records stored model bytes, peak tensor memory and matrix FLOPs. FLOPs omit lookup, scatter, padding and other overhead. These results do not establish deployment latency.

**Compaction has a defined scope.** It removes supported intermediate dimensions/heads and chooses weight storage, while retaining residual widths. It is not a general graph optimizer or rank-factor deployment compiler. The float64 equivalence recheck helps diagnose arithmetic roundoff, but cannot undo rounding already stored in transformed parameters.
