# State at handoff

Snapshot: **4 December 2026, 13:57 CET**. This file is dated context, not a live job monitor. Recheck the processes and saved artifacts before making an operational decision.

## 10 December addition: final large paper figure

The final large setting is **Llama-2-7B (`meta-llama/Llama-2-7b-hf`)**; OPT-125M remains the beta stand-in. The Llama figure should contain:

- **Baselines:** SparseGPT, Wanda, SliceGPT, FLAP and LLM Surgeon.
- **Our four curves, as for OPT:** individual weights (`weights`) or mixed weights/structures (`both`, joint constraint pricing), each with 1 or 8 substeps. Global allocation, multi-step 10% increments through 90%, validation off and sharing off.
- **Shared protocol:** identical C4 128×2048 calibration tokens, seed 0; project next-token NLL on complete 2048-token WikiText-2 test windows; one original-model parameter denominator, with baseline counts from saved checkpoints.
- **Two panels sharing loss-increase Y:** full-model parameters removed (%) and peak inference tensor memory saved (%). Apply project compaction only to our method; baselines retain their native representation.

Native presets/code remain available. LLM-Pruner is excluded from this roster; Thrash et al. awaits a verified official implementation. Configuration and tiny CPU checks passed, but no Llama timing or pruning ran. FLAP's oversized native calibration buffer remains a memory limitation.

## Source and environment

The project is on `main`, at `382ba11b59e4a281d4e9191fda77cfd461f2577b` before this documentation update. The sibling Forge checkout is at `32c07b877fea81ea91df29d2867160906076e898`. Transfer working trees as well as Git history; `sources/paper.tex` was untracked at inspection and must not be lost or edited as part of migration.

The current source includes general equality sharing and the subsequent fixed-price accumulation change (`sharing_implementation=linear-equalities-v2`). Sharing defaults off. No experiment grid using sharing was launched for those changes; verification consisted of narrow synthetic CPU/CUDA checks. Existing results do not establish the performance of this new behavior.

| Environment | Observed Python | Key packages |
| --- | --- | --- |
| Project `.venv` | 3.10.12 | torch 2.8.0+cu128, transformers 4.56.1, datasets 4.0.0, torchvision 0.23.0, nngeometry 0.4 |
| `published_llm` | 3.9.25 | torch 1.10.1+cu113, transformers 4.28.0, datasets 2.11.0 |
| `slicegpt` | 3.11.18 | torch 2.15.0, transformers 4.41.0, datasets 2.18.0 |
| `llm_pruner` | 3.9.25 | torch 1.13.1, transformers 4.28.1, datasets 2.11.0 |

Full observed package inventories are under [environments/](environments/). They are reference snapshots, not portable installation lockfiles. The installed Forge reports version 0.1.0 and provenance from a temporary source copy; reinstall from the transferred sibling checkout on the destination rather than copying that installation.

The observed GPU is an NVIDIA RTX 5000 Ada with 32 GiB. Resource pressure on this host motivated moving to a larger machine. Hardware utilization is not a model-efficiency measurement.

## Existing authorized queue

The approved grid has 111 attempted jobs: 80 internal Berman/OPT comparisons (weights/both, 1/8 substeps, both schedules), 11 native Berman jobs, and 10 each for SparseGPT and SliceGPT. Multi-step jobs have priority over single-step jobs. Saving every reported model and profiling were enabled; validation was disabled. Structural runs use constraint damage with attention patterns. This authorization predates sharing.

The original `pruning-new-20261204` launcher completed its nine multi-step attempts and stopped before the remaining launches. A continuation uses the frozen source/configuration at:

```text
outputs/run_source/pre-sharing-20261204/
```

It runs in tmux session `pruning-frozen-20261204`, with log `outputs/pruning-frozen-20261204.log`. The earlier log is `outputs/pruning-new-20261204.log`. The continuation preserves the previously agreed algorithm and skips jobs already attempted by the original launcher; it does not automatically retry those failures.

At inspection, the latest start was `opt/both/single_step/1-substeps/70%`, with 33 queued jobs after it. `outputs/sweep.stop` was absent, and the continuation process and tmux session were present. An `END` line records the end of an attempt; inspect saved artifacts and failures before calling it a complete result.

The frozen continuation contains absolute old-host paths. Its `.venv` and `outputs` entries are symlinks back to the original project. Preserve it as provenance; do not execute it unchanged on the destination or automatically replace its algorithm with current source. Plot hooks use the live plotter, so figure updates do not imply experiments used live sharing code.

Another project's tmux session, `lion`, was also present. It is unrelated to pruning and must not be stopped as part of this handoff.

## Open points to carry forward

- Plain sharing now accumulates compatible constraints at fixed prices. Local neuron/head merging and other representation-changing rewrites still reserve solve units. That limitation was explicitly retained.
- Resource measurement can fail while a pruning result and bare model remain valid. One pre-sharing OPT 8-substep run logged an output-equivalence error of about 0.000433; missing resource points must be investigated or remeasured from the saved model, not fabricated or hidden by a relaxed tolerance.
- No universal rank-factor backend or optimal deployment compiler has been added. Current compaction supports physical dimension/attention reductions, dense/CSR matrices and sharing dictionaries. Proposed external deployment packages were investigated but were not installed as a replacement backend.
- A target being requested, a run ending, a model being saved and a resource measurement succeeding are different facts. Use saved configuration values and per-point artifacts to decide which are true.
- The larger machine does not itself authorize new LLaMA runs, sharing runs, reruns of missing points or a new algorithm generation. Agree on those runs separately.

Preparing this handoff did not stop, restart, expand or reorder the queue. The snapshot will become stale as the existing jobs progress.
