# Research agreements

These are the scientific meanings and deliberate choices behind the experiments. They are not a tour of the implementation. For a particular run, its saved configuration and results take precedence over today's defaults.

## Goal and comparison

The main research objective is to make structural ranking outperform individual-parameter ranking and paper baselines across the considered model/data settings. Diagnose why it does or does not, rather than assuming a larger model will demonstrate an advantage. The objective does not authorize tuning evaluation or hiding unfavorable results.

The maintained internal method is `branch=pruning`. Its candidate setting defines the comparison: `weights` is former Singular, `both` is former submodular, and `structure` is structural-only. The word submodular is a historical method label; do not infer a theorem for every enabled condition from that name.

All modes use model-reference K-FAC/Fisher damage, bias-aware scoring and full compensation. Compensation uses residual convergence; the alternative damage-improvement stopping rule is retired. Conditional precision refinement remains available for stalled lower-precision solves. There is no affine-off mode. Old Joint, Classic, spread damage, label-reference damage, uncompensated pruning and maintained internal baseline copies are retired. Preserve their historical records without restoring those execution paths.

The quick settings are Berman's SimpleNN on MNIST and OPT-125M; larger settings use LLaMA-7B. Do not add CNN/Fashion-MNIST work. Keep `sources/` intact and consult its papers and original programs before describing or reproducing published methods. Project notes are not published claims.

A **paper-native baseline** uses the method's own published model, calibration and evaluation through `protocol=paper`. The decided large comparison instead uses `meta-llama/Llama-2-7b-hf` and `protocol=shared`: identical C4 128×2048 calibration tokens, project next-token NLL on complete 2048-token WikiText-2 test windows, and one original-model denominator with native removal counted from saved checkpoints. Keep the pinned authors' pruning algorithms unchanged. Preserve native implementations/presets for optional reproduction checks. The configured comparison includes SparseGPT, Wanda, SliceGPT, FLAP and LLM Surgeon; LLM-Pruner remains available outside that list, and Thrash et al. awaits a verified official implementation. Our four comparison curves retain global weights/mixed candidates and 1/8 substeps. No Llama timing is authorized. The [baseline guide](../pruning/baselines/README.md) records reproduction limits.

## What damage and gain mean

A candidate has two quantities: predicted damage and additional independent parameters freed. Selection compares their ratio, with overlap bookkeeping. A structure's gain includes parameters made irrelevant by canonicalization, not just coordinates explicitly constrained to zero. Account for restored coefficients and reused folding-bias slots as costs against that gain.

`branch.moduel_damage=sum` adds singleton costs and discounts already covered coordinates. `constraint` jointly prices each condition once per scoring substep. Constraint prices stay fixed as other ordinary deletions are selected; do not subtract singleton scores from a joint price or describe it as a marginal damage conditioned on the entire selected set.

For linear constraints, the intended damage is the minimum approximate-Fisher quadratic needed to satisfy them while allowing compensation. This handles correlations within a structural condition. It does not make the entire run an exact loss minimization or eliminate interactions between separately priced candidates.

Curvature is block diagonal across modules, and K-FAC additionally approximates each linear block through input and output-gradient factors. Biases join the affine block. Vocabulary blocks use diagonal vocabulary factors with hidden-space factors, and tied embedding/output roles contribute together. Cross-role and cross-vocabulary correlations are omitted. Normalization and positional parameters remain outside the prunable pool.

Global budget allocation means comparing scores across the available model-wide pool. It does not mean constructing the full model Fisher. Compensation is independent across unconnected blocks under that approximation; sharing requires joint constrained compensation across connected blocks. Local budget allocation divides quotas among solve units and is not the default.

Scoring uses the existing live-factor approximation: completely dead rows/columns are restricted, but arbitrary prior holes and tied-class inverse diagonals are not recomputed exactly. Final compensation enforces all masks and ties. Preserve this distinction when explaining cost estimates.

## Conditions and effects

An effect owns its canonicalization and removal footprint. It can have multiple sufficient conditions, each priced individually. Fan-in folding and fan-out removal are separate effects, even when both remove the same neuron. Reuse these definitions for selected moves and automatic cleanup.

Supported basic effects cover ordinary neurons, gated-MLP channels, attention value/output and query/key dimensions, and complete heads. Additional finite attention identities can make computations uniform, constant, null or rank-redundant. RoPE limits which Q/K identities apply.

These identities must hold for **every input**, not just calibration examples. Calibration approximates damage; it does not establish an algebraic identity. Do not introduce activation-saturation heuristics, an enormous negative ReLU bias, infinite parameter values, or calibration-derived input bounds as exact annihilation conditions. Those ideas were discussed and intentionally deferred.

Canonicalization preserves the already-realized function. It must not be used to hide an additional approximating deletion. Physical removal belongs to compaction, on a separate copy. Existing bias slots can be reused by constant folding and become retained/scoreable again; blanket bias protection was removed.

## Sharing

The optional `sharing` config group maps granularities to `local` or `global`. Omitted keys propose no pairs; the default group is empty. Compatible shapes are paired exhaustively, without a hidden nearest-neighbor filter or candidate cap.

| Key | Shared object | Local boundary |
| --- | --- | --- |
| `parameter` | Scalar, including bias | One affine module |
| `row` | Affine row, including bias | One matrix |
| `column` | Affine column, including the bias column | One matrix |
| `matrix` | Full affine matrix | Its containing module/container |
| `neuron` | Incoming row and bias of an ordinary MLP neuron | One hidden layer |
| `head` | A head's Q/K/V affine projections before its output projection | One attention block |

The condition is `X-Y=0`, with the common value free to be chosen by compensation. It is not a fixed arithmetic-mean assignment. Across different inputs/layers, equal weights share storage but do not imply equal computations. Local equal neurons/heads can also merge their contributions. Head cancellation additionally imposes an opposite-output assignment; it is more than a plain equality.

All candidates retain their initial scoring-substep constraint prices. Coordinate assignments and equality classes accumulate in the original coordinates, including requirements needed to preserve a rewrite's sufficient condition. Propagate assigned values through equality classes and reject contradictions. Selection remains greedy, with no exhaustive subset search or repeated compensation solves during selection. At later scoring substeps, parameters can be rescored normally.

Deletions, plain sharing and representation-changing rewrites use the same requirement ledger and joint compensation. They do not reserve whole solve units or replace earlier selections. Cleanup merges whole classes of equal computations by summing their outgoing contributions, then composes certified null subspaces within attention factor pairs. Output-side null directions must hold for every contribution in a merged head; an individual head's null direction need not survive the sum. No arbitrary rewrite-order search or general rank-discovery heuristic is used.

Planned gains are conservative: include coefficients that a fold or rotation could restore, and detach ties on coordinates whose representation changes. Cancellations depending on the eventual compensated values can improve realized removal, but do not fund selection. Joint damage reported after compensation is measured on the constrained state before canonicalization; it is not the sum of candidate prices. Fixed-price ranking remains an approximation to that joint damage.

Ties persist through future compensation, snapshots and bare checkpoints. Count independent retained values once. Canonical rewrites may detach coordinates whose representation changes while preserving ties among unaffected members. Actual inference storage must count dictionaries and indices; logical sharing is not itself a measured byte saving.

## Evaluations and plots

Single-step/multi-step scheduling and validation are independent. Default validation compares each step with the original model, allowing a mean loss increase of 5% of the original loss plus two standard errors of the paired difference. Rejection rolls back and stops. The horizontal +5% plot line is a visual reference, not the full statistical acceptance rule.

Internal targets use the original selected pruning pool, including embeddings/head when enabled; the same pool is eligible for pruning and counted toward the target. Independent accounting-module selections are retired. Plots use actual measured total-model removal against all unique model parameters. Structural moves can overshoot, and exhausted candidates can leave a target unmet. Baseline arguments may use different denominators. Do not label their requested fraction as actual model removal.

Save every reported bare model by default, including the original reference and reported rejected points. Do not save an inference-compacted model in its place. Full model artifacts make later resource measurements possible without redoing pruning. An old loss-only run is still scientific data, but it does not satisfy the saved-model requirement for resource-complete sweeps.

Measure our method's resources on a separate canonicalized/compacted copy with output-equivalence verification. Measure baselines in their native representation, without project cleanup or compaction; retain physical changes made by the native method. Use matching workloads and an untouched original model as the reference. Extra projections, duplicated formerly shared weights and sparse/sharing indices count as storage overhead, including for SliceGPT. A transformed 0%-pruned baseline is not the common denominator.

Memory savings refer to inference tensor memory, not process RSS or total GPU occupancy. Operations count matrix FLOPs, not latency; pointwise work and external allocations are outside the current conventions. Require compatible measurement implementation, dtype, device and workload before comparing resource points. Keep failed measurements visible in results, omit them from resource curves, and do not loosen equivalence tolerances merely to fill a graph.

Default plots show the maintained global 1/8-substep grid and saved native baselines under `outputs/plots/<setting>/`. The old 1/16-substep figures and project-format translation code are retired; raw runs remain archived. Use saved settings and scientific implementation metadata to keep incompatible results separate. Plot refreshes never launch missing experiments.

Use line charts, a dotted +5% loss line, cool colors for individual-parameter ranking, warm colors for structural ranking and black/gray for baselines. Legends show only settings varying among the drawn curves of that method. Keep the removed explanatory footer out of the figures.
