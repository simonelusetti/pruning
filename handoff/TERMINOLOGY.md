# Agreed terminology

Use these terms in conversation, configurations, labels and documentation. Current names supersede the old round/replay terminology; translate historical names only at compatibility boundaries.

| Term | Agreed meaning |
| --- | --- |
| **Run** | One experiment execution with one fixed configuration. |
| **Step** | Work toward a cumulative deletion target, then evaluate. Step 0 is the original model. |
| **Target** | A cumulative deletion fraction relative to the run's original pruning denominator. A target of 0.3 requests 30%, not 30% of what remains. |
| **Step size** | The increase between successive targets in a multi-step run. |
| **Single-step** | Start from the original model and reach one target. Formerly called one-shot. |
| **Multi-step** | Retain accepted changes across successive targets. Formerly called progressive. |
| **Substep** | An inner pruning cycle, formerly called a round. A substep may select many actions. |
| **Module** | A model-specific section of the model. Modules can overlap or nest: a linear module can belong to an MLP inside a transformer block. |
| **Curvature block** | A block of the approximate Fisher. Its granularity need not equal a module or solve unit. |
| **Solve unit** | A group handled together for selection/rewrites. It need not be a curvature block; sharing can connect units for joint compensation. |
| **Structure** | A canonicalization effect: what becomes redundant and how it is removed or folded. A structure is not a module. |
| **Condition** | A sufficient parameter constraint enabling an effect. Different conditions can enable the same effect and receive separate damage prices. |

## Inside a substep

| Operation | Meaning |
| --- | --- |
| **Curvature substep** | Estimate curvature; reuse the estimate when a fresh one is not scheduled. |
| **Scoring substep** | Price candidates using current parameters and available curvature. |
| **Deletion substep** | Select constraints. Selection and logical deletion refer to this same decision stage. |
| **Compensation substep** | Adjust surviving parameters while enforcing selected constraints and retained ties. |
| **Cleanup step** | Install values and logical masks, canonicalize at fixed shapes, and update accounting. This operation is inside a substep, not another evaluated step. |

Deletion and compensation are currently coupled. These names do not introduce independent frequency settings for them.

## Scheduling

Canonical settings are `schedule=single_step|multi_step`, `branch.substeps`, `branch.substep_curvature` and `branch.module_curvature`.

With module curvature off, the nesting is **run → step → substep**. Estimate curvature before the first substep, then refresh it between substeps only when requested. Each substep scores, selects, compensates and cleans up. Evaluate at the end of the step.

With module curvature on, the nesting is **run → step → parent module → substep**. Estimate the next parent module after earlier modules have been pruned, finish that module's substeps, then advance. Evaluation still belongs to the whole step. The current implementation requires local budget allocation in this mode.

Curvature approximation, when curvature is refreshed, and how the deletion budget is allocated are separate decisions. Global budget allocation and module curvature off are defaults. Independent reporting and optional validation occur at step boundaries; calibration and candidate-scoring data passes are not reporting evaluations.

## Canonicalization versus compaction

**Canonicalization** preserves the realized function through algebraic parameter rewrites: zero irrelevant coefficients, fold constants into existing parameters, change bases or combine equivalent contributions. Preserve the graph and tensor shapes. Internal pruning keeps the original architecture, with actual zero values plus constraint/live masks and sharing metadata.

The deletion constraints and compensation may change the function. Canonicalization afterward must preserve that resulting function. Logical removal counts are not allocated parameter storage.

**Compaction** preserves the function while changing its physical representation and execution: remove unused dimensions, heads or operations and select storage/kernels. It operates on a separate inference copy at evaluated step boundaries, including step 0 when resource evaluation is enabled.

The order is **evaluate loss on pruning state; prepare an inference copy; canonicalize; compact; verify output equivalence; measure resources**. Never feed compacted modules back into pruning, curvature, compensation, rollback state or bare checkpoints.
