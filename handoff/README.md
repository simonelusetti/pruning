# Project handoff

Updated **4 December 2026**. This is the current handoff for a person or agent continuing the research, including on a larger machine. It records agreements and operating context; the code and saved configurations describe the implementation.

Read in this order:

1. [Project README](../README.md): purpose, installation, commands and results.
2. [CONVENTIONS.md](CONVENTIONS.md): how to work with the user, change the project and run experiments.
3. [TERMINOLOGY.md](TERMINOLOGY.md): the vocabulary we agreed to use.
4. [RESEARCH.md](RESEARCH.md): scientific assumptions, comparisons and deliberate limitations.
5. [STATE.md](STATE.md): a dated snapshot of the current code, experiments and unresolved issues.
6. [MIGRATION.md](MIGRATION.md): what to transfer and recreate on the next machine.

[AGENTS.md](../AGENTS.md) remains the operative repository instruction file. Keep it and these conventions consistent. Follow the user's latest explicit instructions when they change a standing preference. A dated experiment authorization does not become general permission to rerun the project.

## What belongs here

Keep decisions that a new collaborator could not reliably infer from reading the code: terminology, experimental intent, comparison rules, authorization boundaries, working preferences and migration context. Update the dated state when handing work over. Keep implementation walkthroughs out of this folder.

Saved run configurations and results are the evidence for a particular experiment. Current defaults do not retroactively describe old runs, and documentation is not evidence that a result was measured.

## Historical material

The preceding handoff has been preserved, byte-for-byte, in [archive/2026-11-10/](archive/2026-11-10/). It includes the old conversation, dependency/source bundles, run index and theory prompt. Its methods, commands, paths and conclusions describe that earlier state. Do not install its old Forge bundle or follow its experiment instructions as the current setup.

The archived checksum file retains its original `handoff/` path prefixes. Moving the bundle does not change its contents; those historical paths need rebasing if you verify it from its new directory.

The active handoff is documentation plus [environment inventories](environments/), not a full backup of today's run store or model caches. Those must be transferred separately as described in the migration guide. No new experiment, installation, queue change or machine transfer was performed to prepare these documents.
