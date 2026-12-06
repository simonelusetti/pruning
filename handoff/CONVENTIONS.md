# Working conventions

These are standing agreements with the user. They apply to maintenance and future handoffs, not just this conversation. The root [AGENTS.md](../AGENTS.md) is the operational reference.

## Keep the project small

Prefer straightforward code, fewer moving parts and less duplication. Extract shared functions when a pattern is actually repeated; avoid speculative interfaces, plugin frameworks and layers that merely rename a call. Remove superseded maintained behavior instead of accumulating competing implementations.

Keep checks that protect a real mathematical or data invariant. Do not add defensive branches, fallback behavior, compatibility modes or approval ceremonies for hypothetical situations. Fail visibly when a requested method cannot be executed correctly; do not silently change its model, data, precision or algorithm to make it fit.

Comments should explain a non-obvious maintenance invariant. Let code explain its mechanics. Retired project config/result/name translations and checkpoint import aliases have been removed. Keep only the dependency calling conventions needed by maintained environments under `pruning/compat/`. Preserve the reference archive in `sources/`, all raw results and historical handoff snapshots.

Use PyTorch for tensor work and DataLoader for batches. Keep algorithms portable between CPU and CUDA through an explicit device. Do not add CNN or Fashion-MNIST support.

## Changes and experiments are separate authorizations

Implement authorized changes autonomously, including routine reversible fixes and refactors. Do not repeatedly ask for permission already given. Ask when a genuinely missing decision changes the requested scope.

**A code change never authorizes a new experiment or a rerun.** This includes bug fixes, defaults, dependency upgrades, refactors and new candidate families. Earlier permission covers the agreed runs and settings, not a new grid under the latest algorithm. Do not automatically repopulate missing points or rerun failed jobs after changing code.

The user explicitly objected to new experiments being started without being told. Preserve this distinction in future sessions. A plot refresh, inventory, documentation task or migration preparation is not a request to launch pruning.

When launching is authorized, state the concrete model/data, method settings, targets, substeps and resource plan. Preserve a running grid's agreed algorithm while development continues; a frozen source snapshot can do that. Keep new algorithm results distinguishable from older ones.

Work on `main`. Do not create Git branches or commits unless the user explicitly changes that rule. Preserve other people's changes and untracked work.

## Let long jobs run

Launch long experiments in a detached tmux session with a persistent log. Verify the actual worker remains active after launch, then return to the user. Do not spend an agent turn watching a job for hours, sleeping until completion or repeatedly polling it.

Check progress when requested or when making a useful operational decision. Use run logs, saved steps and the worker process together: silence during curvature or compensation does not by itself mean a hang. Report the last completed work and what remains uncertain. Estimate runtime from comparable completed work, label an ETA as approximate, and do not invent one from GPU utilization alone.

For example, after a specific run has been approved:

```bash
tmux new-session -d -s pruning-approved -c "$PWD" \
  '.venv/bin/forge run benchmark=opt branch.candidates=weights schedule=single_step schedule.target=0.5 runtime.device=cuda:0 > outputs/pruning-approved.log 2>&1'
tmux list-panes -t pruning-approved -F '#{pane_current_command} #{pane_pid}'
tail -n 20 outputs/pruning-approved.log
```

Choose a fresh session/log name and check that the worker is alive, not merely that tmux accepted the command. Do not execute this example as part of reading the handoff.

## Use the existing experiment manager

Forge owns configuration composition, run/artifact discovery, run status, scalar logging and grid execution outcomes. Use `forge.grid(..., subprocess=True)` for isolation. Do not recreate a worker service, run lifecycle, dependency scheduler or generic experiment database here.

Keep project-specific scientific completeness checks and resource/priority/stop-file policy. A Forge `done` status alone does not establish that a requested curve and its bare models are complete. Native baselines retain their own pinned execution environments.

`python -m pruning.sweeps` defaults to inventory. Execution modes create fresh runs unless `--reuse` is explicit. Removing a stop marker or resuming a suspended launcher requires authorization. Creating `outputs/sweep.stop` stops new launches after the active experiment finishes; it does not interrupt that experiment.

## Verification and communication

This is research code: do not add or run automated tests by default. Use a narrowly focused implementation check when actual uncertainty warrants it, or when the user requests tests. Keep synthetic solver/export checks separate from experiment runs. Passing such a check is not experimental evidence that a method is better.

Give concise, meaningful updates during active work. Explain substantive behavior changes and limitations. Do not claim correctness or improved research results just because a refactor ran successfully. If a necessary approval is blocked by a tool or policy, explain the actual reason rather than inventing a project rule.

Do not create notes, reports, experiment tables or logs unless requested. This handoff is an explicitly requested artifact. Do not send messages to other people without explicit authorization.
