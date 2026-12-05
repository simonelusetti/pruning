# Moving to another machine

Transfer the current working tree, its sibling Forge checkout and the data behind output symlinks. Recreate Python environments for the destination. This guide prepares the move; it does not authorize interrupting the current worker or starting experiments on the new host.

## What must come across

| Material | Why it matters |
| --- | --- |
| Project tree, `.git`, uncommitted/untracked work, `conf/`, `sources/`, `handoff/` | The current research state is more than a remote Git revision. Preserve the reference archive and historical handoff bundles. |
| Sibling `forge/` checkout and its working changes | Forge is a separate dependency; the November handoff's Forge archive is obsolete. |
| `outputs/xps/` | Saved configurations, run metadata, curves and all per-point bare checkpoints; copy the whole tree. |
| `outputs/checkpoints/` | Shared source-model checkpoints, including the official Berman SimpleNN. |
| `outputs/cache/` | Model and dataset caches, MNIST inputs and other external inputs. Scratch factors can be omitted. |
| `outputs/vendor/` | Pinned native baseline repositories and their provenance. These can also be fetched again from the recorded revisions. |
| Local `outputs/plots/`, `outputs/reports/`, `outputs/run_source/` and current logs | Figures, historical reports, frozen experiment source and launch history. |

Other retained storage directories, such as `stored/` and `quarantine/`, contain historical material. Preserve them with the storage tree rather than deleting them during migration.

The current project root is `/home/simonelusetti/pruning`; its sibling is `/home/simonelusetti/forge`. Most bulky output entries are **absolute symlinks** into `/mnt/storage/simonelusetti/pruning/outputs/`. Copying only the symlinks leaves the new machine without their data. Conversely, recursively dereferencing every link can follow frozen-source links back into the project and duplicate whole trees. Copy the physical storage tree and recreate the top-level links explicitly.

Virtual environments contain machine/path-specific executables and native libraries. Rebuild `.venv` and `outputs/envs/`; do not rely on copying them as working installations. Tmux sessions and an in-flight process do not migrate with the files.

## Example file transfer

The following commands run **on the destination**, using fresh destination directories. Replace `OLD_HOST`, `/new/work` and `/new/storage` with the actual locations. The source paths below describe the current host.

```bash
mkdir -p /new/work/pruning /new/work/forge /new/storage/pruning/outputs

# Include the working trees and Git metadata; rebuild environments separately.
rsync -a --exclude='.venv/' --exclude='outputs/' \
  --exclude='.agents/' --exclude='.codex/' --exclude='.aws/' \
  OLD_HOST:/home/simonelusetti/pruning/ /new/work/pruning/
rsync -a --exclude='.venv/' \
  OLD_HOST:/home/simonelusetti/forge/ /new/work/forge/

# Transfer the data itself, rather than the project's links to it.
rsync -a --exclude='/envs/' --exclude='/cache/pruning_scratch/' \
  OLD_HOST:/mnt/storage/simonelusetti/pruning/outputs/ /new/storage/pruning/outputs/

mkdir -p /new/work/pruning/outputs
for name in xps cache checkpoints vendor envs stored quarantine; do
  mkdir -p /new/storage/pruning/outputs/$name
  ln -s /new/storage/pruning/outputs/$name /new/work/pruning/outputs/$name
done

# These directories live in the project, not the bulk storage tree.
for name in plots reports run_source; do
  rsync -a OLD_HOST:/home/simonelusetti/pruning/outputs/$name/ \
    /new/work/pruning/outputs/$name/
done

# Carry the current launch logs and any stop marker without following other links.
rsync -a --include='/pruning-new-20261204.log' \
  --include='/pruning-frozen-20261204.log' --include='/sweep.stop' --exclude='*' \
  OLD_HOST:/home/simonelusetti/pruning/outputs/ /new/work/pruning/outputs/
```

This preserves the old raw data and creates fresh environment locations. Recreate any additional historical output links you need from the transferred storage tree. `run_source/` is copied without following its internal links; those old absolute links are provenance, not a ready-to-run destination launcher. Changing only `forge.store` would not redirect all of this project's model/data paths.

An initial transfer can happen while experiments run, but it is not a consistent final snapshot. When the old worker has finished, or after an explicitly authorized stop, repeat the data/local-output transfer to collect the final artifacts. Do not use deletion/mirroring options that could erase destination work. Preserve an existing stop marker.

If the user decides to drain the queue on the old host, `touch outputs/sweep.stop` from its project root prevents launches after the current experiment finishes. Do not create/remove the marker, kill the worker or launch its continuation merely because this document describes how.

## Recreate the environments

From the destination project:

```bash
cd /new/work/pruning
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ../forge
python -m pip install torchvision==0.23.0 nngeometry==0.4
```

Use a CUDA-enabled build of the pinned PyTorch version compatible with the new GPU/driver. The observed project environment used Python 3.10.12 and torch 2.8.0+cu128. CPU execution remains available for internal methods and Berman. See [STATE.md](STATE.md) and [environments/main.json](environments/main.json) for the recorded packages.

The [baseline guide](../pruning/baselines/README.md) gives the native environment requirements. Recreate these interpreter paths:

| Environment | Destination path | Observed Python |
| --- | --- | --- |
| SparseGPT, Wanda, FLAP | `outputs/envs/published_llm/bin/python` | 3.9.25 |
| SliceGPT | `outputs/envs/slicegpt/bin/python` | 3.11.18 |
| LLM-Pruner | `outputs/envs/llm_pruner/bin/python` | 3.9.25 |
| Berman | `.venv/bin/python` | 3.10.12 |

The four JSON files under [environments/](environments/) record observed distributions, including transitive versions. They are reference inventories, not tested cross-machine lockfiles: CUDA wheel channels and Python versions still need to match. Install Forge from its source checkout, not a public package with the same name or the old temporary installation URL. Keep legacy baselines isolated rather than forcing them into the main environment.

If vendor sources were not transferred, fetch their pinned revisions with:

```bash
python -m pruning.baselines.bootstrap
```

This fetches repositories only. It does not create their environments or launch pruning. Native launchers check required package/source versions. A new GPU may expose limitations in an old pinned runtime; record that incompatibility instead of silently upgrading the baseline or substituting a smaller experiment.

## Check the transfer without starting experiments

```bash
git status --short
git -C ../forge status --short
python -c "import forge, torch; print(forge.__file__); print(torch.__version__, torch.cuda.is_available())"
python -m pruning.sweeps inventory --reuse
```

Compare source revisions with the handoff state. Confirm the Berman checkpoint and all four MNIST gzip files are present, the expected language-model caches resolve, and sampled saved curve rows resolve their `model_artifact` files. Current checkpoint links are relative to their run folders, so preserve that layout. Native model files also require the corresponding pinned classes/environment when loading.

Run discovery and inventories are read-only; a fresh inventory without `--reuse` describes the configured grid, not the jobs actually still missing. Historical incomplete/stale statuses and per-point resource failures require inspection. Do not rewrite old configs, signatures or statuses just to make discovery or plots look complete.

You can regenerate plots from copied results with `python -m pruning.plot_results`. Missing resource measurements cannot be reconstructed from losses alone; they need the saved bare model and a compatible measurement environment. Reprofiling and new pruning runs are separate tasks.

Before launching anything on the destination, agree on the desired experiment settings and algorithm generation. A bare checkpoint preserves the model for analysis/resource measurement; it is not a portable snapshot of the running Python process or a guarantee of exact mid-run resume. Keep the old host's data until the transfer has been verified.
