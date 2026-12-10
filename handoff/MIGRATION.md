# Moving to another machine

There are two independent tasks: installing a fresh clone for new experiments, and carrying over existing results/caches. A clone can fetch its runtime dependencies and benchmark inputs using the commands below. Existing runs, bare checkpoints, credentials and virtual environments are not Git contents. This guide does not authorize interrupting workers or launching experiments.

## Fresh clone

First commit and push the intended source changes from the old host: uncommitted files are not included in a remote clone. Do not copy the old host's virtual environments or absolute output symlinks into a fresh installation.

On the destination, install Git, Python 3.10 or 3.11 with venv support, and a compatible NVIDIA driver if using CUDA:

```bash
git clone https://github.com/simonelusetti/pruning.git
cd pruning
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
# NVIDIA build used by the internal method; omit this line for the default wheel selection.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

The requirements install Forge directly from commit `32c07b877fea81ea91df29d2867160906076e898`, verified present on its remote. No sibling Forge checkout is required. Git access to both repositories must work on the destination. A developer can deliberately override that installation with a sibling editable checkout, but it is not part of the default setup.

Prepare only the benchmarks needed:

```bash
python -m pruning.prepare berman
python -m pruning.prepare opt
python -m pruning.prepare llama validation=false
```

This downloads assets and checks the configured data loaders. It does not construct a language model, allocate its weights on a GPU, run a forward pass or launch pruning. Berman's checkpoint is the pinned author's `models/SimpleNN_h2_n64.pth`, copied byte-for-byte; the checkpoint and all four MNIST files have SHA-256 checks. Language models use the project Hub cache, with safetensors preferred over duplicate PyTorch weight files. Configuration overrides must match the eventual run. Preparation for native methods with different data settings remains covered by the [baseline guide](../pruning/baselines/README.md).

### Llama-2-7B

`benchmark=llama` selects [`meta-llama/Llama-2-7b-hf`](https://huggingface.co/meta-llama/Llama-2-7b-hf), with 32 layers. Its native position limit is 4096, but the decided comparison explicitly uses 2048-token calibration and evaluation windows. This is a gated download: the Hugging Face account must accept Meta's licence, and its access token must be available on the destination, through login or `HF_TOKEN`. Weights total roughly 13.5 GB and are downloaded separately from Git. Do not put credentials in the repository or migration archives. Native adapters also propagate `HF_TOKEN` under the environment name understood by older pinned Hub clients.

The default internal inputs are C4 training calibration, 128 sequences of 2048 tokens, and WikiText-2 test reporting. Preparation uses the existing sampling/tokenization functions. It also prepares validation inputs when validation is enabled. To verify the configured inputs entirely offline after download or cache transfer:

```bash
python -m pruning.prepare llama validation=false --check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

The offline check verifies the presence of every indexed weight shard, loads configuration/tokenizer metadata and exercises the configured data preparation. It does not verify a 7B forward pass or certify that pruning will fit. It does not hash the multi-gigabyte weight files again; downloads use the Hub cache machinery. The earlier cached-input check on this host covered LLaMA-1; it is not a Llama-2 access or runtime check. The user explicitly withdrew the requested Llama timing; do not run it as part of setup.

Use `protocol=shared` for the decided comparison. Its calibration/evaluation settings are in `conf/sampling/shared.yaml`, and the selected methods are in `conf/comparison/llama2.yaml`. The original `llama_wanda`, `llama_flap` and `llama_llm_pruner` benchmarks explicitly retain their LLaMA-1 model and native protocols. Removing a method from the shared comparison does not remove its implementation. Inspect the plan with `python -m pruning.sweeps inventory --paper --comparison llama2`; this is read-only. Future authorized execution uses the same `pruning.sweeps` queue, with `--paper --comparison llama2`, and writes `outputs/plots/paper/llama2.queue.json` and `llama2.png` separately from the beta comparison.

**Memory remains a separate constraint.** The current internal method places the model, selected-module curvature factors and pruning state on one explicit device; it has no automatic multi-GPU sharding or CPU offload. Several smaller GPUs do not combine into one larger allocation. FP16 model storage alone is about 13.5 GB; global K-FAC statistics, inverses, candidate state, compensation and output verification add substantial memory. The default curvature dtype is FP64, independently of the model's FP16 dtype. Mixed-candidate OPT runs have already exhausted this shared 32-GB GPU. A successful asset check is not evidence that an 80-GB GPU, or any other unmeasured configuration, can run the full LLaMA experiment.

Each evaluated step saves a bare full-shape model by default. Ten evaluated points can therefore consume roughly 135 GB for LLaMA weights alone, in addition to the download cache, dataset extraction and other artifacts. Provision separate output storage before a long run. A fresh clone uses ordinary project-relative `outputs/` directories; no `/home/simonelusetti` or `/mnt/storage` path is required.

After selecting the machine and explicitly authorizing experiment settings, launch through Forge in tmux as usual. Setup/preparation commands above launch no experiments. Prior failed targets are not automatically restarted by migration.

## What must come across

| Material | Why it matters |
| --- | --- |
| Project tree, `.git`, uncommitted/untracked work, `conf/`, `sources/`, `handoff/` | The current research state is more than a remote Git revision. Preserve the reference archive and historical handoff bundles. |
| Sibling `forge/` checkout, if it has deliberate local changes | Default fresh installs fetch the pinned remote Forge revision. Preserve a development checkout separately when it differs. The November handoff's Forge archive is obsolete. |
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
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r pruning/baselines/envs/berman.txt
```

Use a CUDA-enabled build of the pinned PyTorch version compatible with the new GPU/driver. The observed project environment used Python 3.10.12 and torch 2.8.0+cu128. CPU execution remains available for internal methods and Berman. See [STATE.md](STATE.md) and [environments/main.json](environments/main.json) for the recorded packages.

The [baseline guide](../pruning/baselines/README.md) gives the native environment requirements. Recreate these interpreter paths:

| Environment | Destination path | Observed Python |
| --- | --- | --- |
| SparseGPT, Wanda, FLAP | `outputs/envs/published_llm/bin/python` | 3.9.25 |
| SliceGPT | `outputs/envs/slicegpt/bin/python` | 3.11.18 |
| LLM-Pruner | `outputs/envs/llm_pruner/bin/python` | 3.9.25 |
| OSSCAR | `outputs/envs/osscar/bin/python` | 3.9 |
| CHITA++ and CBS-S | `outputs/envs/chita/bin/python` | 3.9 |
| LLM Surgeon | `outputs/envs/surgeon/bin/python` | 3.9 |
| Berman | `.venv/bin/python` | 3.10.12 |

The four JSON files under [environments/](environments/) record observed distributions, including transitive versions. They are reference inventories, not tested cross-machine lockfiles: CUDA wheel channels and Python versions still need to match. Install the project-specific Forge from the pinned Git requirement, not an unrelated public package with the same name or the old temporary installation URL. Keep legacy baselines isolated rather than forcing them into the main environment. Rebuild them using the environment recipes in the baseline guide; legacy PyTorch versions may not support a newer GPU architecture even when the main environment does.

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
