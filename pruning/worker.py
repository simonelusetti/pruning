"""Process isolation for Forge's in-process grid entry point."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf
from pruning.paths import ROOT


def main(cfg):
    with tempfile.TemporaryDirectory(prefix="pruning-worker-") as directory:
        path = Path(directory) / "config.yaml"
        OmegaConf.save(cfg, path)
        return subprocess.run([sys.executable, "-m", "pruning.worker", str(path)], cwd=ROOT).returncode


if __name__ == "__main__":
    from train import main as experiment
    raise SystemExit(experiment(OmegaConf.load(sys.argv[1])))
