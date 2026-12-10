"""Download benchmark inputs, or check cached inputs offline, without loading model weights or running pruning."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from urllib.request import urlopen

from pruning.paths import BASELINE_CACHE, CHECKPOINTS, MODEL_CACHE, ROOT


MNIST = {
    'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}


def fetch(url, path, digest, *, check):
    if not path.is_file():
        if check:
            raise FileNotFoundError(f'Missing {path}; run preparation without --check to download it')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.part')
        try:
            print(f'Downloading {url}', flush=True)
            with urlopen(url, timeout=60) as source, temporary.open('wb') as destination:
                shutil.copyfileobj(source, destination)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Checksum mismatch: {url}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Checksum mismatch: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=('berman', 'opt', 'llama'))
    parser.add_argument('overrides', nargs='*', help='Configuration overrides, as for forge run')
    parser.add_argument('--check', action='store_true', help='Use cached files only; prohibit Hub/dataset downloads')
    args = parser.parse_intermixed_args()
    if args.benchmark == 'berman' and args.overrides:
        parser.error('Berman preparation uses the fixed official checkpoint; overrides apply to language benchmarks')
    if args.check:
        os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    if args.benchmark == 'berman':
        from pruning.baselines.specs import SPECS
        spec = SPECS['berman']
        repo = spec['url'].removeprefix('https://github.com/').removesuffix('.git')
        fetch(f'https://raw.githubusercontent.com/{repo}/{spec["commit"]}/models/SimpleNN_h2_n64.pth',
              CHECKPOINTS / 'berman/simplenn_mnist_official.pt',
              'd9f9be1d2bf6868c3af94647ce9d4e2b3d466969684ed477c0797d1578ab3e15', check=args.check)
        for name, digest in MNIST.items():
            fetch(f'https://ossci-datasets.s3.amazonaws.com/mnist/{name}',
                  BASELINE_CACHE / 'berman/mnist' / name, digest, check=args.check)
    else:
        from forge import compose_cfg
        from huggingface_hub import HfApi, snapshot_download
        from transformers import AutoConfig, AutoTokenizer
        from pruning.data import calibration_tokens
        from pruning.models.language import language_splits

        cfg = compose_cfg(None, [f'benchmark={args.benchmark}', *args.overrides], config_dir=str(ROOT / 'conf'))
        patterns = ['*.json', '*.model', '*.safetensors']
        if not args.check and not any(name.endswith('.safetensors') for name in HfApi().list_repo_files(cfg.benchmark.model)):
            patterns.append('pytorch_model*.bin')
        print(f'{"Checking cached" if args.check else "Preparing"} {cfg.benchmark.model}', flush=True)
        snapshot = Path(snapshot_download(cfg.benchmark.model, cache_dir=MODEL_CACHE,
                                         allow_patterns=patterns, local_files_only=args.check))
        index = next((snapshot / name for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json')
                      if (snapshot / name).is_file()), None)
        weights = ({'model.safetensors'} if (snapshot / 'model.safetensors').is_file() else
                   set(json.loads(index.read_text())['weight_map'].values()) if index else {'pytorch_model.bin'})
        missing = [name for name in weights if not (snapshot / name).is_file()]
        if missing:
            raise FileNotFoundError(f'Missing model shards: {missing}; run preparation without --check')
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=cfg.benchmark.get('tokenizer_fast', False),
                                                   local_files_only=True)
        print('Checking configured calibration and evaluation inputs', flush=True)
        calibration_tokens(tokenizer, cfg.sampling.dataset,
                           max(cfg.sampling.calibration_sequences, cfg.sampling.b_sequences),
                           max(cfg.sampling.context, cfg.sampling.b_context), cfg.sampling.seed)
        language_splits(cfg.benchmark, cfg.sampling, tokenizer, config.max_position_embeddings,
                        validation=bool(cfg.validation))
    print(f'{args.benchmark}: inputs ready; no model forward or pruning was run', flush=True)


if __name__ == '__main__':
    main()
