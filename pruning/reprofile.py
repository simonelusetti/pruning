"""Remeasure saved language-model curve points without rerunning pruning or changing raw results."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def measure(jobs, inputs_path, device):
    import torch
    from pruning.checkpoints import load_checkpoint
    from pruning.profiling import IMPLEMENTATION, measure_model

    inputs = load_checkpoint(inputs_path)
    digest = hashlib.sha256(inputs.numpy().tobytes()).hexdigest()
    references, failures = {}, 0
    for job in jobs:
        torch.set_num_threads(job['threads'])
        root = Path(job['run'])
        settings, policy = job['profiling'], job['compaction']
        forward_kwargs = job.get('forward_kwargs', {'use_cache': False})
        profile = {'implementation': IMPLEMENTATION, 'inputs_source': inputs_path,
                   'input_sha256': digest, 'points': {}}
        hardware = torch.cuda.get_device_name(device) if torch.device(device).type == 'cuda' else 'cpu'
        identity = json.dumps([IMPLEMENTATION, str(torch.__version__), hardware, settings, policy, device, digest], sort_keys=True)
        output = root / 'profiles' / (hashlib.sha256(identity.encode()).hexdigest()[:16] + '.json')
        output.parent.mkdir(exist_ok=True)
        if output.exists():
            profile = json.loads(output.read_text())
        if list(inputs.shape) != job['input_shape']:
            raise ValueError(f'Input workload differs from saved setting: {root}')
        key = json.dumps([job['model'], settings, policy, device, digest], sort_keys=True)

        def save():
            temporary = output.with_suffix('.tmp')
            temporary.write_text(json.dumps(profile, indent=2) + '\n')
            temporary.replace(output)

        if job['native']:
            from pruning.baselines.native_reference import measure_reference
            if key not in references:
                references[key] = measure_reference(job['model'], inputs, {'compaction': policy, 'profiling': settings}, device)
            profile['bare_inference'] = references[key]
            profile['bare_inference']['workload']['input_sha256'] = digest
            save()
        for artifact, target in job['points'].items():
            previous = profile['points'].get(artifact, {})
            if previous.get('status') == 'ok':
                if target == 0 and not job['native']:
                    references.setdefault(key, previous)
                continue
            if target == 0 and not job['native'] and key in references:
                result = references[key]
            else:
                payload = load_checkpoint(root / artifact)
                model = payload['model'].eval().requires_grad_(False)
                result = measure_model(model, (inputs,), forward_kwargs, device, policy, settings)
                del model, payload
                gc.collect()
                if target == 0 and not job['native']:
                    references[key] = result
            profile['points'][artifact] = result
            result['workload']['input_sha256'] = digest
            save()
            failures += result['status'] != 'ok'
            print(f"{root.parent.name}/{root.name} target={target:g} {result['status']} "
                  f"peak_MiB={result.get('peak_memory_bytes', 0) / 2**20:.2f} "
                  f"fallback={result.get('compaction_fallback')} {result.get('error', '')}", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('setting', nargs='?')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--measure', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        job = json.loads(args.measure.read_text())
        raise SystemExit(bool(measure(job['jobs'], job['inputs'], job['device'])))
    if not args.setting:
        parser.error('A saved language-model plot setting is required')

    from forge import ExperimentStore
    from omegaconf import OmegaConf
    from pruning.paths import ROOT, OUTPUTS
    from pruning.results import load_runs
    from pruning.baselines.native import prepare_native

    curves = load_runs(OUTPUTS, args.setting)
    database = ExperimentStore(OUTPUTS)
    sources = {Path(row.get('_run_path', run.path)) for run, result in curves.values() for row in result['curve']
               if row.get('model_artifact')}
    inputs = args.inputs or next((run.path / 'native/inference_inputs.pt' for run, _ in curves.values()
                                 if (run.path / 'native/inference_inputs.pt').is_file()), None)
    if inputs is None:
        parser.error('Provide --inputs with the fixed inference token tensor for this setting')
    groups = {}
    for path in sorted(sources):
        run = database.load_run(path.parent.name, path.name)
        cfg = OmegaConf.merge(run.experiment.config, {'runtime': run.config})
        raw = json.loads((path / 'result.json').read_text())
        native = cfg.branch.name == 'native'
        program = cfg.branch.options.program if native else None
        points = {row['model_artifact']: row['target_sparsity'] for row in raw['curve']
                  if row.get('model_artifact') and (path / row['model_artifact']).is_file()}
        job = {'run': str(path), 'points': points, 'native': native, 'model': cfg.benchmark.model,
               'threads': cfg.runtime.get('threads', 8),
               'input_shape': [cfg.profiling.batch_size, cfg.sampling.heldout_context],
               'compaction': None if native else OmegaConf.to_container(cfg.compaction, resolve=True),
               'profiling': OmegaConf.to_container(cfg.profiling, resolve=True)}
        groups.setdefault(program, []).append((cfg, job))
    cache = OUTPUTS / 'cache' / 'profiling'
    cache.mkdir(exist_ok=True)
    failed = 0
    for program, entries in groups.items():
        print(f"Remeasuring {program or 'internal'}: {len(entries)} saved runs", flush=True)
        jobs = [job for _, job in entries]
        if program is None:
            failed += measure(jobs, str(inputs.resolve()), args.device)
        else:
            cfg = entries[0][0]
            cfg.runtime.device = args.device
            _, python, env, _ = prepare_native(cfg, program)
            manifest = cache / f'{args.setting}-{program}.json'
            manifest.write_text(json.dumps({'jobs': jobs, 'inputs': str(inputs.resolve()), 'device': args.device}))
            result = subprocess.run([python, '-u', '-m', 'pruning.reprofile', '--measure', str(manifest)], env=env, cwd=ROOT)
            failed += result.returncode != 0
    subprocess.run([sys.executable, '-m', 'pruning.plot_results', args.setting], check=True, cwd=ROOT)
    raise SystemExit(bool(failed))


if __name__ == '__main__':
    main()
