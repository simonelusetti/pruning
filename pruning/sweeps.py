from __future__ import annotations
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pruning.configuration import canonical_config

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(MPLCONFIGDIR='/tmp/pruning-matplotlib', PYTHONUNBUFFERED='1')


def compatible(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return all(compatible(a[k], b[k]) for k in a.keys() & b.keys())
    return a == b


def comparable(c):
    c = OmegaConf.to_container(canonical_config(c), resolve=True)
    c.pop('runtime', None)
    c.pop('forge', None)
    c.pop('compaction', None)
    c.pop('profiling', None)
    c.get('protocol', {}).pop('save_model', None)
    c['branch'].setdefault('affine', True)  # Distinguish archived runs with frozen biases.
    c['branch'].setdefault('embedding_head', False)
    if c['branch']['name'] == 'joint_submodular':
        c['branch'].setdefault('constraint_patterns', 'basic')
    if c['branch']['name'] == 'native':
        c.pop('sampling', None)
    return c


def saved_curve(path, result, config):
    config = canonical_config(config)
    if result.get("status") != "complete":
        return False
    if (config.branch.name == "joint_submodular" and config.branch.get("constraint_patterns") == "attention" and
            config.branch.get("moduel_damage") == "constraint" and
            result.get("constraint_implementation") != "fixed-realizations-v1"):
        return False
    if (config.branch.name == "joint_submodular" or
            config.branch.name == "singular" and config.branch.unit != "weight"):
        if result.get("bias_bookkeeping") != "folded-v1":
            return False
    curve = [row for row in result.get("curve", []) if "heldout_loss" in row]
    if not curve:
        return False
    for row in curve:
        artifact = row.get("model_artifact")
        if not artifact or not (path / artifact).is_file() or (path / artifact).stat().st_size == 0:
            return False
    from pruning.engine import targets
    expected = set(round(value, 10) for value in targets(config.schedule))
    if config.branch.name != "native" or config.branch.options.program == "berman":
        expected.add(0.)
    return expected <= {round(row.get("target_sparsity", 0), 10) for row in curve}


def completed(paths=None):
    records = []
    for p in paths if paths is not None else (ROOT / 'outputs/xps').glob('*/*/meta.json'):
        try:
            if json.loads(p.read_text()).get('status') != 'done':
                continue
            c = OmegaConf.load(p.parent.parent / 'config.yaml')
            if 'schedule' not in c:
                continue
            result = json.loads((p.parent / 'result.json').read_text())
            if not saved_curve(p.parent, result, c):
                continue
            records.append((comparable(c), result, str(p.parent.relative_to(ROOT))))
        except (OSError, ValueError):
            continue
    return records


def jobs(*, reuse=False):
    previous = completed() if reuse else []
    pending, skipped = [], []
    common = ['protocol.save_model=true', 'profiling.enabled=true', 'sampling.refresh=fixed', 'validation=false']
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base=None):
        def add(name, args, *, native, cpu, multi, substeps=0, target=0):
            wanted = comparable(compose(config_name='config', overrides=args))
            match = next((path for config, _, path in previous if compatible(config, wanted)), None)
            if match:
                skipped.append((name, match))
            else:
                pending.append(dict(name=name, args=args, native=native, cpu=cpu,
                                    minimum=0 if cpu else 6144 if native else 12288,
                                    priority=0 if multi else 1, substeps=substeps, target=target))
        for benchmark in ('berman', 'opt'):
            for method in ('singular', 'joint_submodular'):
                args = [f'benchmark={benchmark}', f'branch={method}', *common,
                        f'branch.estimation.dtype={"float64" if benchmark == "berman" else "float32"}',
                        f'runtime.device={"cpu" if benchmark == "berman" else "cuda:0"}']
                if method == 'joint_submodular':
                    args += ['branch.moduel_damage=constraint', 'branch.constraint_patterns=attention']
                for substeps in (1, 8):
                    for mode in ('multi_step', 'single_step'):
                        multi = mode == 'multi_step'
                        curve = [*args, f'branch.substeps={substeps}',
                                 f'branch.substep_curvature={str(substeps > 1).lower()}', f'schedule={mode}']
                        if multi:
                            curve += ['schedule.step_size=0.1']
                        for target in ([9] if multi else range(1, 10)):
                            add(f'{benchmark}/{method}/{mode}/{substeps}-substeps/{target * 10}%',
                                [*curve, f'schedule.target={target / 10:g}'], native=False,
                                cpu=benchmark == 'berman', multi=multi, substeps=substeps, target=target)
        for program, benchmark in (('berman', 'berman'), ('sparsegpt', 'opt'), ('slicegpt', 'opt_slicegpt')):
            for mode in (('multi_step', 'single_step') if program == 'berman' else ('single_step',)):
                multi = mode == 'multi_step'
                for target in ([9] if multi else range(10)):
                    args = [f'benchmark={benchmark}', f'branch=native_{program}', 'protocol=paper',
                            'protocol.save_model=true', 'profiling.enabled=true', 'validation=false',
                            f'schedule={mode}', f'schedule.target={target / 10:g}',
                            f'runtime.device={"cpu" if program == "berman" else "cuda:0"}']
                    if multi:
                        args += ['schedule.step_size=0.1']
                    add(f'{benchmark}/native_{program}/{mode}/{target * 10}%', args,
                        native=True, cpu=program == 'berman', multi=multi, target=target)
    return sorted(pending, key=lambda job: (job['priority'], job['name'].split('/')[0],
                                           not job['native'], job['substeps'], job['target'], job['name'])), skipped


def stamp(message):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), message, flush=True)


def run(mode, *, reuse=False, stop_file=None):
    pending, skipped = jobs(reuse=reuse)
    if mode == 'inventory':
        print(json.dumps({'missing': dict(Counter('/'.join(j['name'].split('/')[:2]) for j in pending)),
                          'total': len(pending), 'reused': len(skipped), 'reused_ours': [j for j in skipped if '/native_' not in j[0]]}, indent=2))
        return
    if mode != 'all':
        pending = [j for j in pending if j['cpu'] == (mode == 'cpu')]
    stamp(f'{mode} queue: {len(pending)} jobs; {"reuse completed" if reuse else "fresh reruns"}; all single-step jobs last')
    failures = []
    last_wait = 0
    while pending:
        if stop_file is not None and stop_file.exists():
            stamp(f'STOP: {stop_file} exists; no further jobs launched')
            return
        phase = pending[0]['priority']
        if mode in {'gpu', 'all'}:
            result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                    text=True, capture_output=True)
            free = int(result.stdout.strip()) if result.returncode == 0 else -1
            index = next((i for i, j in enumerate(pending) if j['priority'] == phase and free >= j['minimum']), None)
            if index is None:
                if time.monotonic() - last_wait >= 300:
                    minimum = min(job["minimum"] for job in pending if job["priority"] == phase)
                    stamp(f'WAIT: {free} MiB free; need {minimum} MiB; {len(pending)} points pending')
                    last_wait = time.monotonic()
                time.sleep(30)
                continue
        else:
            index = 0
        job = pending.pop(index)
        with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base=None):
            wanted = comparable(compose(config_name='config', overrides=job['args']))
        if reuse and any(compatible(config, wanted) for config, _, _ in completed()):
            stamp(f'SKIP {job["name"]}: complete saved curve now exists')
            continue
        command = [str(ROOT / '.venv/bin/forge'), 'run', *job['args']]
        stamp(f'START {job["name"]}; {len(pending)} points remain after this one')
        stamp('COMMAND ' + ' '.join(command))
        before = set((ROOT / 'outputs/xps').glob('*/*/meta.json'))
        start = time.monotonic()
        status = subprocess.run(command, cwd=ROOT).returncode
        stamp(f'END {job["name"]}: exit={status}, seconds={time.monotonic() - start:.1f}')
        created = set((ROOT / 'outputs/xps').glob('*/*/meta.json')) - before
        if not status and not any(compatible(config, wanted) for config, _, _ in completed(created)):
            stamp(f'INCOMPLETE {job["name"]}: missing required model artifacts or curve targets')
            status = 1
        if status:
            failures.append(job['name'])
    stamp(f'FINISHED {mode}: failed points={failures}')
    raise SystemExit(bool(failures))



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Authorized Berman/OPT 1/8-substep grid; fresh reruns by default.')
    parser.add_argument('mode', nargs='?', default='inventory', choices=('inventory', 'all', 'cpu', 'gpu'))
    parser.add_argument('--reuse', action='store_true', help='Skip completed matching saved curves instead of rerunning')
    parser.add_argument('--stop-file', type=Path, default=ROOT / 'outputs' / 'sweep.stop',
                        help='If present, stop after the current experiment without launching another')
    args = parser.parse_args()
    run(args.mode, reuse=args.reuse, stop_file=args.stop_file)
