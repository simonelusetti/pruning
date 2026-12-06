from __future__ import annotations
import json
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from forge import ExperimentStore, Selection, artifacts, compose_cfg, grid
from forge.commands import GridRunError
from pruning.compat.configuration import comparable, compatible
from pruning.compat.results import load_result, saved_curve
from pruning.paths import ROOT, OUTPUTS

BENCHMARKS = {'berman': (('berman', 'berman'),),
              'opt': (('sparsegpt', 'opt'), ('slicegpt', 'opt_slicegpt')),
              'mnist_chita': (('chita', 'mnist_chita'),), 'opt_osscar': (('osscar', 'opt_osscar'),)}


def completed(runs=None):
    records = []
    selections = (ExperimentStore(OUTPUTS).all_selections() if runs is None else
                  [Selection(run.experiment, [run]) for run in runs])
    for run, _ in artifacts(selections, 'result.json'):
        try:
            if run.status != 'done':
                continue
            c = run.experiment.config
            if 'schedule' not in c:
                continue
            result = load_result(run)
            if not saved_curve(run.path, result, c):
                continue
            records.append((comparable(c), str(run.path)))
        except (OSError, ValueError):
            continue
    return records


def jobs(*, reuse=False, benchmarks=('berman', 'opt'), native_only=False, chita_tuning=False):
    if chita_tuning:
        benchmarks, native_only = ('mnist_chita',), True
    previous = completed() if reuse else []
    pending, skipped = [], []
    common = ['protocol.save_model=true', 'profiling.enabled=true', 'sampling.refresh=fixed', 'validation=false']
    def add(name, args, *, native, cpu, multi, substeps=0, target=0):
        wanted = comparable(compose_cfg(None, args, config_dir=str(ROOT / 'conf'))) if previous else None
        match = next((path for config, path in previous if compatible(config, wanted)), None)
        if match:
            skipped.append((name, match))
        else:
            pending.append(dict(name=name, args=args, native=native, cpu=cpu,
                                minimum=0 if cpu else 6144 if native else 12288,
                                priority=0 if multi else 1, substeps=substeps, target=target))
    for benchmark in benchmarks:
        cpu = benchmark in {'berman', 'mnist_chita'}
        for method in (() if native_only else ('weights', 'both')):
            args = [f'benchmark={benchmark}', 'branch=pruning', f'branch.candidates={method}', *common,
                    f'branch.estimation.dtype={"float64" if cpu else "float32"}',
                    f'runtime.device={"cpu" if cpu else "cuda:0"}']
            if method == 'both':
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
                            cpu=cpu, multi=multi, substeps=substeps, target=target)
    for program, benchmark in (entry for benchmark in benchmarks for entry in BENCHMARKS[benchmark]):
        for mode in (('multi_step', 'single_step') if program == 'berman' else ('single_step',)):
            multi = mode == 'multi_step'
            for target in ([9] if multi else range(1, 10) if program == 'chita' else range(10)):
                args = [f'benchmark={benchmark}', f'branch=native_{program}',
                        f'protocol={"chita_tuning" if chita_tuning else "paper"}',
                        'protocol.save_model=true', 'profiling.enabled=true', 'validation=false',
                        f'schedule={mode}', f'schedule.target={target / 10:g}',
                        f'runtime.device={"cpu" if program in {"berman", "chita"} else "cuda:0"}']
                if program == 'chita':
                    args += ['branch.options.base_level=0.1']
                if multi:
                    args += ['schedule.step_size=0.1']
                variants = product([10. ** exponent for exponent in range(-5, 4)], (5, 50, 500)) if chita_tuning else [(None, None)]
                for ridge, iterations in variants:
                    suffix = f'/ridge={ridge:g}/iterations={iterations}' if chita_tuning else ''
                    trial = [*args, f'branch.options.l2={ridge}', f'branch.options.num_iterations={iterations}',
                             'forge.on_finish=[]'] if chita_tuning else args
                    add(f'{benchmark}/native_{program}/{mode}/{target * 10}%{suffix}', trial,
                        native=True, cpu=program in {'berman', 'chita'}, multi=multi, target=target)
    return sorted(pending, key=lambda job: (job['priority'], job['name'].split('/')[0],
                                           not job['native'], job['substeps'], job['target'], job['name'])), skipped


def stamp(message):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), message, flush=True)


def run(mode, *, reuse=False, stop_file=None, benchmarks=('berman', 'opt'), native_only=False, chita_tuning=False):
    pending, skipped = jobs(reuse=reuse, benchmarks=benchmarks, native_only=native_only, chita_tuning=chita_tuning)
    if mode == 'inventory':
        print(json.dumps({'missing': dict(Counter('/'.join(j['name'].split('/')[:2]) for j in pending)),
                          'total': len(pending), 'reused': len(skipped), 'reused_ours': [j for j in skipped if '/native_' not in j[0]]}, indent=2))
        return
    if mode != 'all':
        pending = [j for j in pending if j['cpu'] == (mode == 'cpu')]
    os.chdir(ROOT)
    os.environ.update(MPLCONFIGDIR='/tmp/pruning-matplotlib', PYTHONUNBUFFERED='1')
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
        wanted = comparable(compose_cfg(None, job['args'], config_dir=str(ROOT / 'conf')))
        if reuse and any(compatible(config, wanted) for config, _ in completed()):
            stamp(f'SKIP {job["name"]}: complete saved curve now exists')
            continue
        stamp(f'START {job["name"]}; {len(pending)} points remain after this one')
        start = time.monotonic()
        try:
            created = grid(None, [], [job['args']], {}, config_dir=str(ROOT / 'conf'), subprocess=True)
        except GridRunError as error:
            stamp(f'FAILED {job["name"]}: {error.failures}')
            failures.append(job['name'])
        else:
            if not any(compatible(config, wanted) for config, _ in completed(created)):
                stamp(f'INCOMPLETE {job["name"]}: missing required model artifacts or curve targets')
                failures.append(job['name'])
        stamp(f'END {job["name"]}: seconds={time.monotonic() - start:.1f}')
    stamp(f'FINISHED {mode}: failed points={failures}')
    raise SystemExit(bool(failures))



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='1/8-substep comparison grids; fresh runs by default.')
    parser.add_argument('mode', nargs='?', default='inventory', choices=('inventory', 'all', 'cpu', 'gpu'))
    parser.add_argument('--reuse', action='store_true', help='Skip completed matching saved curves instead of rerunning')
    parser.add_argument('--benchmarks', nargs='+', choices=tuple(BENCHMARKS), default=['berman', 'opt'])
    parser.add_argument('--native-only', action='store_true', help='Run only the selected benchmarks\' native baselines')
    parser.add_argument('--chita-tuning', action='store_true', help='CHITA-only ridge/iteration sweep with separate validation metrics')
    parser.add_argument('--stop-file', type=Path, default=OUTPUTS / 'sweep.stop',
                        help='If present, stop after the current experiment without launching another')
    args = parser.parse_args()
    run(args.mode, reuse=args.reuse, stop_file=args.stop_file,
        benchmarks=args.benchmarks, native_only=args.native_only, chita_tuning=args.chita_tuning)
