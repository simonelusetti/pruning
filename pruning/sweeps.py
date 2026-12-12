from __future__ import annotations
import json
import math
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from forge import ExperimentStore, Selection, artifacts, compose_cfg, grid
from forge.commands import GridRunError
from pruning.results import comparable, current_generation, load_result, saved_curve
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
            if c.branch.name == 'pruning' and result.get('experiment_generation') != current_generation(c):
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
        match = next((path for config, path in previous if config == wanted), None)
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


def _free_gpu():
    visible = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    cmd = ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits']
    if visible:
        cmd += ['--id=' + ','.join(visible)]
    available = subprocess.run(cmd, capture_output=True, text=True)
    if available.returncode != 0:
        return None, 0
    devices = []
    for ordinal, line in enumerate(available.stdout.splitlines()):
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 2 and parts[1].isdigit():
            devices.append((ordinal if visible else int(parts[0]), int(parts[1])))
    return max(devices, key=lambda p: p[1]) if devices else (None, 0)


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
        if reuse and any(config == wanted for config, _ in completed()):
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
            if not any(config == wanted for config, _ in completed(created)):
                stamp(f'INCOMPLETE {job["name"]}: missing required model artifacts or curve targets')
                failures.append(job['name'])
        stamp(f'END {job["name"]}: seconds={time.monotonic() - start:.1f}')
    stamp(f'FINISHED {mode}: failed points={failures}')
    raise SystemExit(bool(failures))




def paper_jobs(comparison=None):
    """The two controlled paper settings; references are separate from positive targets."""
    common = ['protocol.save_model=true', 'profiling.enabled=true', 'validation=false', 'forge.on_finish=[]']
    jobs = []
    if comparison is not None:
        from omegaconf import OmegaConf
        plan = OmegaConf.load(ROOT / 'conf/comparison' / f'{comparison}.yaml')
    def add(curve, benchmark, branch, targets, cpu, extra=(), multi=False):
        for target in targets:
            args = [f'benchmark={benchmark}', f'branch={branch}', *common, *extra,
                    f'schedule={"multi_step" if multi else "single_step"}', f'schedule.target={target:g}',
                    f'runtime.device={"cpu" if cpu else "cuda:0"}']
            if branch != 'pruning':args += ['protocol=paper']
            if multi:args += ['schedule.step_size=0.1']
            jobs.append(dict(name=f'{benchmark}/{curve}/{100*target:g}%', curve=curve,
                             setting=comparison or ('mnist' if benchmark == 'berman' else 'opt125m'), args=args,
                             target=target, targets=[0., *[x/10 for x in range(1,10)]] if multi else [target],
                             cpu=cpu, minimum=0 if cpu else 12288 if branch=='pruning' else 6144,
                             status='pending'))
            if comparison is not None:
                jobs[-1]['args'] = [a for a in args if not a.startswith('protocol=')] + [f'protocol={plan.protocol}']
                jobs[-1]['minimum'] = max(jobs[-1]['minimum'], plan.get('minimum_free_mib', 0))
    if comparison is not None:
        for candidates, substeps in product(plan.candidates, plan.substeps):
            scope = plan.get('scope', 'global')
            module_curvature = bool(plan.get('module_curvature', False))
            args = [f'branch.candidates={candidates}', f'branch.substeps={substeps}',
                    f'branch.substep_curvature={str(substeps > 1).lower()}', f'branch.scope={scope}',
                    f'branch.module_curvature={str(module_curvature).lower()}', 'branch.embedding_head=true']
            if plan.get('estimation_dtype'):
                args += [f'branch.estimation.dtype={plan.estimation_dtype}']
            if plan.get('cg_rtol') is not None:
                args += [f'branch.options.cg_rtol={plan.cg_rtol}']
            if plan.get('cg_max_iterations') is not None:
                args += [f'branch.options.cg_max_iterations={plan.cg_max_iterations}']
            if candidates != 'weights':
                args += ['branch.moduel_damage=constraint', 'branch.constraint_patterns=attention']
            add(f'{candidates}-{substeps}', plan.benchmark, 'pruning', [max(plan.targets)], False, args, multi=True)
        for method in plan.methods:
            add(method, plan.benchmark, f'native_{method}', [0., *plan.targets], False)
        return jobs
    for benchmark in ('berman','opt'):
        for candidates, substeps in product(('weights','both'),(1,8)):
            args = [f'branch.candidates={candidates}', f'branch.substeps={substeps}',
                    f'branch.substep_curvature={str(substeps>1).lower()}', 'branch.scope=global',
                    'branch.module_curvature=false', 'branch.embedding_head=true', 'sampling.refresh=fixed',
                    f'branch.estimation.dtype={"float64" if benchmark=="berman" else "float32"}']
            if candidates=='both':args += ['branch.moduel_damage=constraint','branch.constraint_patterns=attention']
            add(f'{candidates}-{substeps}',benchmark,'pruning',[.9],benchmark=='berman',args,multi=True)
    for curve,benchmark,branch,cpu,extra,reference in (
        ('SparseGPT','opt','native_sparsegpt',False,(),True),
        ('SliceGPT','opt_paper_slicegpt','native_slicegpt',False,(),True),
        ('Wanda','opt_wanda','native_wanda',False,(),True),
        ('OSSCAR','opt_osscar125m','native_osscar',False,(),True),
        ('LLM Surgeon','opt','native_surgeon',False,(),True),
        ('Magnitude','berman','native_berman',True,('branch.options.scheme=magnitude',),False),
        ('Berman Fisher','berman','native_berman',True,('branch.options.scheme=f_dist_iterative',),False),
        ('CHITA','berman','native_chita_berman',True,(),False),
        ('CHITA (first-order off)','berman','native_chita_berman',True,('branch.options.first_order_term=false',),False),
        ('CBS-S','berman','native_cbs',True,(),False)):
        add(curve,benchmark,branch,([0.] if reference else [])+[x/10 for x in range(1,10)],cpu,extra)
    return jobs


def paper_complete(run, job):
    result = load_result(run)
    points = {round(row['target_sparsity'], 10): row for row in result.get('curve', [])}
    return all(t in points and 'heldout_loss' in points[t] and points[t].get('model_artifact') and
               (run.path / points[t]['model_artifact']).is_file() and
               points[t].get('inference', {}).get('status') == 'ok' for t in job['targets'])


def paper_inventory(comparison=None):
    from omegaconf import OmegaConf
    from pruning.baselines.specs import native_spec
    records = []
    for run, _ in artifacts(ExperimentStore(OUTPUTS).all_selections(), 'result.json'):
        c = run.experiment.config
        if run.status == 'done' and c.branch.name in {'pruning', 'native'} and 'schedule' in c:
            records.append((run, c))
    jobs = paper_jobs(comparison)
    for job in jobs:
        wanted = compose_cfg(None, job['args'], config_dir=str(ROOT / 'conf'))
        candidates = []
        for run, c in records:
            if (c.benchmark.name != wanted.benchmark.name or c.branch.name != wanted.branch.name or
                    not math.isclose(c.schedule.target, job['target']) or c.validation or
                    c.protocol.get('mode') != wanted.protocol.get('mode') or c.protocol.get('tuning', False) or
                    c.protocol.get('seed') != wanted.protocol.get('seed')):
                continue
            if c.branch.name == 'pruning':
                groups = ('branch', 'schedule', 'sampling', 'sharing', 'benchmark')
                if any((OmegaConf.to_container(c[k], resolve=True) if k in c else {}) !=
                       OmegaConf.to_container(wanted[k], resolve=True) for k in groups):
                    continue
            elif dict(c.branch.options) != dict(wanted.branch.options) or c.schedule.mode != wanted.schedule.mode:
                continue
            elif wanted.protocol.get('mode') == 'shared' and any(
                    OmegaConf.to_container(c[k], resolve=True) != OmegaConf.to_container(wanted[k], resolve=True)
                    for k in ('benchmark', 'sampling')):
                continue
            candidates.append(run)
        for run in sorted(candidates, key=lambda r: r.launched_on, reverse=True):
            result = load_result(run)
            if wanted.branch.name == 'pruning':
                if result.get('experiment_generation') != current_generation(wanted):
                    continue
            else:
                program = wanted.branch.options.program
                if result.get('source_commit') != native_spec(program, wanted.benchmark.name)['commit']:
                    continue
                if program == 'cbs' and result.get('native_adapter') != 'cbs-s-v1':
                    continue
            if paper_complete(run, job):
                job.update(status='reused', run_path=str(run.path))
                break
    manifest = {'jobs': jobs, 'excluded': [{'curve': 'Thrash et al. (2026)', 'status': 'unavailable',
            'targets': [x / 10 for x in range(1, 10)],
            'reason': 'No verified official implementation is integrated; excluded pending source review.'}]}
    if comparison is not None:
        manifest['title'] = OmegaConf.load(ROOT / 'conf/comparison' / f'{comparison}.yaml').title
    return manifest


def paper_profiles(manifest, stop_file=None):
    """Refresh resources from reused bare models when profiling code has changed."""
    import torch
    from omegaconf import OmegaConf
    from pruning.baselines.native import prepare_native
    from pruning.profiling import IMPLEMENTATION
    groups = {}
    database = ExperimentStore(OUTPUTS)
    for path in dict.fromkeys(j['run_path'] for j in manifest['jobs']
                              if j['status'] in {'reused', 'done'}):
        path = Path(path)
        run = database.load_run(path.parent.name, path.name)
        cfg = OmegaConf.merge(run.experiment.config, {'runtime': run.config})
        if cfg.branch.name != 'native':
            continue
        result = load_result(run)
        points = {p['model_artifact']: p['target_sparsity'] for p in result['curve']
                  if p.get('model_artifact') and p.get('inference', {}).get('implementation') != IMPLEMENTATION}
        if not points:
            continue
        language = cfg.benchmark.family in {'opt', 'llama'}
        job = {'run': str(path), 'points': points, 'native': language,
               'model': cfg.benchmark.get('model', cfg.benchmark.name), 'threads': cfg.runtime.threads,
               'forward_kwargs': {'use_cache': False} if language else {},
               'input_shape': result['curve'][-1]['inference']['workload']['input_shapes'][0],
               'profiling': OmegaConf.to_container(cfg.profiling, resolve=True), 'compaction': None}
        program = cfg.branch.options.program
        groups.setdefault((program, language), []).append((cfg, job))
    cache = OUTPUTS / 'cache/profiling'
    cache.mkdir(parents=True, exist_ok=True)
    for (program, language), entries in groups.items():
        if stop_file is not None and stop_file.exists():
            return
        cfg = entries[0][0]
        if language:
            inputs = Path(entries[0][1]['run']) / 'native/inference_inputs.pt'
            while True:
                gpu, free = _free_gpu()
                if gpu is not None and free >= 4096:
                    break
                if stop_file is not None and stop_file.exists():
                    return
                time.sleep(30)
            cfg.runtime.device = f'cuda:{gpu}'
            device = 'cuda:0'
        else:
            from pruning.models.mnist import _idx, test_splits
            from pruning.paths import BASELINE_CACHE
            images = _idx(BASELINE_CACHE / 'berman/mnist/t10k-images-idx3-ubyte.gz', True)
            indices = test_splits(cfg.benchmark, 10_000)['reporting'][:cfg.profiling.batch_size]
            inputs = cache / 'paper-mnist.pt'
            torch.save(images[indices], inputs)
            cfg.runtime.device = device = 'cpu'
        request = cache / f'paper-{program}.json'
        request.write_text(json.dumps({'jobs': [job for _, job in entries], 'inputs': str(inputs.resolve()), 'device': device}))
        _, python, env, _ = prepare_native(cfg, program)
        stamp(f'PROFILE {program}: {len(entries)} reused runs; no pruning')
        refreshed = subprocess.run([python, '-u', '-m', 'pruning.reprofile', '--measure', str(request)], env=env, cwd=ROOT)
        if refreshed.returncode:
            manifest.setdefault('profile_failures', []).append(program)
            stamp(f'PROFILE failed for {program}; saved per-point failures retained')


def paper_queue(mode, *, stop_file, verify=False, comparison=None):
    manifest = paper_inventory(comparison)
    path = OUTPUTS / 'plots/paper' / (f'{comparison}.queue.json' if comparison else 'queue.json')
    if mode == 'inventory':
        print(json.dumps(manifest, indent=2))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text()) if path.exists() else {}
    manifest['attempts'] = previous.get('attempts', [])
    if not verify and mode != 'inventory':
        failures = {j['name']: j for j in previous.get('jobs', []) if j['status'] in {'failed', 'incomplete'}}
        for job in manifest['jobs']:
            if job['status'] == 'pending' and job['name'] in failures:
                job.update({k: v for k, v in failures[job['name']].items()
                            if k in {'status', 'error', 'run_path', 'seconds'}})
    os.environ.update(MPLCONFIGDIR='/tmp/pruning-matplotlib', PYTHONUNBUFFERED='1')
    # Historical multi-step timings are initial estimates, not evidence for the current resolver.
    estimates = {('opt125m', 'weights-1'): 2223., ('opt125m', 'weights-8'): 12202.,
                 ('opt125m', 'both-1'): 6844., ('opt125m', 'both-8'): 17696.,
                 ('mnist', 'weights-1'): 8., ('mnist', 'weights-8'): 62.,
                 ('mnist', 'both-1'): 8., ('mnist', 'both-8'): 62.}
    for job in manifest['jobs']:
        if job.get('run_path') and job['status'] == 'reused' and job['target'] > 0:
            r = json.loads((Path(job['run_path']) / 'result.json').read_text())
            seconds = sum(step.get('total_seconds', 0.) for step in r.get('steps', []))
            if seconds:
                estimates[(job['setting'], job['curve'])] = seconds
    completed_names = {j['name'] for j in manifest['jobs'] if j['status'] == 'reused'}
    for job in previous.get('jobs', []):
        if job['name'] in completed_names and job['status'] == 'done' and job.get('seconds'):
            estimates[(job['setting'], job['curve'])] = job['seconds']
    def save():
        outstanding = [j for j in manifest['jobs'] if j['status'] in {'pending', 'running'}]
        unknown = sorted({j['curve'] for j in outstanding if (j['setting'], j['curve']) not in estimates})
        remaining = sum(estimates.get((j['setting'], j['curve']), 0.) for j in outstanding)
        manifest['eta'] = {'estimated_remaining_seconds': remaining, 'unmeasured_curves': unknown,
                           'basis': 'Native integration timings; historical internal multi-step timings; serial execution. GPU waits excluded.'}
        manifest['updated_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(path)

    save()
    if mode == 'inventory':
        print(json.dumps(manifest, indent=2))
        return
    if not verify and not stop_file.exists():
        paper_profiles(manifest, stop_file)
        database = ExperimentStore(OUTPUTS)
        for job in manifest['jobs']:
            if job['status'] != 'reused':
                continue
            root = Path(job['run_path'])
            run = database.load_run(root.parent.name, root.name)
            if not paper_complete(run, job):
                job.update(status='incomplete', error='Resource refresh failed; no pruning rerun.')
        save()
    pending = [j for j in manifest['jobs'] if j['status'] == 'pending' and
               (mode == 'all' or j['cpu'] == (mode == 'cpu'))]
    new_curves = {'SliceGPT', 'Wanda', 'OSSCAR', 'LLM Surgeon', 'Magnitude', 'CHITA', 'CHITA (first-order off)', 'CBS-S'}
    if comparison is not None:
        new_curves.update(j['curve'] for j in manifest['jobs'] if not j['curve'].startswith(('weights-', 'both-')))
    # A new integration's 10% point is its gate; no other target is admitted if that check fails.
    checked = {j['curve'] for j in manifest['jobs'] if j['status'] == 'reused' and j['target'] == .1}
    def priority(job):
        unverified = job['curve'] in new_curves and job['curve'] not in checked
        return unverified and job['target'] != .1, not (unverified and job['target'] == .1), not job['cpu']
    pending.sort(key=priority)
    if verify:
        pending = [j for j in pending if j['target'] == .1 and j['curve'] in new_curves]
    stamp(f"PAPER: {len(pending)} queued runs; {sum(j['status'] == 'reused' for j in manifest['jobs'])} reused")
    subprocess.run([os.sys.executable, '-m', 'pruning.plot_results', '--paper'], cwd=ROOT)
    while pending:
        if stop_file.exists():
            stamp(f'STOP: {stop_file} exists')
            break
        gpu, free = _free_gpu()
        job = next((j for j in pending if j['cpu'] or (gpu is not None and free >= j['minimum'] + 2048)), None)
        if job is None:
            time.sleep(30)
            continue
        pending.remove(job)
        if job['curve'] in new_curves and job['curve'] not in checked and job['target'] != .1:
            job.update(status='blocked', error='The 10% integration check failed; sweep not admitted.')
            save()
            continue
        if not job['cpu']:
            job['args'] = [a if not a.startswith('runtime.device=') else f'runtime.device=cuda:{gpu}' for a in job['args']]
        job['status'] = 'running'
        save()
        stamp('START ' + job['name'])
        started = time.monotonic()
        try:
            runs = grid(None, [], [job['args']], {}, config_dir=str(ROOT / 'conf'), subprocess=True)
            job['status'] = 'done' if runs and paper_complete(runs[-1], job) else 'incomplete'
            if job['status'] == 'incomplete':
                job['error'] = 'Missing requested targets, bare models or successful resource measurements.'
        except GridRunError as error:
            runs = error.runs
            job.update(status='failed', error=repr(error.failures))
        job['seconds'] = time.monotonic() - started
        if runs:
            job['run_path'] = str(runs[-1].path)
        manifest['attempts'].append({k: job[k] for k in ('name', 'curve', 'setting', 'target', 'status', 'seconds', 'run_path', 'error') if k in job})
        if job['status'] == 'done':
            key = (job['setting'], job['curve'])
            old = estimates.get(key)
            if job['target'] > 0:
                estimates[key] = job['seconds']
            if job['target'] > 0 and old and abs(job['seconds'] / old - 1) > .25:
                stamp(f"ETA revised for {job['curve']}: {job['seconds'] / 60:.1f} minutes/run (was {old / 60:.1f})")
            if job['target'] == .1:
                checked.add(job['curve'])
                pending.sort(key=priority)
        stamp(f"END {job['name']}: {job['status']}; seconds={job['seconds']:.1f}")
        save()
        stamp(f"ETA: {manifest['eta']['estimated_remaining_seconds'] / 3600:.1f} hours measured/estimated, plus unmeasured {manifest['eta']['unmeasured_curves']}")
        subprocess.run([os.sys.executable, '-m', 'pruning.plot_results', '--paper'], cwd=ROOT)
    save()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='1/8-substep comparison grids; fresh runs by default.')
    parser.add_argument('mode', nargs='?', default='inventory', choices=('inventory', 'all', 'cpu', 'gpu'))
    parser.add_argument('--paper', action='store_true', help='Controlled two-setting paper queue; always reuse complete matching data')
    parser.add_argument('--comparison', choices=[p.stem for p in (ROOT / 'conf/comparison').glob('*.yaml')],
                        help='Select a configured paper comparison; leave old comparison settings intact')
    parser.add_argument('--verify', action='store_true', help='Verify each new paper integration at 10% only')
    parser.add_argument('--reuse', action='store_true', help='Skip completed matching saved curves instead of rerunning')
    parser.add_argument('--benchmarks', nargs='+', choices=tuple(BENCHMARKS), default=['berman', 'opt'])
    parser.add_argument('--native-only', action='store_true', help='Run only the selected benchmarks\' native baselines')
    parser.add_argument('--chita-tuning', action='store_true', help='CHITA-only ridge/iteration sweep with separate validation metrics')
    parser.add_argument('--stop-file', type=Path, default=OUTPUTS / 'sweep.stop',
                        help='If present, stop after the current experiment without launching another')
    args = parser.parse_args()
    if args.comparison and not args.paper:
        parser.error('--comparison requires --paper')
    if args.paper:
        paper_queue(args.mode, stop_file=args.stop_file, verify=args.verify, comparison=args.comparison)
        raise SystemExit(0)
    run(args.mode, reuse=args.reuse, stop_file=args.stop_file,
        benchmarks=args.benchmarks, native_only=args.native_only, chita_tuning=args.chita_tuning)
