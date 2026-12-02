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
    if c['branch']['name'] == 'native':
        c.pop('sampling', None)
    return c


def saved_curve(path, result, config):
    config = canonical_config(config)
    if result.get("status") != "complete":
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


def completed():
    records = []
    for p in (ROOT / 'outputs/xps').glob('*/*/meta.json'):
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


def jobs():
    previous = completed()
    pending, skipped = [], []
    common = ['protocol.save_model=true', 'profiling.enabled=true', 'sampling.refresh=fixed', 'validation=false']
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base=None):
        for benchmark in ['berman', 'opt', 'opt_slicegpt', 'llama_wanda', 'llama_flap', 'llama_llm_pruner']:
            for method in ['singular', 'joint_submodular']:
                args = [f'benchmark={benchmark}', f'branch={method}', *common,
                        f'branch.estimation.dtype={"float64" if benchmark == "berman" else "float32"}']
                if benchmark.startswith('llama'):
                    args += ['runtime=llama', 'sampling.b_checkpoint=true']
                    if benchmark == 'llama_flap':
                        args += ['sampling.b_batch_size=16', 'sampling.activation_batch_size=16']
                    elif benchmark == 'llama_llm_pruner':
                        args += ['sampling.b_batch_size=10', 'sampling.activation_batch_size=10']
                    minimum = 24576
                    priority = 4
                else:
                    args += [f'runtime.device={"cpu" if benchmark == "berman" else "cuda:0"}']
                    minimum = 0 if benchmark == 'berman' else 12288
                    priority = 4
                for substeps in [1, 16]:
                    for mode in ['single_step', 'multi_step']:
                        curve_args = [*args, f'branch.substeps={substeps}',
                                      f'branch.substep_curvature={str(substeps > 1).lower()}', f'schedule={mode}']
                        if mode == 'multi_step':
                            curve_args += ['schedule.step_size=0.1']
                        for target in (range(1, 10) if mode == 'single_step' else [9]):
                            overrides = [*curve_args, f'schedule.target={target / 10:g}']
                            cfg = comparable(compose(config_name='config', overrides=overrides))
                            match = next((path for c, r, path in previous if compatible(c, cfg)), None)
                            name = f'{benchmark}/{method}/{mode}/{substeps}-substeps/{target * 10}%'
                            if match:
                                skipped.append((name, match))
                            else:
                                pending.append(dict(name=name, args=overrides, minimum=minimum,
                                                    priority=(1 if mode == 'multi_step' else 2) if benchmark == 'opt' else priority,
                                                    target=target, substeps=substeps, native=False, cpu=benchmark == 'berman'))
        for program, benchmark in [('sparsegpt', 'opt'), ('slicegpt', 'opt_slicegpt'),
                                   ('wanda', 'llama_wanda'), ('flap', 'llama_flap'),
                                   ('llm_pruner', 'llama_llm_pruner'), ('berman', 'berman')]:
            for mode in (['single_step', 'multi_step'] if program == 'berman' else ['single_step']):
                for target in (range(10) if mode == 'single_step' else [9]):
                    args = [f'benchmark={benchmark}', f'branch=native_{program}', 'protocol=paper', 'protocol.save_model=true', 'profiling.enabled=true',
                            f'schedule={mode}', f'schedule.target={target / 10:g}',
                            'validation=false', f'runtime.device={"cpu" if program == "berman" else "cuda:0"}']
                    if mode == 'multi_step':
                        args += ['schedule.step_size=0.1']
                    cfg = comparable(compose(config_name='config', overrides=args))
                    match = next((path for c, r, path in previous if compatible(c, cfg)), None)
                    name = f'{benchmark}/native_{program}/{mode}/{target * 10}%'
                    if match:
                        skipped.append((name, match))
                    else:
                        pending.append(dict(name=name, args=args,
                                            minimum=20480 if benchmark.startswith('llama') else 0 if program == 'berman' else 6144,
                                            priority=0 if program in {'sparsegpt', 'slicegpt'} else 3 if benchmark.startswith('llama') else 4, target=target, native=True, cpu=program == 'berman'))
    return sorted(pending, key=lambda j: (j['priority'], j['target'], j.get('substeps', 0), j['name'])), skipped


def stamp(message):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), message, flush=True)


def run(mode):
    pending, skipped = jobs()
    if mode == 'inventory':
        print(json.dumps({'missing': dict(Counter('/'.join(j['name'].split('/')[:2]) for j in pending)),
                          'total': len(pending), 'reused': len(skipped), 'reused_ours': [j for j in skipped if '/native_' not in j[0]]}, indent=2))
        return
    if mode != 'all':
        pending = [j for j in pending if j['cpu'] == (mode == 'cpu')]
    stamp(f'{mode} queue: {len(pending)} missing points; completed configurations skipped')
    failures = []
    last_wait = 0
    while pending:
        if mode in {'gpu', 'all'}:
            result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                    text=True, capture_output=True)
            free = int(result.stdout.strip()) if result.returncode == 0 else -1
            index = next((i for i, j in enumerate(pending) if free >= j['minimum']), None)
            if index is None:
                if time.monotonic() - last_wait >= 300:
                    stamp(f'WAIT: {free} MiB free; need {min(j["minimum"] for j in pending)} MiB; {len(pending)} points pending')
                    last_wait = time.monotonic()
                time.sleep(30)
                continue
        else:
            index = 0
        job = pending.pop(index)
        with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base=None):
            wanted = comparable(compose(config_name='config', overrides=job['args']))
        if any(compatible(config, wanted) for config, _, _ in completed()):
            stamp(f'SKIP {job["name"]}: complete saved curve now exists')
            continue
        command = [str(ROOT / '.venv/bin/forge'), 'run', *job['args']]
        stamp(f'START {job["name"]}; {len(pending)} points remain after this one')
        stamp('COMMAND ' + ' '.join(command))
        start = time.monotonic()
        status = subprocess.run(command, cwd=ROOT).returncode
        stamp(f'END {job["name"]}: exit={status}, seconds={time.monotonic() - start:.1f}')
        if not status and not any(compatible(config, wanted) for config, _, _ in completed()):
            stamp(f'INCOMPLETE {job["name"]}: missing required model artifacts or curve targets')
            status = 1
        if status:
            failures.append(job['name'])
        elif job['native']:
            status = subprocess.run([str(ROOT / '.venv/bin/python'), '-m', 'pruning.plot_results'], cwd=ROOT).returncode
            if status:
                stamp(f'Plot refresh failed with exit={status}; experiment result is retained')
    stamp(f'FINISHED {mode}: failed points={failures}')
    raise SystemExit(bool(failures))



if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else 'inventory')
