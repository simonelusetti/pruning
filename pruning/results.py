from __future__ import annotations

import json
import math
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

from forge import ExperimentStore, Selection, artifacts, canonical_config as forge_config, forge_exclude
from omegaconf import OmegaConf

from pruning.checkpoints import save_model


def scalar_metrics(row):
    return {key: float(value) for key, value in row.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}


def current_generation(config):
    branch = config.branch
    weighted = (config.benchmark.family in {'opt', 'llama'} and branch.candidates != 'weights' and
                branch.moduel_damage == 'constraint' and branch.get('constraint_patterns', 'basic') == 'attention')
    return 'fisher-targets-v1' if weighted else 'constraint-resolution-v1'


class Recorder:
    def __init__(self, run, metadata):
        self.run = run
        self.result = {"result_schema": 9, **metadata,
                       "curve": [], "steps": []}
        self.active = None

    def write(self):
        path = self.run.path / "result.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.result, indent=2) + "\n")
        temporary.replace(path)

    @contextmanager
    def step(self, index, target):
        self.active = {"step": index + 1, "target_sparsity": target, "status": "running"}
        self.result["steps"].append(self.active)
        self.write()
        started = time.perf_counter()
        try:
            yield self.active
        except Exception as error:
            self.active.update(status="failed", error=str(error))
            raise
        finally:
            self.active["total_seconds"] = time.perf_counter() - started
            self.write()

    def record(self, row):
        if "model_artifact" in row and not (self.run.path / row["model_artifact"]).is_file():
            raise FileNotFoundError(self.run.path / row["model_artifact"])
        self.result["curve"].append(row)
        self.run.push_log(scalar_metrics(row), step=len(self.result["curve"]) - 1)
        self.write()

    def progress(self, completed, history, seconds):
        if self.active is not None:
            self.active.update(completed_module_updates=completed, module_updates=history, seconds=seconds)
            self.write()

    def finish(self, reason, accepted=None):
        if accepted is not None:
            self.result["stop_index"] = self.result["curve"].index(accepted)
        self.result["termination_reason"] = reason
        self.write()
        return scalar_metrics(accepted or {})

    def checkpoint(self, problem, row):
        path = save_model(problem.model, self.run.path / "checkpoints", row["step"],
                          structure=problem.extra, metadata={"point": dict(row),
                          **{key: self.result[key] for key in ("benchmark", "method")}})
        row["model_artifact"] = str(path.relative_to(self.run.path))


def comparable(config, *, resources=False, ignore=()):
    """Saved scientific settings, excluding execution bookkeeping and requested fields."""
    values = OmegaConf.to_container(config, resolve=True)
    values['protocol'].setdefault('tuning', False)
    exclude = ['forge.*', 'protocol.save_model', *ignore]
    if not resources:
        exclude += ['compaction.*', 'profiling.*']
    if values['branch']['name'] == 'native':
        if values['protocol'].get('mode') != 'shared':
            exclude += ['sampling.*']
        if values['branch']['options']['program'] != 'berman':
            exclude += ['schedule.mode', 'schedule.step_size', 'schedule.max_steps']
    settings = values.setdefault('forge', {})
    settings['exclude'] = [*settings.get('exclude', []), *exclude]
    cfg = OmegaConf.create(values)
    return dict(forge_config(cfg, forge_exclude(cfg)))


def load_result(run):
    result = json.loads((run.path / 'result.json').read_text())
    profiles = artifacts([Selection(run.experiment, [run])], 'profiles/*.json')
    if profiles:
        profile = json.loads(max(profiles[0][1], key=lambda path: path.stat().st_mtime_ns).read_text())
        for row in result['curve']:
            if row.get('model_artifact') in profile['points']:
                row['inference'] = profile['points'][row['model_artifact']]
        if 'bare_inference' in profile:
            result['bare_inference'] = profile['bare_inference']
    return result


def setting_of(config):
    """Directory name and title for the model and reporting workload."""
    benchmark = config.benchmark
    if benchmark.family not in {'opt', 'llama'}:
        return benchmark.name, benchmark.get('setting', benchmark.name)
    native = config.branch.name == 'native'
    dataset = benchmark.get('reporting_dataset', 'wikitext2_test' if native else config.sampling.dataset).removesuffix('_test')
    model, context = benchmark.model.split('/')[-1], config.sampling.heldout_context
    return f'{model}_{dataset}_{context}', f'{model} · {dataset}, context {context}'


def settings(store: Path):
    found = {}
    for run in ExperimentStore(store).list_runs():
        if run.status == 'done' and run.experiment.config.branch.name in {'pruning', 'native'}:
            found.setdefault(*setting_of(run.experiment.config))
    return found


def comparison_run(config, result):
    """Keep the maintained global 1/8-substep grid separate from archived experiments."""
    branch, schedule = config.branch, config.schedule
    if (branch.name != 'pruning' or branch.candidates not in {'weights', 'both'} or
            branch.substeps not in {1, 8} or config.validation or branch.scope != 'global' or
            branch.module_curvature or not branch.embedding_head or
            branch.substep_curvature != (branch.substeps > 1) or
            result.get('experiment_generation') not in {'attention-constraints-v1', 'constraint-resolution-v1', 'fisher-targets-v1'}):
        return False
    if branch.candidates == 'both' and result.get('bias_bookkeeping') != 'folded-v1':
        return False
    if schedule.mode == 'single_step':
        return any(math.isclose(schedule.target, target / 10) for target in range(1, 10))
    return (schedule.mode == 'multi_step' and math.isclose(schedule.target, .9) and
            math.isclose(schedule.step_size, .1))


def load_runs(store: Path, setting: str, *, include_running=False):
    """Latest compatible curves; CHITA tuning selects minimum validation loss per target."""
    multi_step_runs, single_step_runs = {}, {}
    for run, _ in artifacts(ExperimentStore(store).all_selections(), 'result.json'):
        cfg = run.experiment.config
        if (cfg.branch.name not in {'pruning', 'native'} or 'schedule' not in cfg or
                cfg.branch.name == 'pruning' and 'candidates' not in cfg.branch or
                cfg.branch.name == 'native' and cfg.protocol.get('mode') not in {'paper', 'shared'} or
                setting_of(cfg)[0] != setting or
                run.status not in ({'done', 'running'} if include_running else {'done'})):
            continue
        try:
            branch, schedule = cfg.branch, cfg.schedule
            result = load_result(run)
            if branch.name == 'pruning' and not comparison_run(cfg, result):
                continue
            tuning = cfg.protocol.get('tuning', False)
            if tuning and (run.status != 'done' or not saved_curve(run.path, result, cfg)):
                continue
            if not result.get('curve'):
                continue
            if branch.name == 'native':
                program = branch.options.program
                if program == 'chita' and not branch.options.first_order_term:
                    program = 'chita_no_first_order'
                name = f"native_{program} · {'validation-selected' if tuning else 'paper'}"
            else:
                from pruning.runner import label
                name = label(branch, language=cfg.benchmark.family in {'opt', 'llama'})
                if 'sharing' in cfg:
                    name += ' · sharing ' + (', '.join(f'{key} {value}' for key, value in cfg.sharing.items()) or 'off')
                name += ' · ' + result['experiment_generation']
                if result.get('resolution_implementation'):
                    name += ' · ' + result['resolution_implementation']
            # Native programs other than Berman always prune independently from dense.
            single = branch.name == 'native' and branch.options.program != 'berman' or schedule.mode == 'single_step'
            name += (' · single-step' if single else
                     f' · multi-step {100 * schedule.step_size:g}% to {100 * schedule.target:g}%')
            if single:
                ignore = ('branch.options.l2', 'branch.options.num_iterations') if tuning else ()
                config = comparable(cfg, resources=True, ignore=('schedule.target', *ignore))
                native_language = branch.name == 'native' and cfg.benchmark.family in {'opt', 'llama'}
                dense = result.get('bare_inference') if native_language else next(
                    (row['inference'] for row in result['curve'] if row['target_sparsity'] == 0
                     and row.get('inference', {}).get('status') == 'ok'), None)
                if dense is not None and dense.get('status') != 'ok':
                    dense = None
                for row in result['curve']:
                    row = {**row, '_run_path': str(run.path)}
                    if tuning:
                        row['_native_options'] = dict(branch.options)
                    if native_language:
                        row['_native_language'] = True
                    if dense is not None:
                        row['_dense_inference'] = dense
                    single_step_runs.setdefault(name, []).append((run.launched_on, config, run, result, row))
            elif name not in multi_step_runs or run.launched_on > multi_step_runs[name][0].launched_on:
                multi_step_runs[name] = run, result
        except (OSError, ValueError, KeyError) as error:
            warnings.warn(f'Skipping unreadable result for {run.signature}: {error}')
    runs = dict(multi_step_runs)
    for name, entries in single_step_runs.items():
        newest = max(entries, key=lambda entry: entry[0])
        points = {}
        for launched, config, run, result, row in sorted(entries, key=lambda entry: entry[0]):
            if config != newest[1]:
                continue
            target = row['target_sparsity']
            previous = points.get(target)
            # Reporting loss never participates in hyperparameter selection.
            if (not run.experiment.config.protocol.get('tuning', False) or previous is None or
                    row['validation_loss'] < previous['validation_loss']):
                points[target] = row
        runs[name] = newest[2], {**newest[3], 'curve': [points[target] for target in sorted(points)]}
    for _, result in runs.values():
        reference = next((row['heldout_loss'] for row in result['curve']
                          if row['target_sparsity'] == 0 and 'heldout_loss' in row), None)
        if reference is not None:
            for row in result['curve']:
                if 'heldout_loss' in row and 'heldout_damage_percent' not in row:
                    row['heldout_damage_percent'] = 100 * (row['heldout_loss'] / reference - 1)
    return dict(sorted(runs.items()))


def legend_settings(names, runs):
    """Only settings that vary among this method's curves in the current figure."""
    configurations = {}
    for name in names:
        run, result = runs[name]
        cfg = run.experiment.config
        branch, schedule = cfg.branch, cfg.schedule
        ours = branch.name == 'pruning'
        options = branch.options
        fields = {
            'scope': branch.get('scope'),
            'embedding_head': ('embedding/head on' if branch.embedding_head else 'embedding/head off')
                              if ours and cfg.benchmark.family in {'opt', 'llama'} else None,
            'module_curvature': f'module curvature {branch.module_curvature}' if ours else None,
            'moduel_damage': f'{branch.moduel_damage} damage' if ours and branch.candidates != 'weights' else None,
            'constraint_patterns': f'{branch.constraint_patterns} constraints' if ours and branch.candidates != 'weights' else None,
            'sharing': 'sharing ' + (', '.join(f'{k} {v}' for k, v in cfg.sharing.items()) or 'off')
                       if ours and 'sharing' in cfg else None,
            'substeps': f'{branch.substeps} substep' + ('s' if branch.substeps != 1 else '') if ours else None,
            'substep_curvature': f'substep curvature {branch.substep_curvature}' if ours else None,
            'precision': branch.estimation.dtype if ours else None,
            'schedule': 'single-step' if not ours and options.program != 'berman' else schedule.mode.replace('_', '-'),
            'step_size': f'step size {100 * schedule.step_size:g}%' if schedule.mode == 'multi_step' else None,
            'target': f'target {100 * schedule.target:g}%' if schedule.mode == 'multi_step' else None,
            'validation': f'validation {cfg.validation}',
            'implementation': ' · '.join(result[key] for key in ('experiment_generation', 'resolution_implementation')
                                          if result.get(key)) if ours else None,
        }
        if ours and cfg.benchmark.family in {'opt', 'llama'}:
            sample = cfg.sampling
            fields.update(calibration_dataset=f'{sample.dataset} calibration',
                          calibration_sequences=f'{sample.calibration_sequences} calibration sequences',
                          calibration_context=f'{sample.context} calibration context')
        if not ours:
            fields.update({f'native_{key}': f"{key.replace('_', ' ')}={value}" for key, value in options.items()
                           if key not in {'program', 'allow_version_mismatch'}})
            if cfg.protocol.get('tuning', False):
                for key in ('l2', 'num_iterations'):
                    values = {row['_native_options'][key] for row in result['curve'] if row['target_sparsity'] > 0}
                    value = next(iter(values)) if len(values) == 1 else 'per target'
                    fields[f'native_{key}'] = f"{key.replace('_', ' ')}={value}"
            if options.program == 'chita':
                fields['selection'] = 'validation-selected' if cfg.protocol.get('tuning', False) else 'untuned'
        configurations[name] = fields
    keys = dict.fromkeys(key for fields in configurations.values() for key in fields)
    varying = {key for key in keys if len({fields.get(key) for fields in configurations.values()
                                          if fields.get(key) is not None}) > 1}
    return {name: ' · '.join(str(value) for key, value in fields.items() if key in varying and value is not None)
            for name, fields in configurations.items()}


def saved_curve(path, result, config):
    if (config.branch.name not in {'pruning', 'native'} or 'schedule' not in config or
            config.branch.name == 'pruning' and 'candidates' not in config.branch or
            not result.get('termination_reason')):
        return False
    if config.branch.name == 'pruning' and config.branch.candidates != 'weights':
        if result.get('bias_bookkeeping') != 'folded-v1':
            return False
        if (config.branch.constraint_patterns == 'attention' and config.branch.moduel_damage == 'constraint' and
                result.get('constraint_implementation') not in {'fixed-realizations-v1', 'composed-realizations-v1', 'fisher-projected-realizations-v1'}):
            return False
    curve = [row for row in result.get('curve', []) if 'heldout_loss' in row]
    if not curve or config.protocol.get('tuning', False) and any('validation_loss' not in row for row in curve):
        return False
    for row in curve:
        artifact = row.get('model_artifact')
        if not artifact or not (path / artifact).is_file() or (path / artifact).stat().st_size == 0:
            return False
    from pruning.runner import targets
    expected = {round(value, 10) for value in targets(config.schedule)}
    if config.branch.name != 'native' or config.branch.options.program == 'berman':
        expected.add(0.)
    return expected <= {round(row['target_sparsity'], 10) for row in curve}


def paper_runs(store, setting, manifest_path=None):
    """Curated queue sources, including explicit placeholders for curves still pending."""
    from types import SimpleNamespace
    from forge import compose_cfg
    from pruning.paths import ROOT
    manifest=json.loads((manifest_path or store/'plots/paper/queue.json').read_text())
    database=ExperimentStore(store)
    curves={}
    for job in manifest['jobs']:
        if job['setting']!=setting:continue
        cfg=compose_cfg(None,job['args'],config_dir=str(ROOT/'conf'))
        if cfg.branch.name=='pruning':
            name=f'{cfg.branch.candidates} · {cfg.branch.substeps} substeps'
        else:
            program='magnitude' if job['curve']=='Magnitude' else cfg.branch.options.program
            if program=='chita' and not cfg.branch.options.first_order_term:
                program='chita_no_first_order'
            name=f'native_{program}'
        if name not in curves:
            curves[name]=[SimpleNamespace(experiment=SimpleNamespace(config=cfg)),{'curve':[],'paper_status':[],'paper_expected_targets':[],'paper_label':job['curve']}]
        curves[name][1]['paper_status'].append((job['target'],job['status']))
        curves[name][1]['paper_expected_targets']=sorted(set(curves[name][1]['paper_expected_targets'])|set(job['targets']))
        if not job.get('run_path'):continue
        path=Path(job['run_path'])
        if not (path/'result.json').is_file():continue
        run=database.load_run(path.parent.name,path.name)
        result=load_result(run)
        curves[name][0]=run
        curves[name][1].update({k:v for k,v in result.items() if k!='curve'})
        for row in result.get('curve',[]):
            if row['target_sparsity'] not in {0.,*job['targets']}:continue
            point={**row,'_run_path':str(path)}
            if cfg.branch.name=='native' and cfg.benchmark.family in {'opt','llama'}:
                point['_native_language']=True
                if result.get('bare_inference',{}).get('status')=='ok':point['_dense_inference']=result['bare_inference']
            previous={p['target_sparsity']:p for p in curves[name][1]['curve']}
            previous[point['target_sparsity']]=point
            curves[name][1]['curve']=[previous[t] for t in sorted(previous)]
    for run,result in curves.values():
        reference=next((p['heldout_loss'] for p in result['curve'] if p['target_sparsity']==0),None)
        if reference is not None:
            for point in result['curve']:
                point.setdefault('heldout_damage_percent',100*(point['heldout_loss']/reference-1))
    return dict(sorted(curves.items()))
