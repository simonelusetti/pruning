"""Legacy terminology, execution aliases and archived configuration comparisons."""
from __future__ import annotations

from omegaconf import OmegaConf
from forge import canonical_config as forge_config, forge_exclude


BRANCH_ALIASES = {"rounds": "substeps", "round_curvature": "substep_curvature",
                  "curvature_per_substep": "substep_curvature", "replay": "module_curvature",
                  "module_substeps": "module_curvature", "module_substep": "module_curvature",
                  "target": "damage_reference"}
SCHEDULE_ALIASES = {"target": "single_step", "progressive": "multi_step"}


def canonical_override(argument):
    key, separator, value = argument.partition("=")
    if key.startswith("branch."):
        field = key.removeprefix("branch.")
        key = "branch." + BRANCH_ALIASES.get(field, field)
    if key == "branch.options.pricing" and value == "additive":
        key, value = "branch.moduel_damage", "sum"
    if key == "branch.unit":
        key, value = "branch.candidates", {"weight": "weights", "neuron": "structure"}.get(value, value)
    if key in MANDATORY:
        if value != MANDATORY[key]:
            raise ValueError(f"Retired setting {key}={value}; current pruning requires {MANDATORY[key]}")
        return ""
    return key + separator + value


def canonical_branch(branch):
    values = OmegaConf.to_container(branch, resolve=True) if OmegaConf.is_config(branch) else dict(branch)
    for old, new in BRANCH_ALIASES.items():
        if old in values:
            value = values.pop(old)
            if new in values and values[new] != value:
                raise ValueError(f"Conflicting branch settings: {old} and {new}")
            values[new] = value
    if "execution" in values:
        values["execution"] = SCHEDULE_ALIASES.get(values["execution"], values["execution"])
    if values.get("name") == "joint_submodular" and values.get("options", {}).get("pricing") == "additive":
        if values.get("moduel_damage", "sum") != "sum":
            raise ValueError("Conflicting branch settings: options.pricing=additive and moduel_damage")
        values["options"] = {key: value for key, value in values["options"].items() if key != "pricing"}
        values["moduel_damage"] = "sum"
    return values


def canonical_config(config):
    values = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else dict(config)
    values["branch"] = canonical_branch(values["branch"])
    if "schedule" in values:
        schedule = dict(values["schedule"])
        schedule["mode"] = SCHEDULE_ALIASES.get(schedule["mode"], schedule["mode"])
        values["schedule"] = schedule
    return OmegaConf.create(values)


MANDATORY = {"branch.objective": "kl", "branch.damage_reference": "model",
             "branch.compensation": "full", "branch.curvature": "kfac"}


def current_branch(branch, *, strict=False):
    branch = canonical_branch(branch)
    name = branch["name"]
    unit = branch.get("unit", "weight" if name == "singular" else "both")
    if name in {"singular", "joint_submodular"}:
        if name == "singular" and unit != "weight" or name == "joint_submodular" and unit == "weight":
            if strict:
                raise ValueError("This retired candidate variant has no identical current execution; use candidates explicitly")
            return branch
        branch["name"] = "pruning"
        branch["candidates"] = {"weight": "weights", "neuron": "structure", "both": "both"}[unit]
        if name == "singular":
            branch.setdefault("moduel_damage", "sum")
            branch.setdefault("constraint_patterns", "attention")
    if branch["name"] == "pruning":
        branch.pop("unit", None)
        for key, expected in MANDATORY.items():
            field = key.removeprefix("branch.")
            value = branch.get(field, expected)
            if value != expected:
                if strict:
                    raise ValueError(f"Retired setting {key}={value}; required value is {expected}")
            else:
                branch.pop(field, None)
        if strict and not branch.get("affine", True):
            raise ValueError("Frozen-bias experiments are read-only; current pruning scores biases")
        if branch.get("affine", True):
            branch.pop("affine", None)
        if "damage_reference" not in branch:
            branch.pop("trust", None)
        if "objective" not in branch:
            branch.get("estimation", {}).pop("confidence", None)
    return branch


def execution_config(config):
    values = OmegaConf.to_container(canonical_config(config), resolve=True)
    values["branch"] = current_branch(values["branch"], strict=True)
    retired = {'branch': ('factor_backend',), 'sampling': ('b_checkpoint',),
               'runtime': ('state_device', 'snapshot_device', 'scratch'),
               'protocol': ('reporting_every',)}
    for group, fields in retired.items():
        for field in fields:
            if field in values.get(group, {}):
                raise ValueError(f'Retired execution setting {group}.{field}')
    for field in ('cg_stop', 'accounting_modules'):
        if field in values['branch'].get('options', {}):
            raise ValueError(f'Retired execution setting branch.options.{field}')
    values.setdefault('sharing', {})
    return OmegaConf.create(values)


def plot_config(config):
    """Historical view used only by the reader, including explicit values of retired settings."""
    values = OmegaConf.to_container(canonical_config(config), resolve=True)
    branch = values["branch"]
    if branch["name"] == "pruning":
        branch.setdefault('factor_backend', 'memory')
        candidate = branch.pop("candidates")
        branch["name"] = "singular" if candidate == "weights" else "joint_submodular"
        branch["unit"] = {"weights": "weight", "both": "both", "structure": "neuron"}[candidate]
        branch.update(curvature="kfac", objective="kl", damage_reference="model", compensation="full")
    return OmegaConf.create(values)


def compatible(first, second):
    """Compare shared fields while accepting settings absent from older saved configurations."""
    if isinstance(first, dict) and isinstance(second, dict):
        return all(compatible(first[key], second[key]) for key in first.keys() & second.keys())
    return first == second


def comparable(config, *, resources=False, ignore=()):
    values = OmegaConf.to_container(canonical_config(config), resolve=True)
    values.setdefault('protocol', {}).setdefault('tuning', False)
    if values['branch']['name'] == 'pruning':
        values['branch'].setdefault('factor_backend', 'memory')
    values["branch"] = current_branch(values["branch"])
    branch = values["branch"]
    if branch['name'] == 'pruning' and branch['candidates'] != 'weights':
        values['sharing_policy'] = repr(sorted(values['sharing'].items())) if 'sharing' in values else 'legacy_fixed_heads'
    branch.setdefault("affine", True)
    branch.setdefault("embedding_head", False)
    if branch['name'] == 'pruning':
        options = branch.setdefault('options', {})
        options.setdefault('cg_stop', 'residual')
        options.setdefault('accounting_modules', options.get('modules', 'all'))
    if branch["name"] == "pruning" and branch["candidates"] != "weights":
        branch.setdefault("constraint_patterns", "basic")
    exclude = ["forge.*", "protocol.save_model", "protocol.candidate_selection",
               "sampling.candidate_sequences", "sampling.candidate_seed", *ignore]
    if not resources:
        exclude += ["compaction.*", "profiling.*"]
    if branch["name"] == "native":
        exclude += ["sampling.*"]
    settings = values.setdefault("forge", {})
    settings["exclude"] = [*settings.get("exclude", []), *exclude]
    cfg = OmegaConf.create(values)
    return dict(forge_config(cfg, forge_exclude(cfg)))
