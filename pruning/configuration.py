"""Canonical settings for new runs and archived experiment configurations."""
from __future__ import annotations

from omegaconf import OmegaConf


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
