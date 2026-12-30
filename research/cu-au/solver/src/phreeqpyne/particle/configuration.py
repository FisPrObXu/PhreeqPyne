"""Preflight of a single uniform-temperature, closed A/B vessel configuration."""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

from .runtime import RESOURCES, loading_config


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate parameter: {key}")
        result[key] = value
    return result


def _invalid(text):
    raise ValueError(f"nonfinite JSON value: {text}")


def read_config(path: Path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique, parse_constant=_invalid)


def number(value, name, *, minimum=0, maximum=None):
    if (type(value) not in (int, float) or not isfinite(value) or value <= minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(f"invalid {name}: {value!r}")
    return float(value)


def validate(template, args, runner):
    """Reject unimplemented changes before opening an engine or starting a trajectory."""
    if template["schema_version"] not in {"stage10_moving_boundary_v1", "stage10_p4_taa_release_v2"}:
        raise ValueError("unrecognized particle configuration schema")
    if args.series not in template["series"] or args.audit not in ("legacy", "shadow", "gross"):
        raise ValueError("series or transport audit not supported")
    execution = template.get("execution", {})
    if (not isinstance(execution, dict) or set(execution) - {"rollback", "nonlinear", "history_storage"}
            or execution.get("history_storage", "memory") not in ("memory", "spill_v1")
            or execution.get("rollback", "legacy") not in ("legacy", "rm_cells_v1")):
        raise ValueError("invalid execution or rollback mode")
    mode = execution.get("nonlinear", "legacy")
    if mode not in ("legacy", "monitor_v1", "guard_v1", "monitor_repeat_v2", "repeat_v2", "repeat_prefix48_v1"):
        raise ValueError("invalid nonlinear mode")
    if mode in ("guard_v1", "repeat_v2", "repeat_prefix48_v1") and execution.get("rollback") != "rm_cells_v1":
        raise ValueError(f"{mode} needs rm_cells_v1 rollback")
    if type(args.hours) is not int or type(args.interval_s) is not int:
        raise ValueError("duration and checkpoint interval must be integers")
    cfg = loading_config()
    p, chem = template["particle"], template["chemistry"]
    if type(p["n_shells"]) is not int or p["n_shells"] < 1:
        raise ValueError("n_shells must be a positive integer")
    explicit = "single_grain" in template
    if "inventory_ledger" in template and template["inventory_ledger"] != "remaining_taa_v1":
        raise ValueError("unknown inventory ledger")
    if not explicit and p["sieve"] not in cfg["sieve_scenarios"]:
        raise ValueError("unknown sieve")
    number(p["density_kg_L"], "density_kg_L")
    number(p["mesh_power"], "mesh_power")
    if number(p["porosity"], "porosity") >= 1:
        raise ValueError("porosity must be below 1")
    if chem["taa_scenario"] not in cfg["taa_release"]["scenarios"]:
        raise ValueError("unknown TAA scenario")
    number(chem["diffusivity_factor"], "diffusivity_factor")
    if "interfacial_transfer_m_per_s" in chem:
        number(chem["interfacial_transfer_m_per_s"], "interfacial_transfer_m_per_s")
    physical = read_config(RESOURCES / cfg["manuscript_config"])["conditions"]
    if explicit:
        from .single_grain import prepare
        prepare(cfg, args.series, template)
    elif (chem["temperature_C"], chem["pressure_bar"]) != (
            physical["T_C"], physical["P_autogenous_approx_bar"]):
        raise ValueError("A/B recipe temperature_C and pressure_bar differ from the actual vessel conditions")
    if chem["bulk_phases"] is not False or chem.get("pH_charge_mode") is not True:
        raise ValueError("A/B profile requires bulk_phases=false and initial pH_charge_mode=true")
    mb = template["moving_boundary"]
    if (mb["enabled"] is not True or
            number(mb["porosity_min"], "porosity_min") > p["porosity"]):
        raise ValueError("moving boundary or minimum porosity")
    for key in ("initial_equilibrium",):
        if key in template and type(template[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    sched = template["schedule"]
    if type(sched["end_day"]) is not int or not 0 < sched["end_day"] <= 20:
        raise ValueError("end_day must be within the verified 20-day window")
    for key in ("checkpoint_days", "landmark_days"):
        days = sched[key]
        if days != sorted(set(days)) or any(type(d) is not int or not 0 <= d <= sched["end_day"]
                                             for d in days):
            raise ValueError(f"invalid milestone list {key}")
    for key in ("warmup_first_s", "warmup_second_s", "daily_step_s"):
        number(sched[key], key)
    runner.build_times(sched)
    num = runner.s10n.effective_numerics(template)
    if not isinstance(template["numerics"].get("overrides", {}), dict):
        raise ValueError("numerics.overrides must be a mapping")
    for section, keys in ((mb, ("closure_tol_per_particle", "cap_noise_rtol")),
                          (sched, ("max_substep_depth",)),
                          (template.get("release", {}), ("release_residual_tol_mol_batch",))):
        for key in keys:
            if key in section and section[key] != num[key]:
                raise ValueError(f"conflicting control {key}")
    for key, expected in runner.s10n.solver_block(num).items():
        if template["solver"].get(key) != expected:
            raise ValueError(f"conflicting solver control {key}")
    for key, parse in (("rate_control", runner.s10rc3.parse_rate_control),
                       ("phase_selection", runner.s10ps2.parse_phase_selection)):
        section = template.get(key, {})
        if not isinstance(section, dict):
            raise ValueError(f"invalid {key} block")
        if type(section.get("enabled", False)) is not bool:
            raise ValueError(f"invalid {key}.enabled")
        if section.get("enabled"):
            parse(section)
    bg_section = template.get("bath_gold")
    if bg_section is not None:
        if not isinstance(bg_section, dict):
            raise ValueError("invalid bath_gold block")
        if type(bg_section.get("enabled", False)) is not bool:
            raise ValueError("invalid bath_gold.enabled")
        if bg_section.get("enabled") is True:
            runner.s10bgr.parse_bath_gold_any(bg_section)
            if chem.get("bulk_phases") is not False:
                raise ValueError("bath_gold requires bulk_phases=false")
        elif set(bg_section) != {"enabled"}:
            raise ValueError("disabled bath_gold block accepts only enabled=false")
    pk_section = template.get("phase_kinetics", {})
    if not isinstance(pk_section, dict):
        raise ValueError("invalid phase_kinetics block")
    if type(pk_section.get("enabled", False)) is not bool:
        raise ValueError("invalid phase_kinetics.enabled")
    if pk_section.get("enabled"):
        parsed_pk = runner.s10pk.parse_phase_kinetics(pk_section)
        if template.get("phase_selection", {}).get("enabled"):
            raise ValueError(
                "phase_kinetics and phase_selection cannot both be enabled")
        if p["n_shells"] < 2 and any(
                rule["shell_scope"] != "all" for rule in parsed_pk["rules"]):
            raise ValueError(
                "phase_kinetics shell_scope != 'all' requires n_shells >= 2")
    release = template.get("release", {})
    if type(release.get("enabled", False)) is not bool:
        raise ValueError("invalid release.enabled")
    if release.get("enabled"):
        if chem["taa_scenario"] != "none":
            raise ValueError("time-dependent release requires zero initial TAA hydrolysis")
        runner.s10rel.build_release_law(
            release, taa_scenario=chem["taa_scenario"],
            release_resid_tol=num["release_residual_tol_mol_batch"],
            max_release_fraction_increment=release.get("max_release_fraction_increment"))
    return num
