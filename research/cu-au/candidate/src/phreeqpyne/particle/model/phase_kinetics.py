"""Versioned phase precipitation-constraint layer (synthetic, uncalibrated).

Default-off: an explicit ``phase_kinetics`` block is required before any phase
is constrained.  Two independent upper-bound rules on net phase precipitation
are supported at the per-shell mol-per-kg-water level:

  * ``nucleation_delay``: for steps whose end time is at or before ``delay_s``,
    the permitted phase amount is frozen at its stored value (precipitation is
    blocked; dissolution predicted by the unconstrained map is not intercepted).
  * ``max_precipitation_rate``: permitted amount = stored + rate * dt, with
    ``rate_mol_per_kgw_s`` in mol kg_water^-1 s^-1.

The caps are consumed by ``CoupledVessel.equilibrate_total`` and the batched
equilibrium path through ``enforce_phase_caps``.  When the unconstrained map
predicts more precipitation than a cap, the capped amount is fixed in an inert
block at the cap and the remaining accessible system is re-equilibrated.
Hematite and Au(element) are protected and cannot be targeted.
"""
from __future__ import annotations

import math
from typing import Any

from phreeqpyne.icdr.linked import STOICH

SCHEMA_VERSION = "stage10_phase_kinetics_v1"
STATE_KEY = "phase_kinetics_v1"
METADATA_TYPE = SCHEMA_VERSION
SHELL_SCOPES = ("all", "except_outermost", "outermost_only")
MODES = ("nucleation_delay", "max_precipitation_rate")
PROTECTED_PHASES = {
    "Hematite": "Hematite dissolution belongs to the rate-control domain",
    "Au(element)": "Au(element) is the gold tracer phase and is protected",
}
_TOP_KEYS = frozenset({"enabled", "schema_version", "rules", "label", "note"})
_RULE_KEYS = frozenset({
    "phase", "mode", "shell_scope", "delay_s", "rate_mol_per_kgw_s",
    "label", "note",
})


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _keys(block: dict[str, Any], allowed: frozenset[str], name: str) -> None:
    unknown = sorted(set(block) - set(allowed))
    if unknown:
        raise ValueError(
            f"unknown {name} key(s): {unknown}; allowed={sorted(allowed)}")


def parse_phase_kinetics(phase_kinetics: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(phase_kinetics, dict) or not phase_kinetics:
        raise ValueError("phase_kinetics block is required")
    cfg = dict(phase_kinetics)
    if cfg.get("enabled") is not True:
        raise ValueError("phase_kinetics.enabled must be true when the block is passed")
    if str(cfg.get("schema_version")) != SCHEMA_VERSION:
        raise ValueError(
            f"phase_kinetics.schema_version must be {SCHEMA_VERSION!r}; got "
            f"{cfg.get('schema_version')!r}")
    _keys(cfg, _TOP_KEYS, "phase_kinetics")
    rules_raw = cfg.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        raise ValueError("phase_kinetics.rules must be a non-empty list")
    seen: set[str] = set()
    rules: list[dict[str, Any]] = []
    for idx, raw in enumerate(rules_raw):
        if not isinstance(raw, dict):
            raise ValueError(f"phase_kinetics.rules[{idx}] must be an object")
        _keys(raw, _RULE_KEYS, f"phase_kinetics.rules[{idx}]")
        phase = str(raw.get("phase", ""))
        if phase not in STOICH:
            raise ValueError(f"unknown phase in phase_kinetics: {phase!r}")
        if phase in PROTECTED_PHASES:
            raise ValueError(f"{phase}: {PROTECTED_PHASES[phase]}")
        if phase in seen:
            raise ValueError(f"duplicate phase_kinetics rule for {phase!r}")
        seen.add(phase)
        mode = str(raw.get("mode", ""))
        if mode not in MODES:
            raise ValueError(
                f"unknown phase_kinetics mode {mode!r}; expected one of {MODES}")
        scope = str(raw.get("shell_scope", "all"))
        if scope not in SHELL_SCOPES:
            raise ValueError(
                f"unknown shell_scope {scope!r}; expected one of {SHELL_SCOPES}")
        rule: dict[str, Any] = {
            "phase": phase, "mode": mode, "shell_scope": scope,
            "label": raw.get("label"), "note": raw.get("note"),
        }
        if mode == "nucleation_delay":
            if "rate_mol_per_kgw_s" in raw:
                raise ValueError(
                    "nucleation_delay rule must not specify rate_mol_per_kgw_s")
            if "delay_s" not in raw:
                raise ValueError("nucleation_delay rule requires delay_s")
            delay = _finite(raw["delay_s"], f"rules[{idx}].delay_s")
            if delay < 0.0:
                raise ValueError(f"delay_s must be >= 0, got {delay}")
            rule["delay_s"] = delay
            rule["rate_mol_per_kgw_s"] = None
        else:
            if "delay_s" in raw:
                raise ValueError(
                    "max_precipitation_rate rule must not specify delay_s")
            if "rate_mol_per_kgw_s" not in raw:
                raise ValueError(
                    "max_precipitation_rate rule requires rate_mol_per_kgw_s")
            rate = _finite(raw["rate_mol_per_kgw_s"],
                           f"rules[{idx}].rate_mol_per_kgw_s")
            if rate < 0.0:
                raise ValueError(f"rate_mol_per_kgw_s must be >= 0, got {rate}")
            rule["delay_s"] = None
            rule["rate_mol_per_kgw_s"] = rate
        rules.append(rule)
    return {
        "schema_version": SCHEMA_VERSION,
        "enabled": True,
        "rules": tuple(rules),
        "label": cfg.get("label"),
        "note": cfg.get("note"),
        "synthetic": True,
        "calibrated": False,
    }


def phase_kinetics_public_config(parsed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": parsed["schema_version"],
        "enabled": True,
        "rules": [dict(rule) for rule in parsed["rules"]],
        "label": parsed.get("label"),
        "note": parsed.get("note"),
    }


def phase_kinetics_metadata(parsed: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": METADATA_TYPE,
        "schema_version": SCHEMA_VERSION,
        "rules": [dict(rule) for rule in parsed["rules"]],
        "label": parsed.get("label"),
        "note": parsed.get("note"),
        "law": (
            "upper bound p_out <= p_stored + rate*dt (or p_out <= p_stored "
            "while t_end <= delay_s); activated only when unconstrained "
            "p_out exceeds the cap, then the capped amount is held inert and "
            "the accessible system is re-equilibrated"),
        "units": {
            "stored_mol_per_kgw": "mol kg_water^-1 per shell",
            "cap_mol_per_kgw": "mol kg_water^-1 per shell",
            "delay_s": "s from t=0",
            "rate_mol_per_kgw_s": "mol kg_water^-1 s^-1",
        },
        "protected_phases": sorted(PROTECTED_PHASES),
        "calibrated": False,
        "synthetic": True,
        "default_off_preserves_history": True,
    }


def evaluate_phase_kinetics_step(parsed: dict[str, Any], *, time_s: float,
                                 dt: float, shells: list[dict[str, Any]]
                                 ) -> tuple[dict[str, dict[str, float]],
                                            list[dict[str, Any]]]:
    t0 = _finite(time_s, "time_s")
    dt_f = _finite(dt, "dt")
    if t0 < 0.0 or dt_f <= 0.0:
        raise RuntimeError(f"invalid phase-kinetics interval t={t0}, dt={dt_f}")
    t1 = t0 + dt_f
    caps: dict[str, dict[str, float]] = {}
    rows: list[dict[str, Any]] = []
    for shell in shells:
        domain = str(shell["domain"])
        k = int(shell["shell_index"])
        n = int(shell["n_shells"])
        phases = shell.get("phase_moles_per_kgw") or {}
        if n < 1 or not 0 <= k < n:
            raise RuntimeError(f"invalid shell index {k} of {n} for {domain}")
        for rule in parsed["rules"]:
            phase = rule["phase"]
            scope = rule["shell_scope"]
            if scope != "all" and n < 2:
                raise RuntimeError(f"shell_scope={scope!r} requires n_shells>=2")
            if scope == "all":
                applies = True
            elif scope == "except_outermost":
                applies = k != n - 1
            else:
                applies = k == n - 1
            stored = phases.get(phase, 0.0)
            stored_f = _finite(stored, f"{domain}/{phase} stored amount")
            if stored_f < 0.0:
                raise RuntimeError(
                    f"negative stored {phase} in {domain}: {stored_f}")
            if not applies:
                active = False
                cap = None
            elif rule["mode"] == "nucleation_delay":
                active = t1 <= float(rule["delay_s"]) + 1e-9
                cap = stored_f if active else None
            else:
                active = True
                cap = stored_f + float(rule["rate_mol_per_kgw_s"]) * dt_f
                if not math.isfinite(cap) or cap < 0.0:
                    raise RuntimeError(f"invalid precipitation cap for {domain}/{phase}")
            if cap is not None:
                caps.setdefault(domain, {})[phase] = float(cap)
            rows.append({
                "domain": domain,
                "shell_index": k,
                "n_shells": n,
                "phase": phase,
                "mode": rule["mode"],
                "shell_scope": scope,
                "rule_label": rule.get("label"),
                "rule_note": rule.get("note"),
                "scope_applies": bool(applies),
                "rule_active": bool(active),
                "t_start_s": float(t0),
                "t_end_s": float(t1),
                "dt_s": float(dt_f),
                "delay_s": rule.get("delay_s"),
                "rate_mol_per_kgw_s": rule.get("rate_mol_per_kgw_s"),
                "stored_mol_per_kgw": float(stored_f),
                "cap_mol_per_kgw": cap,
                "equilibrium_calls": 0,
                "binding_calls": 0,
                "binding": False,
                "fixed_phases": [],
                "binding_rounds": 0,
                "last_unconstrained_mol_per_kgw": None,
                "last_final_mol_per_kgw": None,
                "max_unconstrained_excess_mol_per_kgw": 0.0,
            })
    return caps, rows


__all__ = [
    "SCHEMA_VERSION", "STATE_KEY", "METADATA_TYPE", "SHELL_SCOPES", "MODES",
    "PROTECTED_PHASES", "parse_phase_kinetics", "phase_kinetics_public_config",
    "phase_kinetics_metadata", "evaluate_phase_kinetics_step",
]
