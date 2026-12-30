"""Versioned finite-rate bulk Au(element) sink (synthetic, default off).

Adds an optional absolute upper bound on net bulk Au(element) precipitation per
accepted transport step while keeping the v1 equilibrium phase and the same
finite dissolved-gold inventory.  The v2 control never creates gold, never
adds a static solid injection and never changes a disabled/v1 trajectory.
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any

import phreeqpyne.icdr.linked as _linked
from . import bath_gold as s10bg

SCHEMA_VERSION = "stage10_bath_gold_v2"
STATE_KEY = "bath_gold_v2"
METADATA_TYPE = SCHEMA_VERSION
PHASE = "Au(element)"
_KEYS = frozenset({
    "enabled", "schema_version", "phase",
    "max_precipitation_rate_mol_per_s", "delay_s", "label", "note",
})
BATH_GOLD_KEYS = (s10bg.STATE_KEY, STATE_KEY)
_FIELD = re.compile(
    r"(?m)^(\s*-(moles|initial_moles|delta)\s+)([^\s\n]+)")
# The v2 guard is an implementation-conservation check, not a solver tolerance:
# it is 100x tighter than the v6 engine convergence tolerance (1e-6, kept in
# engine_knobs) and scales with total bulk Au. Persistent-mode trace-Au inert
# re-speciation can leave a ~1e-10 relative total-Au roundoff residual, so one
# repeat pass is allowed before rejecting a genuinely nonconserving state.
_CONSERVATION_RTOL = 1.0e-8
_DECISION_RTOL = 1.0e-12
_MAX_INERT_ATTEMPTS = 3


def _nonnegative_number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(
            f"bath_gold.{name} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(
            f"bath_gold.{name} must be a finite nonnegative number")
    return number


def parse_bath_gold_v2(raw: Any) -> dict[str, Any]:
    """Strictly validate the versioned finite-rate bath gold block."""
    if not isinstance(raw, dict):
        raise ValueError("bath_gold block must be an object")
    unknown = sorted(set(raw) - _KEYS)
    if unknown:
        raise ValueError(f"unknown bath_gold key(s): {unknown}")
    missing = sorted(_KEYS - set(raw))
    if missing:
        raise ValueError(f"bath_gold block missing key(s): {missing}")
    if raw.get("enabled") is not True:
        raise ValueError("bath_gold.enabled must be boolean true when enabled")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"bath_gold.schema_version must be {SCHEMA_VERSION!r}; "
            f"got {raw.get('schema_version')!r}")
    if raw.get("phase") != PHASE:
        raise ValueError(f"bath_gold.phase must be {PHASE!r}")
    rate = _nonnegative_number(
        raw.get("max_precipitation_rate_mol_per_s"),
        "max_precipitation_rate_mol_per_s")
    delay = _nonnegative_number(raw.get("delay_s"), "delay_s")
    for key in ("label", "note"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"bath_gold.{key} must be a nonempty string")
    parsed = copy.deepcopy(raw)
    parsed["enabled"] = True
    parsed["schema_version"] = SCHEMA_VERSION
    parsed["phase"] = PHASE
    parsed["max_precipitation_rate_mol_per_s"] = rate
    parsed["delay_s"] = delay
    parsed["synthetic"] = True
    parsed["calibrated"] = False
    return parsed


def bath_gold_public_config_v2(parsed: dict[str, Any]) -> dict[str, Any]:
    """Return the strict seven-key public v2 configuration."""
    return {
        "enabled": True,
        "schema_version": SCHEMA_VERSION,
        "phase": PHASE,
        "max_precipitation_rate_mol_per_s": float(
            parsed["max_precipitation_rate_mol_per_s"]),
        "delay_s": float(parsed["delay_s"]),
        "label": parsed["label"],
        "note": parsed["note"],
    }


def bath_gold_metadata_v2(parsed: dict[str, Any]) -> dict[str, Any]:
    """Describe the v2 finite-rate control and its limitations."""
    return {
        "type": METADATA_TYPE,
        "schema_version": SCHEMA_VERSION,
        "state_key": STATE_KEY,
        "phase": parsed["phase"],
        "initial_solid_mol": 0.0,
        "initial_solid_mol_per_kgw": 0.0,
        "max_precipitation_rate_mol_per_s": float(
            parsed["max_precipitation_rate_mol_per_s"]),
        "delay_s": float(parsed["delay_s"]),
        "units": (
            "max_precipitation_rate_mol_per_s: mol/s (absolute vessel solid "
            "Au element precipitation increment per active accepted-step "
            "second); delay_s: s after t=0 before the cap is active; "
            "solid inventories mol"
        ),
        "label": parsed["label"],
        "note": parsed["note"],
        "synthetic": True,
        "calibrated": False,
        "default_off_preserves_history": True,
        "no_static_injection": True,
        "initial_bulk_equilibrium": "speciate_inert_no_precipitation",
        "source": (
            "user-provided r3 protocol section 15 extension "
            "(pre-registered synthetic rate-limited bulk gold sink)"
        ),
        "law": (
            "Independent single dense equilibrium phase Au(element) in the "
            "bulk vessel only; initial solid moles 0 and t=0 bulk state is "
            "speciated without precipitation; on each accepted step net "
            "solid Au increase is capped at min(equilibrium precipitation, "
            "max_precipitation_rate_mol_per_s * active_step_seconds), where "
            "active_step_seconds excludes time before delay_s; dissolution "
            "and zero-rate no-precipitation controls are unrestricted; "
            "no added gold, no static injection, no nucleation barrier, no "
            "particle count or size distribution, no aggregation or surface "
            "reaction."
        ),
        "limitations": (
            "Thermodynamic/numerical rate-cap screening control only; not a "
            "measured precipitation kinetic constant, nucleation threshold, "
            "measured grain size, visible-gold particle model or calibrated "
            "rate law."
        ),
    }


def is_rate_limited_bath_gold(parsed: Any) -> bool:
    return (isinstance(parsed, dict)
            and parsed.get("schema_version") == SCHEMA_VERSION)


def parse_bath_gold_any(raw: Any) -> dict[str, Any]:
    """Dispatch v2 by schema; otherwise preserve the v1 parser/behavior."""
    if isinstance(raw, dict) and raw.get("schema_version") == SCHEMA_VERSION:
        return parse_bath_gold_v2(raw)
    return s10bg.parse_bath_gold(raw)


def bath_gold_public_config_any(parsed: dict[str, Any]) -> dict[str, Any]:
    if is_rate_limited_bath_gold(parsed):
        return bath_gold_public_config_v2(parsed)
    return s10bg.bath_gold_public_config(parsed)


def bath_gold_metadata_any(parsed: dict[str, Any]) -> dict[str, Any]:
    if is_rate_limited_bath_gold(parsed):
        return bath_gold_metadata_v2(parsed)
    return s10bg.bath_gold_metadata(parsed)


def bath_gold_state_key(parsed: dict[str, Any]) -> str:
    if is_rate_limited_bath_gold(parsed):
        return STATE_KEY
    return s10bg.STATE_KEY


def bath_gold_runtime_state(parsed: dict[str, Any]) -> dict[str, Any]:
    if is_rate_limited_bath_gold(parsed):
        return {
            "schema_version": SCHEMA_VERSION,
            "phase": parsed["phase"],
            "max_precipitation_rate_mol_per_s": float(
                parsed["max_precipitation_rate_mol_per_s"]),
            "delay_s": float(parsed["delay_s"]),
        }
    return {"phase": parsed["phase"]}


def bath_gold_snapshot_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    if is_rate_limited_bath_gold(parsed):
        return bath_gold_runtime_state(parsed)
    return {
        "schema_version": s10bg.SCHEMA_VERSION,
        "phase": parsed["phase"],
    }


def bath_gold_checkpoint_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": parsed["schema_version"],
        "config": bath_gold_public_config_any(parsed),
    }


def validate_bath_gold_map(
        mapping: dict[str, Any], parsed: dict[str, Any] | None, *,
        kind: str) -> None:
    """Validate snapshot/checkpoint bath-gold entries and reject mixing."""
    if kind not in ("snapshot", "checkpoint"):
        raise ValueError(f"unknown validation kind {kind!r}")
    if parsed is None:
        for key in BATH_GOLD_KEYS:
            if key in mapping:
                raise ValueError(
                    f"{kind} {key} configuration differs")
        return
    key = bath_gold_state_key(parsed)
    for other in BATH_GOLD_KEYS:
        if other != key and other in mapping:
            raise ValueError(
                f"{kind} {other} configuration differs")
    extra = mapping.get(key)
    if not isinstance(extra, dict):
        raise ValueError(f"{kind} is missing {key} state")
    schema = parsed["schema_version"]
    if extra.get("schema_version") != schema:
        raise ValueError(
            f"{kind} {key} schema mismatch: "
            f"{extra.get('schema_version')!r}")
    if kind == "snapshot":
        if extra.get("phase") != parsed["phase"]:
            raise ValueError(
                f"{kind} {key} phase mismatch: "
                f"{extra.get('phase')!r}")
        if is_rate_limited_bath_gold(parsed):
            for field in ("max_precipitation_rate_mol_per_s", "delay_s"):
                if (field not in extra
                        or type(extra[field]) not in (int, float)
                        or float(extra[field]) != float(parsed[field])):
                    raise ValueError(
                        f"{kind} {key} configuration differs")
    else:
        if extra.get("config") != bath_gold_public_config_any(parsed):
            raise ValueError(
                f"{kind} {key} configuration differs")


def active_precipitation_window_s(
        time_s: float, dt: float, delay_s: float) -> float:
    """Return the portion of [time_s, time_s+dt] at or after delay_s."""
    time_value = float(time_s)
    dt_value = float(dt)
    delay_value = float(delay_s)
    if not (math.isfinite(time_value) and time_value >= 0.0):
        raise ValueError("time_s must be finite and nonnegative")
    if not (math.isfinite(dt_value) and dt_value > 0.0):
        raise ValueError("dt must be finite and positive")
    if not (math.isfinite(delay_value) and delay_value >= 0.0):
        raise ValueError("delay_s must be finite and nonnegative")
    start = max(time_value, delay_value)
    return max(0.0, time_value + dt_value - start)


def _replace_phase_amount(raw: str, phase: str, moles: float) -> str:
    fluid, header, blocks, footer = _linked.split_phase_blocks(raw)
    if phase not in blocks:
        raise RuntimeError(
            f"rate-limited bulk gold phase block {phase!r} missing")
    block = blocks[phase]
    matches = list(_FIELD.finditer(block))
    if (len(matches) != 3
            or {match.group(2) for match in matches}
            != {"moles", "initial_moles", "delta"}):
        raise RuntimeError(
            f"rate-limited bulk gold phase block {phase!r} is incomplete")
    parts: list[str] = []
    offset = 0
    for match in matches:
        parts.append(block[offset:match.start(3)])
        if match.group(2) == "delta":
            parts.append("0")
        else:
            parts.append(format(float(moles), ".17g"))
        offset = match.end(3)
    parts.append(block[offset:])
    updated = "".join(parts)
    out = [fluid, header]
    for name, block_text in blocks.items():
        out.append(updated if name == phase else block_text)
    out.append(footer)
    return "".join(out)


def apply_rate_limited_bulk_gold(
        chem: Any, *, transported: Any, reacted: Any,
        water_kg: float, time_s: float, dt: float,
        config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Cap one bulk Au(element) equilibrium reaction at the v2 rate law.

    ``transported`` is the post-transport, pre-reaction bulk state; ``reacted``
    is the unconstrained equilibrium reaction result.  If the equilibrium net
    precipitation exceeds the finite-rate cap, the solid Au phase block is set
    to the allowed value and the bulk fluid is re-speciated with the remaining
    dissolved Au; total Au and all other channel totals are conserved.
    """
    if not is_rate_limited_bath_gold(config):
        raise ValueError("v2 rate-limited bath_gold configuration required")
    water = float(water_kg)
    if not (math.isfinite(water) and water > 0.0):
        raise ValueError("water_kg must be finite and positive")
    window = active_precipitation_window_s(time_s, dt, config["delay_s"])
    stored_map = _linked.phase_amounts(transported.raw)
    unconstrained_map = _linked.phase_amounts(reacted.raw)
    if PHASE not in stored_map:
        raise RuntimeError(
            f"rate-limited bulk gold phase block {PHASE!r} missing "
            "from transported state")
    if PHASE not in unconstrained_map:
        raise RuntimeError(
            f"rate-limited bulk gold phase block {PHASE!r} missing "
            "from reacted state")
    stored_ref = float(stored_map[PHASE])
    unconstrained_ref = float(unconstrained_map[PHASE])
    if not (math.isfinite(stored_ref) and stored_ref >= 0.0
            and math.isfinite(unconstrained_ref) and unconstrained_ref >= 0.0):
        raise RuntimeError("rate-limited bulk gold nonfinite or negative phase")
    rate = float(config["max_precipitation_rate_mol_per_s"])
    allowed_increment_mol = rate * window
    stored_mol = stored_ref * water
    allowed_ref = (stored_mol + allowed_increment_mol) / water
    allowed_mol = allowed_ref * water
    unconstrained_mol = unconstrained_ref * water
    au_idx = _linked.CHANNELS.index("Au")
    amounts = [float(x) for x in transported.amounts]
    total_ref = amounts[au_idx] + stored_ref
    if not math.isfinite(total_ref):
        raise RuntimeError(
            f"rate-limited bulk gold nonfinite total Au: {total_ref!r}")
    decision_scale = max(
        abs(unconstrained_ref), abs(allowed_ref), abs(stored_ref), 1.0e-30)
    decision_tol_ref = _DECISION_RTOL * decision_scale
    scale = max(abs(total_ref), abs(allowed_ref), abs(stored_ref), 1.0e-30)
    tol_ref = _CONSERVATION_RTOL * scale
    info = {
        "capped": False,
        "applied": False,
        "stored_mol": float(stored_mol),
        "unconstrained_mol": float(unconstrained_mol),
        "allowed_mol": float(allowed_mol),
        "stored_mol_per_ref_kg": float(stored_ref),
        "unconstrained_mol_per_ref_kg": float(unconstrained_ref),
        "allowed_mol_per_ref_kg": float(allowed_ref),
        "active_window_s": float(window),
        "delay_s": float(config["delay_s"]),
        "max_precipitation_rate_mol_per_s": float(rate),
        "time_s": float(time_s),
        "dt_s": float(dt),
        "water_kg": water,
        "conservation_tolerance_mol_per_ref_kg": float(tol_ref),
        "inert_speciation_attempts": 0,
    }
    if unconstrained_ref <= allowed_ref + decision_tol_ref:
        return reacted, info

    aq_ref = total_ref - allowed_ref
    if aq_ref < -tol_ref:
        raise RuntimeError(
            "rate-limited bulk gold Au conservation failed: "
            f"total_ref={total_ref!r} aq_ref={aq_ref!r}")
    if aq_ref < 0.0:
        aq_ref = 0.0
    seed = copy.deepcopy(transported)
    seed.raw = _replace_phase_amount(seed.raw, PHASE, allowed_ref)
    seed.amounts = list(amounts)
    seed.amounts[au_idx] = aq_ref
    if isinstance(seed.diagnostics, dict):
        seed.diagnostics = copy.deepcopy(seed.diagnostics)
        seed.diagnostics[f"phase_{PHASE}_mol_per_reference_kg"] = allowed_ref
    capped = None
    got_phase = got_aq = None
    for attempt in range(1, _MAX_INERT_ATTEMPTS + 1):
        capped = chem.speciate_inert(seed)
        capped_phase_map = _linked.phase_amounts(capped.raw)
        if PHASE not in capped_phase_map:
            raise RuntimeError(
                f"rate-limited bulk gold phase block {PHASE!r} missing "
                "after re-speciation")
        got_phase = float(capped_phase_map[PHASE])
        got_aq = float(capped.amounts[au_idx])
        if (math.isfinite(got_phase) and math.isfinite(got_aq)
                and abs(got_phase - allowed_ref) <= tol_ref
                and abs((got_aq + got_phase) - total_ref) <= tol_ref):
            break
    else:
        raise RuntimeError(
            "rate-limited bulk gold conservation failed after "
            f"{_MAX_INERT_ATTEMPTS} inert speciation attempts: "
            f"allowed={allowed_ref:.17g} got_phase={got_phase!r} "
            f"expected_total={total_ref:.17g} "
            f"got_total={((got_aq or 0.0) + (got_phase or 0.0)):.17g} "
            f"tol={tol_ref:.3e}")
    diag = capped.diagnostics
    if isinstance(diag, dict):
        diag = dict(diag)
        diag[f"phase_{PHASE}_mol_per_reference_kg"] = got_phase
        diag["total_Au_mol_per_reference_kg"] = got_aq + got_phase
        capped.diagnostics = diag
    info["capped"] = True
    info["applied"] = True
    info["inert_speciation_attempts"] = int(attempt)
    info["conservation_max_abs_error_mol_per_ref_kg"] = float(max(
        abs(got_phase - allowed_ref), abs((got_aq + got_phase) - total_ref)))
    return capped, info
