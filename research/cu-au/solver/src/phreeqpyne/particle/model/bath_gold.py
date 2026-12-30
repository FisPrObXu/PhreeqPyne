"""Versioned dynamic finite-gold bath solid control (synthetic, default off).

The control adds one independent bulk equilibrium phase, ``Au(element)``,
initialized with zero solid moles, so the bulk and particle shells compete for
the same finite dissolved gold inventory.  It adds no gold source, no
nucleation barrier, no particle count or size distribution and does not inject
the offline static precipitation fraction into a dynamic trajectory.

When disabled (or absent) no key is written to snapshots/checkpoints and every
historical code path is preserved unchanged.
"""
from __future__ import annotations

import copy
from typing import Any

SCHEMA_VERSION = "stage10_bath_gold_v1"
STATE_KEY = "bath_gold_v1"
METADATA_TYPE = SCHEMA_VERSION
PHASE = "Au(element)"
_KEYS = frozenset({"enabled", "schema_version", "phase", "label", "note"})


def parse_bath_gold(raw: Any) -> dict[str, Any]:
    """Strictly validate the versioned enabling block for the bulk gold phase."""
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
    for key in ("label", "note"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"bath_gold.{key} must be a nonempty string")
    parsed = copy.deepcopy(raw)
    parsed["enabled"] = True
    parsed["schema_version"] = SCHEMA_VERSION
    parsed["phase"] = PHASE
    parsed["synthetic"] = True
    parsed["calibrated"] = False
    return parsed


def bath_gold_public_config(parsed: dict[str, Any]) -> dict[str, Any]:
    """Return the strict five-key public configuration."""
    return {
        "enabled": True,
        "schema_version": parsed["schema_version"],
        "phase": parsed["phase"],
        "label": parsed["label"],
        "note": parsed["note"],
    }


def bath_gold_metadata(parsed: dict[str, Any]) -> dict[str, Any]:
    """Describe the declared mechanism and its limitations for provenance."""
    return {
        "type": METADATA_TYPE,
        "schema_version": SCHEMA_VERSION,
        "state_key": STATE_KEY,
        "phase": parsed["phase"],
        "initial_solid_mol": 0.0,
        "initial_solid_mol_per_kgw": 0.0,
        "units": "mol (absolute vessel solid inventory; initial zero)",
        "label": parsed["label"],
        "note": parsed["note"],
        "synthetic": True,
        "calibrated": False,
        "default_off_preserves_history": True,
        "no_static_injection": True,
        "source": "user-provided r3 protocol section 15 (pre-registered synthetic control)",
        "law": (
            "Independent single dense equilibrium phase Au(element) in the bulk "
            "vessel only; initial moles 0; equilibrium phase precipitation when "
            "SI_Au(element)>0 and dissolution when SI_Au(element)<0, sharing the "
            "same finite dissolved Au inventory with the particle shells; "
            "no added gold, no nucleation barrier, no particle count or size "
            "distribution, no aggregation or surface reaction."
        ),
        "limitations": (
            "Thermodynamic screening control only; not a nucleation threshold, "
            "measured grain size, visible-gold particle model or calibrated kinetics."
        ),
    }
