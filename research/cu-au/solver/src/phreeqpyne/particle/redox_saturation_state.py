"""Read-only extraction of checkpoint redox, saturation and aqueous state diagnostics."""
from __future__ import annotations

from math import isfinite

from ..icdr.linked import STOICH
from .comparison import checkpoint_regions

DIAGNOSTIC_KEYS = (
    "pH", "pe",
    "aq_Cu_mol_per_kgw", "aq_S_mol_per_kgw", "aq_Au_mol_per_kgw",
    "Sminus2_mol_per_kgw", "S6_mol_per_kgw",
    "Fe2_mol_per_kgw", "Fe3_mol_per_kgw",
    "SI_Hematite", "SI_Magnetite", "SI_Pyrite",
    "SI_Chalcopyrite(alpha)", "SI_Bornite(alpha)", "SI_Chalcocite(alpha)",
    "SI_Au(element)", "SI_Cu(element)",
)
SI_KEYS = tuple(key for key in DIAGNOSTIC_KEYS if key.startswith("SI_"))
REDOX_SATURATION_CAVEAT = (
    "Read-only extraction of PHREEQC diagnostic fields already stored in existing "
    "P2 checkpoints. Saturation indices describe the failed pure-phase local "
    "equilibrium states; bulk fluid and particle-shell states need not agree "
    "because the model applies local interfacial equilibrium without a bulk "
    "precipitation pathway or kinetics. This does not validate or fix P2, add "
    "thermodynamics or kinetics, fit observations, or predict the real experiment."
)
_ASSUMPTION = (
    "Diagnostic values are copied from each checkpoint state's stored diagnostics; "
    "missing keys remain null and no speciation or equilibrium calculation is "
    "repeated."
)


def _finite_or_none(value, key: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"diagnostic {key} must be numeric or null")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"diagnostic {key} must be finite")
    return value


def _state_diagnostics(state: dict) -> dict:
    raw = state.get("diagnostics")
    if not isinstance(raw, dict):
        raise ValueError("checkpoint state diagnostics must be a dict")
    return {key: _finite_or_none(raw.get(key), key) for key in DIAGNOSTIC_KEYS}


def _min_max(values: list[float | None]) -> tuple[float | None, float | None]:
    present = [value for value in values if value is not None]
    if not present:
        return None, None
    return min(present), max(present)


def redox_saturation_state(checkpoint: dict) -> dict:
    if not isinstance(checkpoint, dict) or "time_s" not in checkpoint:
        raise ValueError("checkpoint must contain time_s")
    time_s = checkpoint["time_s"]
    if isinstance(time_s, bool) or not isinstance(time_s, (int, float)):
        raise ValueError("checkpoint time_s must be finite non-negative")
    time_s = float(time_s)
    if not isfinite(time_s) or time_s < 0.0:
        raise ValueError("checkpoint time_s must be finite non-negative")

    regions = checkpoint_regions(checkpoint)
    source_states = [checkpoint["bulk"]]
    for gclass, sclass in zip(
            checkpoint["geometry_signature"]["classes"], checkpoint["classes"], strict=True):
        if len(gclass["faces"]) - 1 != len(sclass["states"]):
            raise ValueError("checkpoint shell state count mismatch")
        source_states.extend(sclass["states"])
    if len(source_states) != len(regions):
        raise ValueError("checkpoint region/state count mismatch")

    rows = []
    for region, state in zip(regions, source_states):
        diagnostics = _state_diagnostics(state)
        phase_present = sorted(
            phase for phase, moles in region["phase_mol_total"].items() if moles > 0.0)
        rows.append({
            "region": region["region"],
            "class_name": region["class_name"],
            "shell_index": region["shell_index"],
            "depth_fraction_min": region["depth_fraction_min"],
            "depth_fraction_max": region["depth_fraction_max"],
            "capacity_total": region["capacity_total"],
            "phase_present": phase_present,
            "diagnostics": diagnostics,
        })

    bulk_rows = [row for row in rows if row["region"] == "bulk"]
    shell_rows = [row for row in rows if row["region"] == "particle_shell"]
    if len(bulk_rows) != 1:
        raise ValueError("checkpoint must contain exactly one bulk region")
    bulk = bulk_rows[0]
    shell_diag = {
        key: [row["diagnostics"][key] for row in shell_rows]
        for key in DIAGNOSTIC_KEYS
    }
    shell_summary = {}
    for key in DIAGNOSTIC_KEYS:
        low, high = _min_max(shell_diag[key])
        shell_summary[key] = {"min": low, "max": high}
    phase_counts = {
        phase: sum(1 for row in shell_rows if phase in row["phase_present"])
        for phase in STOICH
    }
    saturation_gap = {}
    for key in SI_KEYS:
        bulk_si = bulk["diagnostics"][key]
        shell_low = shell_summary[key]["min"]
        shell_high = shell_summary[key]["max"]
        saturation_gap[key] = {
            "bulk_si": bulk_si,
            "shell_min_si": shell_low,
            "shell_max_si": shell_high,
            "bulk_minus_shell_max_si": (
                None if bulk_si is None or shell_high is None else bulk_si - shell_high),
        }
    geometry = checkpoint.get("geometry_signature", {})
    return {
        "status": "checkpoint_redox_saturation_state_extracted",
        "time_s": time_s,
        "day": time_s / 86400.0,
        "series": geometry.get("series"),
        "regions": rows,
        "shell_summary": shell_summary,
        "phase_present_shell_counts": phase_counts,
        "saturation_gap": saturation_gap,
        "assumption": _ASSUMPTION,
        "caveat": REDOX_SATURATION_CAVEAT,
        "scope": {
            "experimental_fit_allowed": False,
            "checkpoint_modified": False,
            "pure_phase_ledger_modified": False,
            "production_entry_replaced": False,
            "model_status_is_failed_p2_pure_phase_assemblage": True,
            "kinetics_or_new_thermodynamics_added": False,
            "diagnostics_read_only_from_checkpoint": True,
        },
    }
