"""Initial chemical-equilibrium pre-solve for the stage-10 coupled vessel.

Enabled only by the advanced numerics profiles (v3_adaptive / v4_refdefault /
v5_refbudget; legacy_v1 / v2_relaxed construct the
model exactly as before).  Before the first dynamic step the declared bulk
solution and every shell state are brought to local chemical equilibrium at
their declared total element/mineral inventories.  The equilibrated states
replace the initial states used by the coupled Newton solver, while the
declared loading inventory (``model.initial_inventory`` and
``model.initial_water_kg``) is kept unchanged.  Equilibrium solvent-water
change is absorbed into ``model.chemical_water_change_kg`` so the stage-07/09
water-defect accounting stays exact from t = 0.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from phreeqpyne.particle.coupled_vessel import MATRIX, N_CHANNELS, PHASES, phase_vector
from phreeqpyne.particle.model import bath_gold_rate as s10bgr

INITIAL_EQUILIBRIUM_VERSION = "stage10_initial_equilibrium_v3_refbudget_2026-12-22"
WATER_IDX = 12
_DIAG_KEYS = ("pH", "pe", "equilibrium_fugacity_H2S(g)_atm", "sp_H2S")


def _diagnostic_summary(state) -> dict[str, Any]:
    d = state.diagnostics
    out = {}
    for key in _DIAG_KEYS:
        if key in d:
            out[key] = float(d[key])
    phases = phase_vector(state)
    out["phases_nonzero_mol_per_ref_kg"] = {
        name: float(phases[i]) for i, name in enumerate(PHASES)
        if float(phases[i]) != 0.0
    }
    return out


def _region_totals_per_ref_kg(state) -> np.ndarray:
    return np.asarray(state.amounts, dtype=float) + phase_vector(state) @ MATRIX


def apply_initial_equilibrium(model) -> dict[str, Any]:
    """Equilibrate the declared t=0 bulk/shell states at fixed totals."""
    t0 = time.time()
    profiles_enabled = bool(getattr(model, "bulk_phases_enabled", False))
    rate_limited_bulk_gold = s10bgr.is_rate_limited_bath_gold(
        getattr(model, "bath_gold", None))
    inv_before = np.asarray(model.channel_inventory(), dtype=float)
    water_before = float(inv_before[WATER_IDX])
    regions: dict[str, dict[str, Any]] = {}
    worst_nonwater = {"abs": 0.0, "relative": 0.0, "region": None, "channel": None}
    violations: list[str] = []

    # Bulk: direct aqueous equilibrium when no solid phases are enabled;
    # otherwise the full coupled equilibrium map at declared per-kg totals.
    bulk_before_amounts = np.asarray(model.bulk.amounts, dtype=float).copy()
    bulk_totals_before = _region_totals_per_ref_kg(model.bulk)
    bulk_before = _diagnostic_summary(model.bulk)
    from . import pilot_chc
    if pilot_chc.enabled():
        model.bulk = model.chemistry.speciate_inert(copy.deepcopy(model.bulk))
        bulk_gold_initial_mode = "speciate_inert_bulk_chc_t0"
    elif rate_limited_bulk_gold:
        model.bulk = model.chemistry.speciate_inert(
            copy.deepcopy(model.bulk))
        bulk_gold_initial_mode = "speciate_inert_finite_rate_v2"
    elif profiles_enabled:
        bulk_reacted, b_eq, p_eq = model.equilibrate_total(
            model.bulk, bulk_totals_before)
        model.bulk = bulk_reacted
        bulk_gold_initial_mode = "equilibrate_total"
    else:
        model.bulk = model.chemistry.react(copy.deepcopy(model.bulk))
        bulk_gold_initial_mode = "react"
    bulk_after_amounts = np.asarray(model.bulk.amounts, dtype=float)
    bulk_totals_after = _region_totals_per_ref_kg(model.bulk)
    bulk_delta = bulk_totals_after - bulk_totals_before
    bulk_cap = float(model.bulk_water_kg)
    regions["bulk"] = {
        "kind": "bulk",
        "capacity_kg": bulk_cap,
        "before": bulk_before,
        "after": _diagnostic_summary(model.bulk),
        "amount_delta_per_ref_kg": {
            name: float(bulk_after_amounts[i] - bulk_before_amounts[i])
            for i, name in enumerate(("Na", "Cl", "K", "P", "Cu", "Fe", "S",
                                      "Au", "H", "O", "charge_positive",
                                      "charge_negative", "water", "N", "Acetate"))
        },
        "total_delta_per_ref_kg": {
            f"ch{i}": float(bulk_delta[i]) for i in range(N_CHANNELS)
            if float(bulk_delta[i]) != 0.0
        },
        "inventory_water_delta_kg": float(bulk_delta[WATER_IDX] * bulk_cap),
        "bulk_gold_initial_mode": bulk_gold_initial_mode,
        "finite_rate_bulk_gold_no_t0_precipitation": bool(
            rate_limited_bulk_gold),
    }
    if profiles_enabled:
        regions["bulk"]["b_eq"] = [float(x) for x in b_eq]
        regions["bulk"]["p_eq"] = [float(x) for x in p_eq]

    # Shells: each shell equilibrates at its own per-reference-kg total
    # (aqueous + solid phase stoichiometry) with the existing equilibrium map.
    for j, item in enumerate(model.classes):
        for k, (state, cap) in enumerate(zip(item["states"], item["capacities"])):
            totals_before = _region_totals_per_ref_kg(state)
            before_amounts = np.asarray(state.amounts, dtype=float).copy()
            before_summary = _diagnostic_summary(state)
            reacted, b_eq, p_eq = model.equilibrate_total(state, totals_before)
            item["states"][k] = reacted
            after_amounts = np.asarray(reacted.amounts, dtype=float)
            totals_after = _region_totals_per_ref_kg(reacted)
            delta = totals_after - totals_before
            weight = float(cap) * float(item["count"])
            active_allowed = (1e-6 * np.abs(totals_before)
                              + float(model.equilibrium_abs_floor_mol_per_kg))
            # Non-active element channels must be conserved by SOLUTION_MODIFY;
            # charge split is restored exactly by the chemistry adapter.
            nonactive_idx = [i for i in range(N_CHANNELS)
                             if i not in (4, 5, 6, 7, 9, WATER_IDX)]
            for i in nonactive_idx:
                abs_d = abs(float(delta[i]))
                rel_d = abs_d / max(abs(float(totals_before[i])), 1.0)
                ref = totals_before[i]
                if rel_d > worst_nonwater["relative"]:
                    worst_nonwater = {"abs": abs_d, "relative": rel_d,
                                      "region": f"shell{j}.{k}",
                                      "channel": f"ch{i}"}
                if abs_d > 1e-6 * max(abs(float(ref)), 1.0):
                    violations.append(
                        f"shell{j}.{k} ch{i}: before={float(ref):.17g} delta={float(delta[i]):.3e}")
            for i in (4, 5, 6, 7, 9):
                if not np.isfinite(delta[i]) or abs(delta[i]) > active_allowed[i]:
                    violations.append(
                        f"shell{j}.{k} active ch{i}: delta={float(delta[i]):.3e} > {active_allowed[i]:.3e}")
            regions[f"shell{j}.{k}"] = {
                "kind": "shell",
                "class": item["name"],
                "shell": k,
                "capacity_kg": float(cap),
                "count": float(item["count"]),
                "before": before_summary,
                "after": _diagnostic_summary(reacted),
                "amount_delta_per_ref_kg": {
                    name: float(after_amounts[i] - before_amounts[i])
                    for i, name in enumerate(("Na", "Cl", "K", "P", "Cu", "Fe", "S",
                                              "Au", "H", "O", "charge_positive",
                                              "charge_negative", "water", "N", "Acetate"))
                },
                "total_delta_per_ref_kg": {
                    f"ch{i}": float(delta[i]) for i in range(N_CHANNELS)
                    if float(delta[i]) != 0.0
                },
                "active_max_delta_ratio": float(max(
                    abs(float(delta[i])) / active_allowed[i] for i in (4, 5, 6, 7, 9))),
                "inventory_water_delta_kg": float(delta[WATER_IDX] * weight),
                "b_eq": [float(x) for x in b_eq],
                "p_eq": [float(x) for x in p_eq],
            }

    inv_after = np.asarray(model.channel_inventory(), dtype=float)
    inv_delta = inv_after - inv_before
    water_delta = float(inv_after[WATER_IDX] - water_before)
    model.chemical_water_change_kg = float(model.chemical_water_change_kg) + water_delta
    model.p0_balance = model._p0_balance()
    solid_before = copy.deepcopy(getattr(model, "initial_solid_volume_check", None))
    if hasattr(model, "initial_solid_volume_check"):
        model.initial_solid_volume_check = model._initial_solid_volume_audit()
    # Geometry signature is frozen at declared loading geometry and must not
    # be invalidated by initial speciation.
    inv_check = model.channel_inventory()
    water_defect = abs(float(inv_check[WATER_IDX]) - float(model.initial_water_kg)
                       - float(model.chemical_water_change_kg))
    if violations:
        raise RuntimeError(
            "initial equilibrium conservation failure: " + "; ".join(violations[:8]))
    if water_defect > 1e-6 * max(1.0, float(model.initial_water_kg)):
        raise RuntimeError(
            f"initial equilibrium water accounting defect {water_defect:.3e} kg")

    meta = {
        "version": INITIAL_EQUILIBRIUM_VERSION,
        "applied": True,
        "numerics_profile": getattr(model, "numerics_profile", None),
        "numerics_version": getattr(model, "numerics_version", None),
        "regions": regions,
        "inventory_before": [float(x) for x in inv_before],
        "inventory_after": [float(x) for x in inv_after],
        "inventory_delta": {f"ch{i}": float(inv_delta[i])
                            for i in range(N_CHANNELS)
                            if float(inv_delta[i]) != 0.0},
        "water_inventory_delta_kg": water_delta,
        "chemical_water_change_kg_after_initial_equilibrium": float(
            model.chemical_water_change_kg),
        "water_defect_kg_at_t0": water_defect,
        "worst_nonwater_channel_delta": worst_nonwater,
        "initial_inventory_unchanged": True,
        "bath_gold_v2_initial_bulk_sink_skipped": bool(
            rate_limited_bulk_gold),
        "initial_water_kg": float(model.initial_water_kg),
        "solid_volume_audit_before": solid_before,
        "solid_volume_audit_after": copy.deepcopy(
            getattr(model, "initial_solid_volume_check", None)),
        "elapsed_s": float(time.time() - t0),
    }
    model.initial_equilibrium_metadata = meta
    return meta
