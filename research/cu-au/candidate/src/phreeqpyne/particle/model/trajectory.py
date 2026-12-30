"""Single-particle finite-bath trajectory, mediated by the shared ICDR transport kernel."""
from __future__ import annotations
import copy
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from . import chemistry as s10  # noqa: E402  (installs the 15-channel layout first)
from . import diagnostics as sd  # noqa: E402
from .moving_boundary import MovingBoundaryVessel  # noqa: E402
from . import rate_control as s10rc3  # noqa: E402
from . import phase_selection as s10ps2  # noqa: E402
from . import phase_kinetics as s10pk  # noqa: E402
from . import bath_gold as s10bg  # noqa: E402
from . import bath_gold_rate as s10bgr  # noqa: E402
from . import numerics as s10n  # noqa: E402  (N-class numerics profile)
from . import conservation as s10sc6  # noqa: E402  (frozen v6 schemas/constants)
from . import coupling as s10sc3  # noqa: E402  (v6 mixin + rate v3)
from . import release as s10rel  # noqa: E402  (P4 cumulative TAA release laws)
from phreeqpyne.icdr.linked import CHANNELS, STOICH  # noqa: E402
from phreeqpyne.particle.vessel import StepRejected  # noqa: E402

if tuple(CHANNELS) != s10.STAGE10_CHANNELS:
    raise RuntimeError("stage-10 15-channel layout not active: " + repr(tuple(CHANNELS)))

DAY = 86400.0
STATE_ELEMENTS = (*s10.STAGE10_ELEMENTS, "H", "O")  # 12 channels incl. N, Acetate
LEGACY_STATE_ELEMENTS = tuple(sd.STATE_ELEMENTS)    # 8 elements + H + O
ELEMENTS = tuple(sd.ELEMENTS)
PHASES = tuple(sd.PHASES)
FIVE_PHASES = tuple(sd.FIVE_PHASES)
PHASE_SAFE = dict(sd.PHASE_SAFE)
P_MATRIX = np.asarray(sd.P_MATRIX, dtype=float)
ACTIVE_IDX = (4, 5, 6, 7, 9)  # Cu Fe S Au O (linked indices, unchanged)
CH_IDX = {ch: i for i, ch in enumerate(CHANNELS)}
ELEMENT_IDX = tuple(CH_IDX[e] for e in STATE_ELEMENTS)
LEGACY_ELEMENT_IDX = tuple(CH_IDX[e] for e in LEGACY_STATE_ELEMENTS)
N_IDX = CH_IDX["N"]
ACETATE_IDX = CH_IDX["Acetate"]
WATER_IDX = CH_IDX["water"]
CHARGE_POS_IDX = CH_IDX["charge_positive"]
CHARGE_NEG_IDX = CH_IDX["charge_negative"]
N_CHANNELS_LOCAL = len(CHANNELS)

_BASE_SPECIES = {name for name, _ in sd.SPECIES_MAP}
STAGE10_NEW_SPECIES = tuple(s for s in s10.STAGE10_EXTRA_SPECIES
                            if s not in _BASE_SPECIES)
if len(STAGE10_NEW_SPECIES) != 49:
    raise RuntimeError(f"expected 49 new stage-10 species, got {len(STAGE10_NEW_SPECIES)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json_safe(row.get(k)) for k in keys})


def state_diagnostics_row(state, *, particle_id: str, scope: str, shell_index: int,
                          step_index: int, time_s: float, dt_s: float | None,
                          day: float, series: str, class_name: str,
                          population_count: float) -> dict[str, Any]:
    diag = state.diagnostics
    acts = sd.parse_activities(state.raw)
    row: dict[str, Any] = {
        "particle_id": particle_id, "series": series, "class_name": class_name,
        "population_count": float(population_count), "step_index": int(step_index),
        "time_s": float(time_s), "day": float(day),
        "segment_dt_s": None if dt_s is None else float(dt_s),
        "scope": scope, "shell_index": int(shell_index),
        "pH": float(diag.get("pH", math.nan)) if "pH" in diag else None,
        "pe": float(diag.get("pe", math.nan)) if "pe" in diag else None,
        "log_a_e_minus": -float(diag["pe"]) if "pe" in diag else None,
        "water_activity": float(diag.get("water_activity", math.nan)) if "water_activity" in diag else None,
        "ionic_strength_mol_kgw": float(diag.get("ionic_strength_mol_kgw", math.nan)) if "ionic_strength_mol_kgw" in diag else None,
        "density_kg_L": float(diag.get("density_kg_L", math.nan)) if "density_kg_L" in diag else None,
        "pressure_atm": float(diag.get("pressure_atm", math.nan)) if "pressure_atm" in diag else None,
        "aq_H2S_fugacity_atm": float(diag.get("equilibrium_fugacity_H2S(g)_atm", math.nan)) if "equilibrium_fugacity_H2S(g)_atm" in diag else None,
        "log_a_Hplus_from_pH": -float(diag["pH"]) if "pH" in diag else None,
    }
    for sp_name, col in sd.SPECIES_MAP:
        key = f"sp_{sp_name}"
        row[col] = float(diag[key]) if key in diag else None
    for sp_name in STAGE10_NEW_SPECIES:
        key = f"sp_{sp_name}"
        row[f"m_{sp_name}"] = float(diag[key]) if key in diag else None
    for key, col in sd.GOLD_LA_MAP:
        row[col] = float(diag[key]) if key in diag else None
    for key, col in sd.MASTER_ACTIVITY_MAP:
        row[col] = float(acts[key]) if key in acts else None
    for p in PHASES:
        row[f"SI_{PHASE_SAFE[p]}"] = float(diag[f"SI_{p}"]) if f"SI_{p}" in diag else None
    return row


def inventory_row(state, *, capacity: float, geom, shell_index: int,
                  mw: dict[str, float], molar_vol: dict[str, float],
                  particle_id: str, series: str, class_name: str,
                  population_count: float, step_index: int, time_s: float,
                  dt_s: float | None, day: float, scope: str,
                  R0_um: float, R_boundary_um: float) -> dict[str, Any]:
    B = "per_particle" if scope == "shell" else "per_vessel"
    amount_basis = float(capacity)
    aq = np.asarray(state.amounts, dtype=float) * amount_basis
    pm = sd.phase_map(state)
    phase_mol = {p: amount_basis * float(pm.get(p, 0.0)) for p in PHASES}
    phase_mass = {p: phase_mol[p] * mw[p] for p in PHASES}
    solid_el = {e: 0.0 for e in STATE_ELEMENTS}
    for p in PHASES:
        for e, n in STOICH[p].items():
            solid_el[e] += phase_mol[p] * float(n)
    five_mass = sum(phase_mass[p] for p in FIVE_PHASES)
    solid_vol_cm3 = sum(phase_mol[p] * molar_vol[p] for p in FIVE_PHASES if p in molar_vol)
    row: dict[str, Any] = {
        "particle_id": particle_id, "series": series, "class_name": class_name,
        "population_count": float(population_count), "basis": B,
        "step_index": int(step_index), "time_s": float(time_s),
        "day": float(day), "segment_dt_s": None if dt_s is None else float(dt_s),
        "scope": scope, "shell_index": int(shell_index),
        "reference_water_kg": float(capacity),
        "water_kg": float(aq[CH_IDX["water"]]),
    }
    if scope == "shell":
        faces = geom.faces_m
        cvol_cm3 = float(geom.shell_volume_m3[shell_index]) * 1e6
        pore_cm3 = float(geom.shell_pore_volume_m3[shell_index]) * 1e6
        row.update({
            "R0_um": float(R0_um),
            "current_boundary_R_um": float(R_boundary_um),
            "faces_um_low": float(faces[shell_index]) * 1e6,
            "faces_um_high": float(faces[shell_index + 1]) * 1e6,
            "r_over_R_low": float(faces[shell_index] / geom.radius_m),
            "r_over_R_high": float(faces[shell_index + 1] / geom.radius_m),
            "original_material_r_low_um": float(faces[shell_index]) * 1e6,
            "original_material_r_high_um": float(faces[shell_index + 1]) * 1e6,
            "depth_below_current_surface_near_um": float(R_boundary_um - faces[shell_index + 1] * 1e6),
            "depth_below_current_surface_far_um": float(R_boundary_um - faces[shell_index] * 1e6),
            "shell_envelope_volume_cm3": cvol_cm3,
            "initial_pore_volume_cm3": pore_cm3,
            "solid_volume_cm3_five_phase": float(solid_vol_cm3),
            "solid_to_envelope_volume_ratio": float(solid_vol_cm3 / cvol_cm3) if cvol_cm3 > 0 else None,
        })
    else:
        row.update({
            "R0_um": None, "current_boundary_R_um": None,
            "faces_um_low": None, "faces_um_high": None,
            "r_over_R_low": None, "r_over_R_high": None,
            "original_material_r_low_um": None, "original_material_r_high_um": None,
            "depth_below_current_surface_near_um": None,
            "depth_below_current_surface_far_um": None,
            "shell_envelope_volume_cm3": None, "initial_pore_volume_cm3": None,
            "solid_volume_cm3_five_phase": float(solid_vol_cm3),
            "solid_to_envelope_volume_ratio": None,
        })
    for e in STATE_ELEMENTS:
        idx = CH_IDX[e]
        row[f"aq_{e}_mol"] = float(aq[idx])
        row[f"solid_{e}_mol"] = float(solid_el[e])
        row[f"total_{e}_mol"] = float(aq[idx] + solid_el[e])
    for p in PHASES:
        s = PHASE_SAFE[p]
        row[f"phase_{s}_mol"] = float(phase_mol[p])
        row[f"phase_{s}_mass_g"] = float(phase_mass[p])
    for p in FIVE_PHASES:
        s = PHASE_SAFE[p]
        row[f"mass_frac_{s}"] = (float(phase_mass[p] / five_mass) if five_mass > 0 else None)
        row[f"solid_volume_cm3_{s}"] = (float(phase_mol[p] * molar_vol[p]) if p in molar_vol else None)
    row["five_phase_mass_g"] = float(five_mass)
    return row


def timeline_row(*, particle_id: str, series: str, class_name: str,
                 population_count: float, step_index: int, time_s: float,
                 dt_s: float | None, day: float, geom_info: dict[str, Any],
                 shell_rows: list[dict[str, Any]], bulk_row: dict[str, Any],
                 extracted: dict[str, Any], strategy: str | None) -> dict[str, Any]:
    def pp(row: dict[str, Any], key: str) -> float:
        return float(row[key])
    row: dict[str, Any] = {
        "particle_id": particle_id, "series": series, "class_name": class_name,
        "population_count": float(population_count),
        "step_index": int(step_index), "time_s": float(time_s),
        "day": float(day), "segment_dt_s": None if dt_s is None else float(dt_s),
        "R0_um": float(geom_info["R_um"]),
        "current_boundary_R_um": float(geom_info["R_um"]),
        "accepted_strategy": strategy,
        "bulk_water_kg": float(bulk_row["reference_water_kg"]),
        "bulk_pH": bulk_row.get("pH"), "bulk_pe": bulk_row.get("pe"),
        "pore_water_kg_per_particle": float(sum(pp(r, "water_kg") for r in shell_rows)),
    }
    for key in ("aq_Cu_mol", "aq_Fe_mol", "aq_S_mol", "aq_Au_mol",
                "aq_N_mol", "aq_Acetate_mol"):
        row[f"pore_{key}"] = float(sum(pp(r, key) for r in shell_rows))
        row[f"bulk_{key}"] = float(bulk_row[key])
    for p in PHASES:
        s = PHASE_SAFE[p]
        row[f"phase_{s}_mol"] = float(sum(pp(r, f"phase_{s}_mol") for r in shell_rows))
        row[f"phase_{s}_mass_g"] = float(sum(pp(r, f"phase_{s}_mass_g") for r in shell_rows))
        row[f"bulk_phase_{s}_mol"] = float(bulk_row[f"phase_{s}_mol"])
    row["five_phase_mass_g"] = float(sum(pp(r, "five_phase_mass_g") for r in shell_rows))
    for p in FIVE_PHASES:
        s = PHASE_SAFE[p]
        row[f"mass_frac_{s}"] = (float(row[f"phase_{s}_mass_g"] / row["five_phase_mass_g"])
                                 if row["five_phase_mass_g"] > 0 else None)
    row["solid_volume_cm3_five_phase"] = float(sum(pp(r, "solid_volume_cm3_five_phase") for r in shell_rows))
    row["solid_equiv_radius_um"] = float(
        (3.0 * row["solid_volume_cm3_five_phase"] * 1e-6 / (4.0 * math.pi)) ** (1.0 / 3.0) * 1e6
    ) if row["solid_volume_cm3_five_phase"] > 0 else 0.0
    row.update(extracted["front"])
    return row


def build_times(series_cfg: dict[str, Any]) -> list[float]:
    end_day = int(series_cfg["end_day"])
    first = float(series_cfg["warmup_first_s"])
    second = float(series_cfg["warmup_second_s"])
    daily = float(series_cfg["daily_step_s"])
    if abs(first + second - daily) > 1e-6:
        raise ValueError("warmup_first_s + warmup_second_s must equal daily_step_s")
    times = [first] + [daily * d for d in range(1, end_day + 1)]
    if abs(times[-1] - end_day * DAY) > 1e-6:
        raise ValueError("daily_step_s must equal 86400 s for exact integer-day landings")
    return [float(t) for t in times]


# ---------------------------------------------------------------------------
# Moving-boundary helpers (live geometry)
# ---------------------------------------------------------------------------
def run_snapshot(model) -> dict[str, Any]:
    item = model.classes[0]
    return {
        "time_s": float(model.time_s),
        "aq": np.array([np.asarray(s.amounts, dtype=float) for s in item["states"]]),
        "ph": np.array([sd.phase_vec(s) for s in item["states"]]),
        "caps": np.array([float(c) for c in item["capacities"]]),
        "inventory": np.asarray(model.channel_inventory(), dtype=float),
        "bulk_water_kg": float(model.bulk_water_kg),
        "bulk_volume_m3": float(model.bulk_volume_m3),
        "morph_steps": int(model.morph_steps),
    }


def solid_volume_m3_per_shell(model) -> np.ndarray:
    item = model.classes[0]
    count = float(item["count"])
    caps = [float(c) for c in item["capacities"]]
    out = []
    for k, (state, cap) in enumerate(zip(item["states"], caps)):
        p_vec = sd.phase_vec(state)
        volume = float(np.dot(p_vec, model.mv_vector)) * cap
        inert = float(item["inert_shell_mol"][k]) / count if count > 0 else 0.0
        out.append(volume + inert * model.hematite_molar_volume_m3_per_mol)
    return np.asarray(out, dtype=float)


def live_geom_info(model, geom_info0: dict[str, Any]) -> dict[str, Any]:
    item = model.classes[0]
    geom = item["geometry"]
    live = dict(geom_info0)
    live["capacities"] = [float(c) for c in item["capacities"]]
    live["faces_m"] = [float(x) for x in geom.faces_m]
    live["shell_volume_m3"] = [float(x) for x in geom.shell_volume_m3]
    live["shell_volume_fraction"] = [float(x) for x in geom.shell_volume_fraction]
    live["R_um"] = float(geom.radius_m) * 1e6
    return live


def geometry_record(model, geom_info0: dict[str, Any]) -> dict[str, Any]:
    item = model.classes[0]
    geom = item["geometry"]
    count = float(item["count"])
    n = len(item["states"])
    caps = [float(c) for c in item["capacities"]]
    solid = solid_volume_m3_per_shell(model)
    phi_geom = [float(geom.shell_pore_volume_m3[k] / geom.shell_volume_m3[k])
                for k in range(n)]
    initial_particle_volume = float(sum(geom_info0["shell_volume_m3"]))
    inert = [float(x) / count if count > 0 else 0.0 for x in item["inert_shell_mol"]]
    return {
        "time_s": float(model.time_s),
        "day": float(model.time_s) / DAY,
        "accepted_steps": int(model.accepted_steps),
        "class_name": item["name"],
        "n_shells": int(n),
        "count": count,
        "capacities_kg_per_particle": caps,
        "faces_m": [float(x) for x in geom.faces_m],
        "faces_um": [float(x) * 1e6 for x in geom.faces_m],
        "outer_radius_um": float(geom.radius_m) * 1e6,
        "initial_outer_radius_um": float(geom_info0["R_um"]),
        "radius_growth_um": float(geom.radius_m) * 1e6 - float(geom_info0["R_um"]),
        "shell_volume_m3": [float(x) for x in geom.shell_volume_m3],
        "shell_pore_volume_m3": [float(x) for x in geom.shell_pore_volume_m3],
        "shell_hem_mol_per_particle_initial": [
            float(x) for x in geom_info0["shell_hem_mol_per_particle"]],
        "solid_volume_m3_eight_phase_incl_inert": [float(x) for x in solid],
        "porosity_geometric": phi_geom,
        "kernel_porosity_effective": [float(x) for x in item["kernel_porosity"]],
        "particle_volume_m3": float(geom.particle_volume_m3),
        "particle_solid_volume_m3": float(geom.particle_solid_volume_m3),
        "solid_volume_fraction": float(geom.solid_volume_fraction),
        "pore_volume_m3": float(geom.pore_volume_m3),
        "initial_particle_volume_m3": initial_particle_volume,
        "envelope_to_initial_ratio": float(geom.particle_volume_m3 / initial_particle_volume),
        "solid_to_initial_envelope_ratio": float(
            geom.particle_solid_volume_m3 / initial_particle_volume),
        "kernel_diffusion_m2_s": float(item["kernel_diffusion"]),
        "bulk_water_kg": float(model.bulk_water_kg),
        "bulk_volume_m3": float(model.bulk_volume_m3),
        "total_pore_water_kg": float(model.total_pore_water_kg),
        "inert_shell_mol_per_particle": inert,
    }


def closure_metrics(delta_pp: np.ndarray, water_residual_pp: float | None = None
                    ) -> dict[str, float]:
    """Per-particle 15-channel inventory residual summary (see TASK_LEDGER 1.1).

    ``delta_pp`` is the per-particle change of ``channel_inventory()`` across
    the accepted step (transport + reaction + morph).  The element residual is
    max |delta| over the 12 element channels Na..Au, H, O, N (13) and Acetate
    (14); ``max_legacy_element_mol_per_particle`` keeps the stage-09 10-channel
    max for comparability.  The water solvent channel is not reaction-invariant
    (H2O participates in the stoichiometry), so its conservation residual is
    the inventory change minus the chemistry step's water change ledger; H and
    O channels are checked raw and cover the atom balance of the chemistry.
    """
    delta = np.asarray(delta_pp, dtype=float)
    if delta.shape[0] != N_CHANNELS_LOCAL:
        raise RuntimeError(
            f"closure_metrics expects {N_CHANNELS_LOCAL} channels, got {delta.shape[0]}")
    water = float(delta[WATER_IDX]) if water_residual_pp is None else float(water_residual_pp)
    per_element = {ch: float(delta[CH_IDX[ch]]) for ch in STATE_ELEMENTS}
    legacy_max = float(max(abs(float(delta[i])) for i in LEGACY_ELEMENT_IDX))
    extra_max = float(max(abs(float(delta[N_IDX])), abs(float(delta[ACETATE_IDX]))))
    return {
        "max_element_mol_per_particle": float(
            max(abs(v) for v in per_element.values())),
        "max_legacy_element_mol_per_particle": legacy_max,
        "max_extra_element_mol_per_particle": extra_max,
        "n_mol_per_particle": float(delta[N_IDX]),
        "acetate_mol_per_particle": float(delta[ACETATE_IDX]),
        "element_residual_mol_per_particle": per_element,
        "charge_net_eq_per_particle": float(
            delta[CHARGE_POS_IDX] - delta[CHARGE_NEG_IDX]),
        "max_split_charge_eq_per_particle": float(
            max(abs(float(delta[CHARGE_POS_IDX])),
                abs(float(delta[CHARGE_NEG_IDX])))),
        "water_kg_per_particle": water,
    }


def closure_passed(metrics: dict[str, float], tol: float) -> bool:
    return bool(
        metrics["max_element_mol_per_particle"] <= tol
        and metrics["max_extra_element_mol_per_particle"] <= tol
        and abs(metrics["charge_net_eq_per_particle"]) <= tol
        and abs(metrics["max_split_charge_eq_per_particle"]) <= tol
        and abs(metrics["water_kg_per_particle"]) <= tol)


def moving_face_flux_rows(model, before: dict[str, Any], step_index: int,
                          time_s: float, dt_s: float, case: str, series: str,
                          rec: dict[str, Any], geom_info: dict[str, Any]
                          ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Face fluxes for a step whose shell capacities may change (morph).

    Shell total content per particle is N_k = cap_k*(aq_k + phase_k @ P).
    Across one accepted step the two phases (transport+reaction, morph) give
    transport_shell = N_after + transfer - N_before, where transfer is the
    morph channel transfer from the shell to the bulk (positive outward); this
    reduces exactly to the stage-07 formula when caps and transfer are zero.
    """
    item = model.classes[0]
    if len(model.classes) != 1:
        raise RuntimeError("face ledger requires one representative grain class")
    count = float(item["count"])
    caps_now = np.asarray([float(c) for c in item["capacities"]], dtype=float)
    caps_before = np.asarray(before["caps"], dtype=float)
    aq_after = np.array([np.asarray(s.amounts, dtype=float) for s in item["states"]])
    ph_after = np.array([sd.phase_vec(s) for s in item["states"]])
    aq_before = np.asarray(before["aq"], dtype=float)
    ph_before = np.asarray(before["ph"], dtype=float)
    n_tot_after = caps_now[:, None] * (aq_after + ph_after @ P_MATRIX)
    n_tot_before = caps_before[:, None] * (aq_before + ph_before @ P_MATRIX)
    mb_event = rec.get("moving_boundary") or {}
    mb_classes = mb_event.get("classes") or []
    if mb_classes:
        transfer = np.asarray(
            mb_classes[0]["transfer_mol_per_particle_by_shell"], dtype=float)
    else:
        transfer = np.zeros_like(n_tot_after)
    transport_shell = n_tot_after - n_tot_before + transfer
    n_shells = len(caps_now)
    cum = np.zeros((n_shells + 1, N_CHANNELS_LOCAL), dtype=float)
    running = np.zeros(N_CHANNELS_LOCAL, dtype=float)
    for k in range(n_shells):
        running = running + transport_shell[k]
        cum[k + 1] = running
    faces = np.asarray(geom_info["faces_m"], dtype=float)
    areas = 4.0 * math.pi * faces ** 2
    t_start = float(time_s) - float(dt_s)
    rows: list[dict[str, Any]] = []
    for m in range(n_shells + 1):
        for c_idx, ch in enumerate(CHANNELS):
            inward_pp = float(cum[m, c_idx])
            inward_pop = count * inward_pp
            flux = (inward_pop / (areas[m] * dt_s)) if areas[m] > 0 else 0.0
            rows.append({
                "case": case, "series": series, "step_index": int(step_index),
                "time_s": float(time_s), "t_start_s": t_start, "dt_s": float(dt_s),
                "day": float(time_s) / 86400.0,
                "class_name": item["name"],
                "face_index": int(m), "face_radius_um": float(faces[m] * 1e6),
                "face_area_m2": float(areas[m]),
                "channel": ch,
                "inward_mol_per_particle_interval": inward_pp,
                "inward_mol_population_interval": float(inward_pop),
                "inward_flux_mol_per_m2_per_s": float(flux),
                "sign_convention": "inward_positive_toward_particle_centre",
                "transport_definition": (
                    "caps_after*(aq+phase@P) + morph_transfer - caps_before*(aq+phase@P)"),
                "water_flux_note": ("water channel includes aqueous reaction water change and "
                                    "morph pore-water transfer; not used for elemental "
                                    "conservation checks") if ch == "water" else "",
            })
    bulk_change = np.asarray(
        rec.get("bulk_transport_change_mol", [0.0] * N_CHANNELS_LOCAL), dtype=float)
    outer_inward_pop = count * cum[n_shells]
    face_outer_vs_bulk = float(max(
        abs(outer_inward_pop[i] + bulk_change[i]) for i in ACTIVE_IDX))
    audit = rec.get("transport_audit") or {}
    per_class = audit.get("per_class") or []
    if per_class:
        arr = np.asarray(per_class[0]["outer_flux_to_bath_mol"], dtype=float)
        active_names = audit.get("active_names", [])
        our_active = np.array([count * cum[n_shells, CH_IDX[e]] for e in active_names])
        face_outer_vs_audit = float(np.max(np.abs(our_active + arr))) if arr.size else None
    else:
        face_outer_vs_audit = None
    consistency = {
        "face_outer_vs_bulk_max_abs_mol": face_outer_vs_bulk,
        "face_outer_vs_audit_max_abs_mol": face_outer_vs_audit,
    }
    return rows, consistency



def morph_ledger_rows(event: dict[str, Any], *, particle_id: str, series: str,
                      step_index: int, time_s: float, day: float, dt_s: float
                      ) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not event.get("applied"):
        return rows
    closure = event["closure"]
    for rec_c in event["classes"]:
        n = len(rec_c["caps_after"])
        transfer = rec_c["transfer_mol_per_particle_by_shell"]
        for k in range(n):
            row: dict[str, Any] = {
                "particle_id": particle_id, "series": series,
                "step_index": int(step_index), "time_s": float(time_s),
                "day": float(day), "dt_s": float(dt_s),
                "shell_index": int(k), "n_shells": int(n),
                "class_name": rec_c["name"],
                "class_changed": bool(rec_c["changed"]),
                "geometry_changed": bool(event["geometry_changed"]),
                "caps_before_kg": float(rec_c["caps_before"][k]),
                "caps_after_kg": float(rec_c["caps_after"][k]),
                "delta_cap_kg": float(rec_c["delta_cap_kg"][k]),
                "water_released_kg_pp": float(max(rec_c["delta_cap_kg"][k], 0.0)),
                "water_imbibed_kg_pp": float(max(-rec_c["delta_cap_kg"][k], 0.0)),
                "solid_volume_m3": float(rec_c["solid_volume_m3"][k]),
                "envelope_volume_before_m3": float(rec_c["envelope_volume_m3_before"][k]),
                "envelope_volume_m3": float(rec_c["envelope_volume_m3"][k]),
                "pore_volume_m3": float(rec_c["pore_volume_m3"][k]),
                "porosity_geometric": float(rec_c["porosity"][k]),
                "kernel_porosity_effective": float(rec_c["kernel_porosity"][k]),
                "faces_low_um": float(rec_c["faces_m"][k]) * 1e6,
                "faces_high_um": float(rec_c["faces_m"][k + 1]) * 1e6,
                "outer_radius_um": float(rec_c["outer_radius_um"]),
                "solid_to_initial_envelope_ratio": float(rec_c["solid_to_initial_envelope_ratio"]),
                "envelope_to_initial_ratio": float(rec_c["envelope_to_initial_ratio"]),
                "solid_volume_fraction_overall": float(rec_c["solid_volume_fraction_overall"]),
                "diffusion_m2_s": float(rec_c["diffusion_m2_s"]),
                "bulk_water_kg_before": float(event["bulk_water_kg_before"]),
                "bulk_water_kg_after": float(event["bulk_water_kg_after"]),
                "bulk_volume_m3_before": float(event["bulk_volume_m3_before"]),
                "bulk_volume_m3_after": float(event["bulk_volume_m3_after"]),
                "bulk_water_transfer_kg": float(event["bulk_water_transfer_kg"]),
                "class_water_released_kg_pp": float(rec_c["water_released_kg_per_particle"]),
                "class_water_imbibed_kg_pp": float(rec_c["water_imbibed_kg_per_particle"]),
                "closure_max_element_mol_pp": float(closure["max_element_mol_per_particle"]),
                "closure_max_extra_element_mol_pp": (
                    float(closure["max_extra_element_mol_per_particle"])
                    if "max_extra_element_mol_per_particle" in closure else None),
                "closure_n_mol_pp": (
                    float(closure["n_mol_per_particle"])
                    if "n_mol_per_particle" in closure else None),
                "closure_acetate_mol_pp": (
                    float(closure["acetate_mol_per_particle"])
                    if "acetate_mol_per_particle" in closure else None),
                "closure_charge_net_eq_pp": float(closure["charge_net_eq_per_particle"]),
                "closure_max_split_charge_eq_pp": float(closure["max_split_charge_eq_per_particle"]),
                "closure_water_kg_pp": float(closure["water_kg_per_particle"]),
                "closure_passed": bool(closure["passed"]),
            }
            for ci, ch in enumerate(CHANNELS):
                unit = ("kg" if ch == "water"
                        else ("eq" if ch in ("charge_positive", "charge_negative") else "mol"))
                row[f"transfer_{ch}_{unit}_per_particle"] = float(transfer[k][ci])
            rows.append(row)
    return rows


def run_series(series: str, template: dict[str, Any], out_root: Path,
               work_root: Path, *, overwrite: bool,
               targets, on_begin, on_boundary, row_factory, rollback=None,
               chemistry_backend: str = "rm",
               rm_dll: str | None = None,
               rm_mode: str = "persistent",
               mpi=None,
               rm_threads: int = 1) -> dict[str, Any]:
    pcfg = template["particle"]
    ccfg = template["chemistry"]
    scfg = template["schedule"]
    num = s10n.effective_numerics(template)
    sol = s10n.solver_block(num, template.get("solver"))
    numerics_profile = (num.get("_provenance") or {}).get("profile")
    v3_enabled = s10n.is_advanced_profile(numerics_profile)
    v3_settings = s10n.v3_solver_settings(num) if v3_enabled else None
    mb_cfg = template.get("moving_boundary", {})
    rc_cfg = dict(template.get("rate_control") or {})
    rc_enabled = bool(rc_cfg.get("enabled", False))
    v6_stepcons = numerics_profile == "v6_stepcons"
    if not v6_stepcons or chemistry_backend != "rm" or rm_threads != 1 or mpi is not None:
        raise ValueError("v7 requires v6_stepcons, serial PhreeqcRM, one chemistry thread")
    if rc_enabled:
        rc_schema = rc_cfg.get("schema_version")
        if str(rc_schema) != s10rc3.SCHEMA_VERSION:
            raise ValueError(
                "rate_control.schema_version must be "
                f"{s10rc3.SCHEMA_VERSION!r} for the Stage B runtime; got "
                f"{rc_schema!r} (legacy Stage A v2 rate_control is not accepted)")
        vessel_class = s10rc3.Stage10RateControlledVesselV3
        if v6_stepcons:
            vessel_class = s10sc3.Stage10StepConsRateControlledVesselV6V3
    else:
        vessel_class = s10.Stage10MovingBoundaryVessel
        if v6_stepcons:
            vessel_class = s10sc6.Stage10StepConsVesselV6
    rc_kwargs: dict[str, Any] = (
        {"rate_control": dict(rc_cfg)} if rc_enabled else {})
    ps_cfg = dict(template.get("phase_selection") or {})
    ps_enabled = bool(ps_cfg.get("enabled", False))
    pk_raw = template.get("phase_kinetics") or {}
    if not isinstance(pk_raw, dict):
        raise ValueError("phase_kinetics must be an object")
    pk_cfg = dict(pk_raw)
    if not isinstance(pk_cfg.get("enabled", False), bool):
        raise ValueError("invalid phase_kinetics.enabled")
    pk_enabled = bool(pk_cfg.get("enabled", False))
    pk_parsed = None
    if pk_enabled:
        if ps_enabled:
            raise ValueError(
                "phase_kinetics and phase_selection cannot both be enabled")
        pk_parsed = s10pk.parse_phase_kinetics(pk_cfg)
        if (int(pcfg["n_shells"]) < 2 and any(
                rule["shell_scope"] != "all" for rule in pk_parsed["rules"])):
            raise ValueError(
                "phase_kinetics shell_scope != 'all' requires n_shells >= 2")
    pk_kwargs: dict[str, Any] = (
        {"phase_kinetics": dict(pk_cfg)} if pk_enabled else {})
    bg_raw = template.get("bath_gold")
    bg_enabled = False
    bg_cfg: dict[str, Any] = {}
    bg_parsed = None
    if bg_raw is not None:
        if not isinstance(bg_raw, dict):
            raise ValueError("bath_gold must be an object")
        bg_cfg = dict(bg_raw)
        if type(bg_cfg.get("enabled", False)) is not bool:
            raise ValueError("invalid bath_gold.enabled")
        bg_enabled = bool(bg_cfg.get("enabled", False))
        if bg_enabled:
            bg_parsed = s10bgr.parse_bath_gold_any(bg_cfg)
            if bool(ccfg.get("bulk_phases", False)):
                raise ValueError("bath_gold requires bulk_phases=false")
        elif set(bg_cfg) != {"enabled"}:
            raise ValueError(
                "disabled bath_gold block accepts only enabled=false")
    bg_kwargs: dict[str, Any] = (
        {"bath_gold": dict(bg_cfg)} if bg_enabled else {})
    closure_tol = float(num["closure_tol_per_particle"])
    rel_cfg = dict(template.get("release") or {})
    rel_enabled = bool(rel_cfg.get("enabled", False))
    release_resid_tol = float(num["release_residual_tol_mol_batch"])
    rel_max_df = (float(rel_cfg["max_release_fraction_increment"])
                  if rel_cfg.get("max_release_fraction_increment") is not None else None)
    out_dir = out_root / series
    if out_dir.exists() and not overwrite:
        raise SystemExit(f"output dir exists (use --overwrite or new dir): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = work_root / f"moving_boundary_{series}"
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    started = _dt.datetime.now(_dt.timezone.utc)
    t_wall0 = time.time()
    particle_id = str(pcfg["representative_grain_id_template"]).format(
        series=series, sieve=pcfg["sieve"])
    release_model_fn = None
    if rel_enabled:
        if ccfg["taa_scenario"] != "none":
            raise ValueError("release block requires chemistry.taa_scenario == 'none'")
        release_model_fn, release_metadata = s10rel.build_release_law(
            rel_cfg,
            taa_scenario=ccfg["taa_scenario"],
            release_resid_tol=release_resid_tol,
            max_release_fraction_increment=rel_max_df)
    else:
        release_metadata = {
            "type": "static_initial_sulfur_availability_scenario",
            "taa_scenario": ccfg["taa_scenario"],
            "synthetic": True,
            "note": ("All TAA sulfur is placed in the aqueous subsystem at t=0; no time-dependent "
                     "hydrolysis kinetics are assumed." if ccfg["taa_scenario"] == "fast_initial_all"
                     else "Scenario initial sulfur fraction from configured taa_scenario; no kinetic law."),
        }
    heating_scenario = {
        "name": "instantaneous_isothermal_at_clock_zero",
        "T_C": float(ccfg["temperature_C"]),
        "pressure_approx_bar": float(ccfg["pressure_bar"]),
        "heating_history_measured": False,
        "status": "scenario_assumption_missing_measured_heating_history",
    }
    model = chem = None
    try:
        os.chdir(work_dir)
        build_kwargs = dict(
            taa_scenario=ccfg["taa_scenario"],
            bulk_phases=bool(ccfg.get("bulk_phases", False)),
            split_outer_radius_um=None,
            diffusivity_factor=float(ccfg["diffusivity_factor"]),
            release_model=release_model_fn,
            release_metadata=release_metadata,
            n_shells=int(pcfg["n_shells"]),
            mesh_power=float(pcfg["mesh_power"]),
            porosity=float(pcfg["porosity"]),
            density=float(pcfg["density_kg_L"]),
            sieve=str(pcfg["sieve"]),
            extended=True,
            pH_charge_mode=bool(ccfg.get("pH_charge_mode", True)),
            vessel_class=vessel_class,
            **rc_kwargs,
            **pk_kwargs,
            **bg_kwargs,
            moving_boundary=bool(mb_cfg.get("enabled", True)),
            porosity_min=float(mb_cfg.get("porosity_min", 0.01)),
            porosity_diffusivity_exponent=float(
                mb_cfg.get("porosity_diffusivity_exponent", 0.0)),
            closure_tol_per_particle=closure_tol,
            cap_noise_rtol=float(num["cap_noise_rtol"]),
            max_iter=int(sol["max_iter"]),
            tol=float(sol["tol"]),
            numerics=num,
            chemistry_backend=chemistry_backend,
            rm_dll=rm_dll,
            rm_mode=rm_mode,
            mpi=mpi,
            rm_threads=int(rm_threads),
        )
        if "interfacial_transfer_m_per_s" in ccfg:
            build_kwargs["interfacial_transfer_m_per_s"] = float(ccfg["interfacial_transfer_m_per_s"])
        track_remaining = ("single_grain" in template or
                           template.get("inventory_ledger") == "remaining_taa_v1")
        if track_remaining:
            build_kwargs["remaining_taa_v1"] = True
        if "single_grain" in template:
            from .. import single_grain
            build_kwargs["one_grain_template"] = template
        if "initial_equilibrium" in template:
            build_kwargs["initial_equilibrium"] = bool(
                template["initial_equilibrium"])
        if ps_enabled:
            model, chem, paths = s10ps2.build_phase_selective_model(
                series, phase_selection=ps_cfg, **build_kwargs)
        else:
            model, chem, paths = s10.build_stage10_model(series, **build_kwargs)
        if model.interfacial_transfer_m_per_s != ccfg.get("interfacial_transfer_m_per_s"):
            raise RuntimeError("interfacial transfer was not propagated to the native model")
        model.eps_rel = float(sol["eps_rel"])
        if len(model.classes) != 1:
            raise RuntimeError("single-grain trajectory requires one sieve class")
        if not isinstance(model, s10.Stage10MovingBoundaryVessel):
            raise RuntimeError("runner requires a Stage10MovingBoundaryVessel")
        if len(np.asarray(model.channel_inventory(), dtype=float)) != N_CHANNELS_LOCAL:
            raise RuntimeError("model channel inventory is not on the 15-channel layout")
        geom_info0 = sd.initial_structures(model)
        geom_info0["porosity"] = float(pcfg["porosity"])
        initial_particle_volume = float(sum(geom_info0["shell_volume_m3"]))
        initial_R_um = float(geom_info0["R_um"])
        item0 = model.classes[0]
        mw = sd.formula_masses(model)
        count = float(item0["count"])
        m_water_kg_mol = float(model._m_water_kg_mol)
        molar_vol_5phase = dict(model.molar_volume_meta["molar_volumes_cm3_per_mol"])
        initial_geometry_record = geometry_record(model, geom_info0)
        loading_record = {}
        if "single_grain" in template:
            loading_record["single_grain"] = single_grain.provenance(model, template["single_grain"])

        events: list[dict[str, Any]] = []
        if v3_enabled:
            from . import solver as s10solver_v3
            s10solver_v3.install_v3_solver(
                model,
                box_step=float(sol["box_step"]),
                settings=v3_settings,
                trace_cb=lambda ev: events.append(copy.deepcopy(ev)),
            )
            # Seed t=0 so step 2 already has two accepted states for extrapolation.
            s10solver_v3.record_accepted_history(model)
            solver_version = s10solver_v3.SOLVER_VERSION_V3
            solver_impl = "stage10_solver_v3.install_v3_solver"
        model._n2_attempts = []

        shell_rows = row_factory("shell_rows")
        bulk_rows = row_factory("bulk_rows")
        fluid_rows = row_factory("fluid_rows")
        flux_rows = row_factory("flux_rows")
        timeline_rows = row_factory("timeline_rows")
        step_log = row_factory("step_log")
        rejection_rows = row_factory("rejection_rows")
        release_rows = row_factory("release_rows")
        release_step_rows = row_factory("release_step_rows")
        morphology_rows = row_factory("morphology_rows")
        closure_rows = row_factory("closure_rows")
        step_conservation_rows = row_factory("step_conservation_rows")
        step_conservation_region_rows = row_factory("step_conservation_region_rows")
        cumulative_global_audit_rows = row_factory("cumulative_global_audit_rows")
        step_conservation_rejected_rows = row_factory("step_conservation_rejected_rows")
        max_abs_face_bulk = 0.0
        max_abs_face_audit = 0.0
        max_release_resid = 0.0
        max_release_water_resid = 0.0
        current_front: dict[str, Any] = {}
        checkpoint_manifest: list[dict[str, Any]] = []
        profile_days = [int(d) for d in template.get("outputs", {}).get("profile_days", [])]
        checkpoint_days = {int(d) for d in scfg.get("checkpoint_days", [])}
        landmark_days = {int(d) for d in scfg.get("landmark_days", [])}
        step_index = 0

        def record_state(*, time_s: float, dt_s: float | None, day: float,
                         step_idx: int, strategy: str | None, rec: dict[str, Any] | None,
                         source_dt: float | None) -> None:
            nonlocal shell_rows, bulk_rows, fluid_rows, flux_rows, timeline_rows, current_front
            if loading_record:
                single_grain.check_conditions(model)
            item = model.classes[0]
            geom = item["geometry"]
            live = live_geom_info(model, geom_info0)
            live_R = float(live["R_um"])
            solid8 = solid_volume_m3_per_shell(model)
            extracted = sd.extract_step(
                model, geom_info=live, mw=mw, case=particle_id,
                series=series, step_index=step_idx, time_s=time_s,
                segment_dt_s=dt_s)
            current_front = dict(extracted["front"])
            row_bulk = inventory_row(
                model.bulk, capacity=float(model.bulk_water_kg), geom=geom,
                shell_index=-1, mw=mw, molar_vol=molar_vol_5phase,
                particle_id=particle_id, series=series, class_name=geom_info0["class_name"],
                population_count=count, step_index=step_idx, time_s=time_s,
                dt_s=dt_s, day=day, scope="bulk", R0_um=initial_R_um,
                R_boundary_um=live_R)
            bulk_rows.append(row_bulk)
            fluid_rows.append(state_diagnostics_row(
                model.bulk, particle_id=particle_id, scope="bulk", shell_index=-1,
                step_index=step_idx, time_s=time_s, dt_s=dt_s, day=day,
                series=series, class_name=geom_info0["class_name"],
                population_count=count))
            shell_rows_step = []
            for k, (state, cap) in enumerate(zip(item["states"], item["capacities"])):
                row = inventory_row(
                    state, capacity=float(cap), geom=geom, shell_index=k,
                    mw=mw, molar_vol=molar_vol_5phase, particle_id=particle_id,
                    series=series, class_name=geom_info0["class_name"],
                    population_count=count, step_index=step_idx, time_s=time_s,
                    dt_s=dt_s, day=day, scope="shell", R0_um=initial_R_um,
                    R_boundary_um=live_R)
                row["solid_volume_cm3_eight_phase"] = float(solid8[k]) * 1e6
                row["porosity_live"] = float(
                    geom.shell_pore_volume_m3[k] / geom.shell_volume_m3[k])
                row["kernel_porosity_effective"] = float(item["kernel_porosity"][k])
                row["solid_to_envelope_volume_ratio_eight_phase"] = float(
                    solid8[k] / geom.shell_volume_m3[k])
                shell_rows_step.append(row)
                shell_rows.append(row)
                fluid_rows.append(state_diagnostics_row(
                    state, particle_id=particle_id, scope="shell", shell_index=k,
                    step_index=step_idx, time_s=time_s, dt_s=dt_s, day=day,
                    series=series, class_name=geom_info0["class_name"],
                    population_count=count))
            tr = timeline_row(
                particle_id=particle_id, series=series,
                class_name=geom_info0["class_name"], population_count=count,
                step_index=step_idx, time_s=time_s, dt_s=dt_s, day=day,
                geom_info=live, shell_rows=shell_rows_step,
                bulk_row=row_bulk, extracted=extracted, strategy=strategy)
            tr["R0_um"] = initial_R_um
            tr["current_boundary_R_um"] = live_R
            tr["outer_radius_um"] = live_R
            tr["radius_growth_um"] = live_R - initial_R_um
            tr["solid_volume_cm3_eight_phase"] = float(np.sum(solid8)) * 1e6
            tr["envelope_volume_cm3_per_particle"] = float(geom.particle_volume_m3) * 1e6
            tr["pore_volume_cm3_per_particle"] = float(geom.pore_volume_m3) * 1e6
            tr["mean_porosity"] = float(geom.pore_volume_m3 / geom.particle_volume_m3)
            tr["solid_to_envelope_volume_ratio_eight_phase"] = float(
                np.sum(solid8) / geom.particle_volume_m3)
            tr["solid_to_initial_envelope_ratio"] = float(
                geom.particle_solid_volume_m3 / initial_particle_volume)
            tr["envelope_to_initial_ratio"] = float(
                geom.particle_volume_m3 / initial_particle_volume)
            tr["min_kernel_porosity"] = float(min(item["kernel_porosity"]))
            tr["max_kernel_porosity"] = float(max(item["kernel_porosity"]))
            tr["kernel_diffusion_m2_s"] = float(item["kernel_diffusion"])
            tr["bulk_volume_m3"] = float(model.bulk_volume_m3)
            tr["morph_steps"] = int(model.morph_steps)
            tr["morph_changed_steps"] = int(model.morph_changed_steps)
            timeline_rows.append(tr)
            _nominal = float(getattr(model, "taa_nominal_total_mol", 0.0))
            _dynamic = float(getattr(model, "_released_mol", 0.0))
            _total_rel = float(getattr(model, "taa_initial_released_mol", 0.0)) + _dynamic
            _src_net = getattr(model, "source_net_mol", {})
            release_rows.append({
                "particle_id": particle_id, "series": series,
                "step_index": int(step_idx), "time_s": float(time_s), "day": float(day),
                "taa_nominal_total_mol": _nominal,
                "taa_initial_released_mol": float(getattr(model, "taa_initial_released_mol", 0.0)),
                "external_unreleased_taa_mol": (
                    model.remaining_taa() if track_remaining else
                    float(getattr(model, "taa_total_releasable_mol", 0.0))),
                "chemical_water_change_kg": float(getattr(model, "chemical_water_change_kg", 0.0)),
                "source_log_len": len(getattr(model, "source_log", [])),
                "taa_dynamic_released_mol": _dynamic,
                "taa_total_released_mol": _total_rel,
                "taa_remaining_mol": model.remaining_taa() if track_remaining else _nominal - _total_rel,
                "taa_released_fraction_of_nominal": ((_total_rel / _nominal) if _nominal > 0 else None),
                "source_net_S_mol": float(_src_net.get("S", 0.0)),
                "source_net_N_mol": float(_src_net.get("N", 0.0)),
                "source_net_Acetate_mol": float(_src_net.get("Acetate", 0.0)),
                "source_net_H_mol": float(_src_net.get("H", 0.0)),
                "source_net_O_mol": float(_src_net.get("O", 0.0)),
                "source_net_water_kg": float(_src_net.get("water_kg", 0.0)),
            })

        def save_ckpt(label: str, day: int | None = None) -> None:
            ck = model.checkpoint()
            name = f"ckpt_day{day:03d}.json" if day is not None else f"{label}.json"
            path = ckpt_dir / name
            write_json(path, ck)
            checkpoint_manifest.append({
                "label": label, "day": day, "file": name,
                "time_s": float(model.time_s),
                "sha256": sha256_file(path), "bytes": path.stat().st_size,
                "checkpoint_sha256": hashlib.sha256(json.dumps(
                    json.loads(path.read_text(encoding="utf-8")),
                    sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest(),
            })

        record_state(time_s=0.0, dt_s=None, day=0.0, step_idx=0,
                     strategy=None, rec=None, source_dt=None)
        write_json(ckpt_dir / "ckpt_day000.json", model.checkpoint())
        checkpoint_manifest.append({
            "label": "initial", "day": 0, "file": "ckpt_day000.json",
            "time_s": 0.0, "sha256": sha256_file(ckpt_dir / "ckpt_day000.json"),
            "bytes": (ckpt_dir / "ckpt_day000.json").stat().st_size,
        })

        def persist() -> None:
            write_csv(out_dir / "particle_trajectory.csv", shell_rows)
            write_csv(out_dir / "bulk_trajectory.csv", bulk_rows)
            write_csv(out_dir / "fluid_state.csv", fluid_rows)
            write_csv(out_dir / "particle_timeline.csv", timeline_rows)
            write_csv(out_dir / "face_fluxes.csv", flux_rows)
            write_csv(out_dir / "step_log.csv", step_log)
            write_csv(out_dir / "release_ledger.csv", release_rows)
            if rel_enabled:
                write_csv(out_dir / "release_steps.csv", release_step_rows)
            write_csv(out_dir / "morph_ledger.csv", morphology_rows)
            write_csv(out_dir / "closure_per_particle.csv", closure_rows)
            if rejection_rows:
                write_csv(out_dir / "rejections.csv", rejection_rows)
            if v6_stepcons:
                write_csv(out_dir / "step_conservation_v6.csv",
                          step_conservation_rows)
                write_csv(out_dir / "step_conservation_regions_v6.csv",
                          step_conservation_region_rows)
                write_csv(out_dir / "cumulative_global_audit_v6.csv",
                          cumulative_global_audit_rows)
                write_csv(out_dir / "step_conservation_rejected_v6.csv",
                          step_conservation_rejected_rows)

        if v3_enabled:
            _max_dt_v3 = float(max(float(scfg["warmup_first_s"]),
                                   float(scfg["daily_step_s"])))
            _dt_cap_s = float(v3_settings.get("dt_max_s", 0.0) or 0.0)
            if _dt_cap_s > 0.0:
                _max_dt_v3 = min(_max_dt_v3, _dt_cap_s)
            _init_dt_v3 = min(float(scfg["warmup_first_s"]), _max_dt_v3)
        else:
            _max_dt_v3 = None
            _init_dt_v3 = None
        dt_ctrl: dict[str, Any] = {
            "enabled": bool(v3_enabled),
            "policy": "v3_memory_proportional_v2" if v3_enabled else None,
            "initial_dt_s": _init_dt_v3,
            "max_dt_s": _max_dt_v3,
            "dt_max_s_cap": (
                float(v3_settings.get("dt_max_s", 0.0) or 0.0)
                if v3_enabled else None),
            "next_dt_s": _init_dt_v3,
            "consecutive_rejects": 0,
            "precomputed_reuse_count": 0,
            "last_rejected_dt_s": None,
            "reject_cooldown_remaining": 0,
            "entries": [],
        }

        def advance_interval(target_dt: float, *, interval_start: float,
                             depth: int = 0, max_depth: int = 8) -> bool:
            nonlocal step_index, max_abs_face_bulk, max_abs_face_audit, max_release_resid, max_release_water_resid
            if rel_enabled and rel_max_df is not None:
                _t0 = float(model.time_s)
                _df_int = float(model.release_fraction(_t0 + float(target_dt))
                               - model.release_fraction(_t0))
                if _df_int > rel_max_df + 1e-6:
                    _k = int(math.ceil(_df_int / rel_max_df - 1e-6))
                    for _j in range(_k):
                        if not advance_interval(float(target_dt) / _k,
                                                interval_start=float(model.time_s),
                                                depth=depth, max_depth=max_depth):
                            return False
                    return True
            before = run_snapshot(model)
            full_snap = model.snapshot()
            inv_before = np.asarray(before["inventory"], dtype=float)
            h_before = sd.checkpoint_hash(model)
            events.clear()
            model._n2_attempts = []
            release_dn = 0.0
            release_resid = 0.0
            release_water_resid = 0.0
            t_start = float(model.time_s)
            tw = time.time()
            try:
                if rel_enabled:
                    release_dn = float(model.advance_release_to(t_start + float(target_dt)))
                    inv_mid = np.asarray(model.channel_inventory(), dtype=float)
                    src = np.zeros(N_CHANNELS_LOCAL, dtype=float)
                    src[CH_IDX["S"]] = release_dn
                    src[N_IDX] = release_dn
                    src[ACETATE_IDX] = release_dn
                    src[CH_IDX["H"]] = 2.0 * release_dn
                    src[CH_IDX["O"]] = -2.0 * release_dn
                    src[WATER_IDX] = -2.0 * m_water_kg_mol * release_dn
                    _rel_delta = inv_mid - inv_before - src
                    release_resid = float(np.max(np.abs(np.delete(_rel_delta, WATER_IDX))))
                    release_water_resid = float(abs(_rel_delta[WATER_IDX]))
                else:
                    inv_mid = inv_before
                rec = model.step(float(target_dt))
                wall = time.time() - tw
                if not rec.get("accepted"):
                    raise StepRejected("model.step returned accepted=False")
                attempts = copy.deepcopy(getattr(model, "_n2_attempts", []))
                ok_attempt = next((a for a in reversed(attempts) if a.get("ok")), None)
                strategy = (f"{ok_attempt['context']}/{ok_attempt['mode']}/{ok_attempt['strategy']}"
                            if ok_attempt else "unknown")
                reused_precomputed = bool(
                    ok_attempt and (ok_attempt.get("reused")
                                    or "reused" in str(ok_attempt.get("strategy", ""))))
                step_index += 1
                t_end = float(rec["time_s"])
                dt_accepted = float(rec.get("dt_s", target_dt))
                day = t_end / DAY
                mb_event = rec.get("moving_boundary") or {}
                if v3_enabled:
                    it_count = int(rec.get("coupled_iterations", -1))
                    cooldown_before = int(dt_ctrl.get(
                        "reject_cooldown_remaining", 0))
                    last_rej = dt_ctrl.get("last_rejected_dt_s")
                    next_dt, factor, ceiling_applied = (
                        s10solver_v3.propose_next_dt(
                            dt_accepted, it_count,
                            max_dt=float(dt_ctrl["max_dt_s"]),
                            growth_factor=float(
                                v3_settings["dt_growth_factor"]),
                            iter_threshold=int(
                                v3_settings["dt_growth_iter_threshold"]),
                            last_rejected_dt=last_rej,
                            cooldown_steps=cooldown_before,
                            reject_ceiling_factor=float(
                                v3_settings["dt_reject_ceiling_factor"]),
                        ))
                    if cooldown_before > 0:
                        dt_ctrl["reject_cooldown_remaining"] = int(
                            cooldown_before - 1)
                    else:
                        dt_ctrl["reject_cooldown_remaining"] = 0
                    dt_ctrl["next_dt_s"] = float(next_dt)
                    dt_ctrl["consecutive_rejects"] = 0
                    if reused_precomputed:
                        dt_ctrl["precomputed_reuse_count"] += 1
                    dt_ctrl["entries"].append({
                        "event": "accept", "time_s": float(t_end),
                        "dt_s": float(dt_accepted),
                        "iterations": int(it_count),
                        "growth_factor_applied": float(factor),
                        "reject_ceiling_applied": bool(ceiling_applied),
                        "last_rejected_dt_s": (
                            None if last_rej is None else float(last_rej)),
                        "reject_cooldown_remaining_before": cooldown_before,
                        "next_dt_s": float(next_dt),
                        "reused_precomputed": bool(reused_precomputed),
                        "strategy": strategy,
                    })
                    s10solver_v3.record_accepted_history(model, dt_accepted)
                log_dt = dt_accepted if v3_enabled else target_dt
                record_state(time_s=t_end, dt_s=log_dt, day=day, step_idx=step_index,
                             strategy=strategy, rec=rec, source_dt=log_dt)
                live = live_geom_info(model, geom_info0)
                f_rows, consistency = moving_face_flux_rows(
                    model, before, step_index, t_end, log_dt, particle_id,
                    series, rec, live)
                flux_rows.extend(f_rows)
                max_abs_face_bulk = max(max_abs_face_bulk,
                                        consistency["face_outer_vs_bulk_max_abs_mol"])
                if consistency["face_outer_vs_audit_max_abs_mol"] is not None:
                    max_abs_face_audit = max(max_abs_face_audit,
                                             consistency["face_outer_vs_audit_max_abs_mol"])
                # per-particle closure (full step and morph only)
                inv_now = np.asarray(model.channel_inventory(), dtype=float)
                delta_pp = (inv_now - inv_mid) / count
                chem_water_step = float(rec.get("chemical_water_change_step_kg", 0.0))
                water_residual_pp = float(delta_pp[WATER_IDX] - chem_water_step / count)
                step_metrics = closure_metrics(delta_pp, water_residual_pp)
                step_ok = closure_passed(step_metrics, closure_tol)
                max_release_resid = max(max_release_resid, release_resid)
                max_release_water_resid = max(max_release_water_resid, release_water_resid)
                release_ok = bool((not rel_enabled) or (release_resid <= release_resid_tol))
                morph_cl = mb_event.get("closure") or {}
                morph_metrics = {
                    "max_element_mol_per_particle": morph_cl.get("max_element_mol_per_particle"),
                    "max_extra_element_mol_per_particle": morph_cl.get(
                        "max_extra_element_mol_per_particle"),
                    "n_mol_per_particle": morph_cl.get("n_mol_per_particle"),
                    "acetate_mol_per_particle": morph_cl.get("acetate_mol_per_particle"),
                    "charge_net_eq_per_particle": morph_cl.get("charge_net_eq_per_particle"),
                    "max_split_charge_eq_per_particle": morph_cl.get("max_split_charge_eq_per_particle"),
                    "water_kg_per_particle": morph_cl.get("water_kg_per_particle"),
                }
                morph_ok = bool(morph_cl.get("passed", False)) if mb_event.get("applied") else True
                crow: dict[str, Any] = {
                    "particle_id": particle_id, "series": series,
                    "step_index": int(step_index), "time_s": float(t_end),
                    "day": float(day), "dt_s": float(dt_accepted),
                    "limit_per_particle": closure_tol,
                    "max_element_mol_per_particle": step_metrics["max_element_mol_per_particle"],
                    "max_legacy_element_mol_per_particle": step_metrics[
                        "max_legacy_element_mol_per_particle"],
                    "max_extra_element_mol_per_particle": step_metrics[
                        "max_extra_element_mol_per_particle"],
                    "n_mol_per_particle": step_metrics["n_mol_per_particle"],
                    "acetate_mol_per_particle": step_metrics["acetate_mol_per_particle"],
                    "charge_net_eq_per_particle": step_metrics["charge_net_eq_per_particle"],
                    "max_split_charge_eq_per_particle": step_metrics["max_split_charge_eq_per_particle"],
                    "water_kg_per_particle": step_metrics["water_kg_per_particle"],
                    "water_raw_change_kg_per_particle": float(delta_pp[WATER_IDX]),
                    "chemical_water_change_step_kg_vessel": chem_water_step,
                    "water_residual_definition": (
                        "(inventory_after - inventory_before - chemical_water_change_step_kg)"
                        " / particle_count; chemical water change is the solver's "
                        "reaction-water ledger (chemical_water_change_step_kg)"),
                    "step_closure_passed": bool(step_ok),
                    "morph_applied": bool(mb_event.get("applied")),
                    "morph_max_element_mol_per_particle": morph_metrics["max_element_mol_per_particle"],
                    "morph_max_extra_element_mol_per_particle": morph_metrics[
                        "max_extra_element_mol_per_particle"],
                    "morph_n_mol_per_particle": morph_metrics["n_mol_per_particle"],
                    "morph_acetate_mol_per_particle": morph_metrics["acetate_mol_per_particle"],
                    "morph_charge_net_eq_per_particle": morph_metrics["charge_net_eq_per_particle"],
                    "morph_max_split_charge_eq_per_particle": morph_metrics["max_split_charge_eq_per_particle"],
                    "morph_water_kg_per_particle": morph_metrics["water_kg_per_particle"],
                    "morph_closure_passed": bool(morph_ok),
                    "release_dn_mol_batch": float(release_dn),
                    "release_inventory_residual_mol_batch": float(release_resid),
                    "release_water_residual_kg_batch": float(release_water_resid),
                    "release_inventory_residual_limit_mol_batch": float(release_resid_tol),
                    "release_closure_passed": bool(release_ok),
                }
                for e in STATE_ELEMENTS:
                    crow[f"step_closure_{e}_mol_per_particle"] = float(
                        step_metrics["element_residual_mol_per_particle"][e])
                morph_per_ch = morph_cl.get("per_particle_by_channel") or {}
                for ci, ch in enumerate(CHANNELS):
                    if ch == "water":
                        crow["step_water_per_particle"] = water_residual_pp
                    else:
                        crow[f"step_{ch}_per_particle"] = float(delta_pp[ci])
                    crow[f"morph_{ch}_per_particle"] = (
                        float(morph_per_ch[ch]) if ch in morph_per_ch else None)
                closure_rows.append(crow)
                if rel_enabled:
                    _nom_live = float(getattr(model, "taa_nominal_total_mol", 0.0))
                    _tot_live = float(getattr(model, "taa_initial_released_mol", 0.0)
                                      + getattr(model, "_released_mol", 0.0))
                    release_step_rows.append({
                        "series": series, "step_index": int(step_index),
                        "t_start_s": float(t_start), "time_s": float(t_end),
                        "day": float(day), "dt_s": float(dt_accepted),
                        "substep_depth": int(depth),
                        "release_dn_mol_batch": float(release_dn),
                        "taa_dynamic_released_mol": float(getattr(model, "_released_mol", 0.0)),
                        "taa_total_released_mol": _tot_live,
                        "taa_remaining_mol": _nom_live - _tot_live,
                        "taa_released_fraction_of_nominal": (
                            (_tot_live / _nom_live) if _nom_live > 0 else None),
                        "release_inventory_residual_mol_batch": float(release_resid),
                        "release_water_residual_kg_batch": float(release_water_resid),
                        "release_closure_passed": bool(release_ok),
                        "source_log_len": len(getattr(model, "source_log", [])),
                    })
                morphology_rows.extend(morph_ledger_rows(
                    mb_event, particle_id=particle_id, series=series,
                    step_index=step_index, time_s=t_end, day=day,
                    dt_s=dt_accepted))
                audit = rec.get("transport_audit") or {}
                h_o = rec.get("h_o_ledger") or {}
                sc_report = rec.get("step_conservation_v6")
                cga_report = rec.get("cumulative_global_audit")
                if v6_stepcons:
                    if not isinstance(sc_report, dict) or not sc_report.get("passed", False):
                        raise RuntimeError(
                            "v6_stepcons accepted step missing passed "
                            "step_conservation_v6 report")
                    if not isinstance(cga_report, dict):
                        raise RuntimeError(
                            "v6_stepcons accepted step missing "
                            "cumulative_global_audit report")
                    for er in sc_report.get("element_rows") or []:
                        step_conservation_rows.append({
                            "particle_id": particle_id, "series": series,
                            "step_index": int(step_index), "time_s": float(t_end),
                            "day": float(day), "dt_s": float(dt_accepted),
                            "mode": sc_report.get("mode"),
                            "schema_version": sc_report.get("schema_version"),
                            "version": sc_report.get("version"),
                            "rtol": sc_report.get("rtol"),
                            "atol_mol": sc_report.get("atol_mol"),
                            "atol_units": sc_report.get("atol_units"),
                            "element": er.get("element"),
                            "channel_index": er.get("channel_index"),
                            "residual_mol_vessel": er.get("residual_mol_vessel"),
                            "baseline_mol_vessel": er.get("baseline_mol_vessel"),
                            "baseline_chemical_mol_vessel": er.get(
                                "baseline_chemical_mol_vessel"),
                            "baseline_inert_mol_vessel": er.get(
                                "baseline_inert_mol_vessel"),
                            "abs_residual_mol_vessel": er.get(
                                "abs_residual_mol_vessel"),
                            "limit_mol_vessel": er.get("limit_mol_vessel"),
                            "ratio_to_limit": er.get("ratio_to_limit"),
                            "relative_residual_to_baseline": er.get(
                                "relative_residual_to_baseline"),
                            "residual_mol_per_particle": er.get(
                                "residual_mol_per_particle"),
                            "baseline_mol_per_particle": er.get(
                                "baseline_mol_per_particle"),
                            "passed": er.get("passed"),
                            "finite": er.get("finite"),
                            "vessel_passed": sc_report.get("passed"),
                            "vessel_max_ratio_to_limit": sc_report.get(
                                "max_ratio_to_limit"),
                            "vessel_worst_element": sc_report.get("worst_element"),
                            "total_particle_count": sc_report.get(
                                "total_particle_count"),
                            "region_count": sc_report.get("region_count"),
                        })
                    pra = sc_report.get("per_region_audit") or {}
                    for rr in pra.get("rows") or []:
                        step_conservation_region_rows.append({
                            "particle_id": particle_id, "series": series,
                            "step_index": int(step_index), "time_s": float(t_end),
                            "day": float(day), "dt_s": float(dt_accepted),
                            "mode": sc_report.get("mode"),
                            "rtol": sc_report.get("rtol"),
                            "atol_mol": sc_report.get("atol_mol"),
                            "region": rr.get("region"),
                            "region_index": rr.get("region_index"),
                            "class_index": rr.get("class_index"),
                            "shell_index": rr.get("shell_index"),
                            "weight": rr.get("weight"),
                            "water_kg": rr.get("water_kg"),
                            "element": rr.get("element"),
                            "channel_index": rr.get("channel_index"),
                            "residual_mol": rr.get("residual_mol"),
                            "baseline_mol": rr.get("baseline_mol"),
                            "inert_baseline_mol": rr.get("inert_baseline_mol"),
                            "limit_mol": rr.get("limit_mol"),
                            "ratio_to_limit": rr.get("ratio_to_limit"),
                            "passed": rr.get("passed"),
                            "finite": rr.get("finite"),
                            "informational_only": True,
                        })
                    for cr in cga_report.get("rows") or []:
                        cumulative_global_audit_rows.append({
                            "particle_id": particle_id, "series": series,
                            "step_index": int(step_index), "time_s": float(t_end),
                            "day": float(day), "dt_s": float(dt_accepted),
                            "schema_version": cga_report.get("schema_version"),
                            "mode": cga_report.get("mode"),
                            "enforced": cga_report.get("enforced"),
                            "audit_only": cga_report.get("audit_only"),
                            "element": cr.get("element"),
                            "channel_index": cr.get("channel_index"),
                            "initial_inventory_mol": cr.get("initial_inventory_mol"),
                            "inventory_after_step_mol": cr.get(
                                "inventory_after_step_mol"),
                            "delta_mol": cr.get("delta_mol"),
                            "stage09_relative_drift": cr.get(
                                "stage09_relative_drift"),
                            "relative_drift_from_inventory": cr.get(
                                "relative_drift_from_inventory"),
                            "reference_limit": cr.get("reference_limit"),
                            "exceeds_reference_limit": cr.get(
                                "exceeds_reference_limit"),
                            "global_relative_drift": cga_report.get(
                                "global_relative_drift"),
                            "global_exceeds_reference_limit": cga_report.get(
                                "exceeds_reference_limit"),
                        })
                else:
                    sc_report = None
                    cga_report = None
                sc = sc_report or {}
                cga = cga_report or {}
                sc_log_fields = {
                    "step_conservation_v6_schema": sc.get("schema_version"),
                    "step_conservation_v6_mode": sc.get("mode"),
                    "step_conservation_v6_passed": (
                        bool(sc.get("passed")) if v6_stepcons else None),
                    "step_conservation_v6_rtol": sc.get("rtol"),
                    "step_conservation_v6_atol_mol": sc.get("atol_mol"),
                    "step_conservation_v6_max_ratio_to_limit": sc.get(
                        "max_ratio_to_limit"),
                    "step_conservation_v6_worst_element": sc.get("worst_element"),
                    "step_conservation_v6_failed_elements": sc.get(
                        "failed_elements"),
                    "step_conservation_v6_all_finite": sc.get("all_finite"),
                    "step_conservation_v6_region_audit_all_pass": (
                        (sc.get("per_region_audit") or {}).get(
                            "all_regions_within_same_limit")
                        if v6_stepcons else None),
                    "cumulative_global_audit_mode": cga.get("mode"),
                    "cumulative_global_audit_enforced": (
                        cga.get("enforced") if v6_stepcons else None),
                    "cumulative_global_audit_exceeds_reference_limit": cga.get(
                        "exceeds_reference_limit"),
                    "cumulative_global_audit_global_relative_drift": cga.get(
                        "global_relative_drift"),
                    "cumulative_global_audit_reference_limit": cga.get(
                        "reference_limit"),
                }
                item = model.classes[0]
                geom = item["geometry"]
                solid8 = solid_volume_m3_per_shell(model)
                live = live_geom_info(model, geom_info0)
                step_log.append({
                    "particle_id": particle_id, "series": series,
                    "step_index": int(step_index),
                    "t_start_s": float(t_end - dt_accepted),
                    "time_s": float(t_end), "day": float(day),
                    "dt_s": float(dt_accepted), "interval_dt_s": float(target_dt),
                    "substep_depth": int(depth), "wall_s": float(wall),
                    "accepted": True, "strategy": strategy,
                    "solver_attempts": attempts,
                    "solver_events": copy.deepcopy(events),
                    "coupled_iterations": int(rec.get("coupled_iterations", -1)),
                    "global_relative_drift": rec.get("global_relative_drift"),
                    "water_defect_kg": rec.get("water_defect_kg"),
                    "water_relative_defect": rec.get("water_relative_defect"),
                    "charge_defect_eq": rec.get("charge_defect_eq"),
                    "transport_scaled_residual": rec.get("transport_scaled_residual"),
                    "local_max_ratio": rec.get("local_max_ratio"),
                    "audit_passed": audit.get("passed"),
                    "audit_row_max_relative": audit.get("per_row_max_relative"),
                    "audit_global_max_scaled_residual": audit.get("global_max_scaled_residual"),
                    "audit_interface_max_scaled_residual": audit.get("interface_max_scaled_residual"),
                    "audit_corruption_row_detected": (audit.get("corruption_test") or {}).get("row_detected"),
                    "audit_corruption_global_detected": (audit.get("corruption_test") or {}).get("global_storage_detected"),
                    "h_o_passed": h_o.get("passed"),
                    "h_o_max_ratio_to_limit": h_o.get("max_ratio_to_local_limit"),
                    "face_outer_vs_bulk_max_abs_mol": consistency["face_outer_vs_bulk_max_abs_mol"],
                    "face_outer_vs_audit_max_abs_mol": consistency["face_outer_vs_audit_max_abs_mol"],
                    "source_log_len": len(getattr(model, "source_log", [])),
                    "release_dn_mol_batch": float(release_dn),
                    "release_inventory_residual_mol_batch": float(release_resid),
                    "release_water_residual_kg_batch": float(release_water_resid),
                    "release_closure_passed": bool(release_ok),
                    "taa_total_released_mol": float(
                        getattr(model, "taa_initial_released_mol", 0.0)
                        + getattr(model, "_released_mol", 0.0)),
                    "outer_radius_um": live["R_um"],
                    "radius_growth_um": live["R_um"] - initial_R_um,
                    "mean_shell_porosity_geometric": float(
                        geom.pore_volume_m3 / geom.particle_volume_m3),
                    "min_kernel_porosity": float(min(item["kernel_porosity"])),
                    "max_kernel_porosity": float(max(item["kernel_porosity"])),
                    "solid_volume_cm3_pp_eight_phase": float(np.sum(solid8)) * 1e6,
                    "envelope_volume_cm3_pp": float(geom.particle_volume_m3) * 1e6,
                    "pore_volume_cm3_pp": float(geom.pore_volume_m3) * 1e6,
                    "solid_to_initial_envelope_ratio": float(
                        geom.particle_solid_volume_m3 / initial_particle_volume),
                    "kernel_diffusion_m2_s": float(item["kernel_diffusion"]),
                    "bulk_water_kg_live": float(model.bulk_water_kg),
                    "bulk_volume_m3_live": float(model.bulk_volume_m3),
                    "morph_applied": bool(mb_event.get("applied")),
                    "morph_geometry_changed": bool(mb_event.get("geometry_changed")),
                    "bulk_water_change_morph_kg": float(
                        mb_event.get("bulk_water_transfer_kg", 0.0)),
                    "morph_closure_max_element_mol_pp": morph_metrics["max_element_mol_per_particle"],
                    "morph_closure_max_extra_element_mol_pp": morph_metrics[
                        "max_extra_element_mol_per_particle"],
                    "morph_closure_charge_net_eq_pp": morph_metrics["charge_net_eq_per_particle"],
                    "morph_closure_water_kg_pp": morph_metrics["water_kg_per_particle"],
                    "morph_closure_passed": bool(morph_ok),
                    "step_closure_max_element_mol_pp": step_metrics["max_element_mol_per_particle"],
                    "step_closure_max_legacy_element_mol_pp": step_metrics[
                        "max_legacy_element_mol_per_particle"],
                    "step_closure_max_extra_element_mol_pp": step_metrics[
                        "max_extra_element_mol_per_particle"],
                    "step_closure_n_mol_pp": step_metrics["n_mol_per_particle"],
                    "step_closure_acetate_mol_pp": step_metrics["acetate_mol_per_particle"],
                    "step_closure_charge_net_eq_pp": step_metrics["charge_net_eq_per_particle"],
                    "step_closure_max_split_charge_eq_pp": step_metrics["max_split_charge_eq_per_particle"],
                    "step_closure_water_kg_pp": step_metrics["water_kg_per_particle"],
                    "step_closure_water_raw_change_kg_pp": float(delta_pp[WATER_IDX]),
                    "chemical_water_change_step_kg": chem_water_step,
                    "step_closure_passed": bool(step_ok),
                    **sc_log_fields,
                    **current_front,
                })
                if v3_enabled:
                    step_log[-1]["dt_next_s"] = float(dt_ctrl["next_dt_s"])
                    step_log[-1]["precomputed_reused"] = bool(reused_precomputed)
                    step_log[-1]["guess_mode"] = (
                        ok_attempt.get("mode") if ok_attempt else None)
                    step_log[-1]["guess_meta"] = (
                        (ok_attempt or {}).get("guess_meta"))
                persist()
                day_round = int(round(t_end / DAY))
                if abs(t_end - day_round * DAY) < 1e-4 and day_round in checkpoint_days:
                    save_ckpt(f"day{day_round:03d}", day_round)
                print(
                    f"ACCEPT {series} {particle_id} step={step_index} t={day:.6f}d "
                    f"dt={dt_accepted:.1f}s it={rec.get('coupled_iterations')} "
                    f"wall={wall:.1f}s drift={rec.get('global_relative_drift'):.3e} "
                    f"R={live['R_um']:.3f}um phi={geom.pore_volume_m3 / geom.particle_volume_m3:.4f} "
                    f"morph={mb_event.get('geometry_changed')} "
                    f"step_cl={step_metrics['max_element_mol_per_particle']:.2e} "
                    f"extra_cl={step_metrics['max_extra_element_mol_per_particle']:.2e} "
                    f"strategy={strategy}", flush=True)
                return True
            except StepRejected as exc:
                wall = time.time() - tw
                model.restore(full_snap)
                model.hem_step_caps = None
                model.phase_kinetics_step_caps = None
                model._phase_kinetics_pending_rows = {}
                model._phase_kinetics_eval_events = []
                if v3_enabled:
                    model._v3_precomputed = None
                rollback_equal = sd.checkpoint_hash(model) == h_before
                if not rollback_equal:
                    raise RuntimeError("physical rollback failed after rejected step") from exc
                if rollback is not None:
                    rollback.restore(model, presolve=False)
                failed_sc = getattr(
                    model, "last_rejected_step_conservation_v6", None)
                if isinstance(failed_sc, dict) and not bool(
                        failed_sc.get("passed", True)):
                    for er in failed_sc.get("element_rows") or []:
                        step_conservation_rejected_rows.append({
                            "particle_id": particle_id, "series": series,
                            "accepted_steps_so_far": int(step_index),
                            "time_s_before_s": float(before["time_s"]),
                            "attempted_dt_s": float(target_dt),
                            "substep_depth": int(depth),
                            "mode": failed_sc.get("mode"),
                            "rtol": failed_sc.get("rtol"),
                            "atol_mol": failed_sc.get("atol_mol"),
                            "element": er.get("element"),
                            "channel_index": er.get("channel_index"),
                            "residual_mol_vessel": er.get("residual_mol_vessel"),
                            "baseline_mol_vessel": er.get("baseline_mol_vessel"),
                            "limit_mol_vessel": er.get("limit_mol_vessel"),
                            "ratio_to_limit": er.get("ratio_to_limit"),
                            "passed": er.get("passed"),
                            "finite": er.get("finite"),
                            "vessel_passed": failed_sc.get("passed"),
                            "vessel_max_ratio_to_limit": failed_sc.get(
                                "max_ratio_to_limit"),
                            "vessel_worst_element": failed_sc.get("worst_element"),
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        })
                    model.last_rejected_step_conservation_v6 = None
                else:
                    failed_sc = None
                row = {
                    "particle_id": particle_id, "series": series,
                    "time_s_before_s": float(before["time_s"]),
                    "attempted_dt_s": float(target_dt), "substep_depth": int(depth),
                    "wall_s": float(wall), "error_type": type(exc).__name__,
                    "error": str(exc), "checkpoint_rollback_equal": rollback_equal,
                    "solver_attempts": copy.deepcopy(getattr(model, "_n2_attempts", [])),
                    "step_conservation_v6_failed": failed_sc is not None,
                    "step_conservation_v6_failed_elements": (
                        failed_sc.get("failed_elements") if failed_sc else None),
                    "step_conservation_v6_max_ratio_to_limit": (
                        failed_sc.get("max_ratio_to_limit") if failed_sc else None),
                    "step_conservation_v6_worst_element": (
                        failed_sc.get("worst_element") if failed_sc else None),
                    "step_conservation_v6_rtol": (
                        failed_sc.get("rtol") if failed_sc else None),
                    "step_conservation_v6_atol_mol": (
                        failed_sc.get("atol_mol") if failed_sc else None),
                }
                rejection_rows.append(row)
                persist()
                print(f"REJECT {series} t={before['time_s']:.1f}s dt={target_dt:.1f}s "
                      f"depth={depth} rollback_equal={rollback_equal} "
                      f"{type(exc).__name__}: {str(exc)[:220]}", flush=True)
                if v3_enabled:
                    if not bool(scfg.get("substep_on_rejection", True)):
                        raise
                    max_rej = max(1, int(num.get(
                        "explore_max_rejections", num["max_substep_depth"])))
                    shrink = float(v3_settings["dt_shrink_factor"])
                    if not (0.0 < shrink < 1.0):
                        shrink = 0.5
                    reject_cooldown_steps = max(
                        0, int(v3_settings.get("dt_reject_cooldown_steps", 0)))
                    last_exc = exc
                    last_rej_dt = float(target_dt)
                    dt_ctrl["last_rejected_dt_s"] = float(last_rej_dt)
                    dt_ctrl["reject_cooldown_remaining"] = int(
                        reject_cooldown_steps)
                    next_dt = max(1e-6, last_rej_dt * shrink)
                    while True:
                        dt_ctrl["consecutive_rejects"] += 1
                        if dt_ctrl["consecutive_rejects"] > max_rej:
                            raise last_exc
                        can_cache = True
                        if rel_enabled and rel_max_df is not None:
                            _t0p = float(model.time_s)
                            _dfp = float(model.release_fraction(_t0p + next_dt)
                                         - model.release_fraction(_t0p))
                            if _dfp > rel_max_df + 1e-6:
                                can_cache = False
                        if not can_cache:
                            dt_ctrl["next_dt_s"] = float(next_dt)
                            dt_ctrl["last_rejected_dt_s"] = float(last_rej_dt)
                            dt_ctrl["reject_cooldown_remaining"] = int(
                                reject_cooldown_steps)
                            dt_ctrl["entries"].append({
                                "event": "shrink",
                                "time_s": float(model.time_s),
                                "rejected_dt_s": float(last_rej_dt),
                                "dt_s": float(next_dt),
                                "next_dt_s": float(next_dt),
                                "reason": "release_fraction_increment_cap_split",
                            })
                            return False
                        twp = time.time()
                        pre_ok = False
                        pre_ev = None
                        pre_it = None
                        pre_and = 0
                        pre_new = 0
                        pre_sig = None
                        pre_caps_sig = None
                        pre_pk_caps_sig = None
                        pre_pk_events = []
                        pre_exc = None
                        model._in_presolve = True
                        try:
                            if rel_enabled:
                                model.advance_release_to(
                                    float(model.time_s) + float(next_dt))
                            model.hem_step_caps = model.step_phase_caps(float(next_dt))
                            model.phase_kinetics_step_caps = (
                                model.step_phase_kinetics_caps(float(next_dt)))
                            pre_sig = s10solver_v3.state_signature(model)
                            pre_caps_sig = s10solver_v3.hem_caps_signature(model)
                            pre_pk_caps_sig = (
                                s10solver_v3.phase_kinetics_caps_signature(model))
                            model._v3_precomputed = None
                            model._n2_attempts = []
                            pre_ev, pre_it = model._solve(float(next_dt))
                            pre_pk_events = copy.deepcopy(list(getattr(
                                model, "_phase_kinetics_eval_events", [])))
                            pre_ok = True
                            pre_attempt = next(
                                (a for a in reversed(getattr(
                                    model, "_n2_attempts", []))
                                 if a.get("ok")), None)
                            if pre_attempt is not None:
                                pre_and = int(pre_attempt.get(
                                    "anderson_steps", 0))
                                pre_new = int(pre_attempt.get(
                                    "newton_steps", 0))
                        except StepRejected as exc2:
                            pre_exc = exc2
                        except Exception as exc2:
                            pre_exc = StepRejected(
                                f"pre-solve exception: {type(exc2).__name__}: {exc2}")
                        finally:
                            model._in_presolve = False
                            model.restore(full_snap)
                            model.hem_step_caps = None
                            model.phase_kinetics_step_caps = None
                            model._phase_kinetics_pending_rows = {}
                            model._phase_kinetics_eval_events = []
                            if v3_enabled:
                                model._v3_precomputed = None
                        if pre_ok:
                            model._v3_precomputed = {
                                "dt": float(next_dt), "ev": pre_ev,
                                "iterations": int(pre_it),
                                "anderson_steps": int(pre_and),
                                "newton_steps": int(pre_new),
                                "signature": pre_sig,
                                "hem_caps_signature": pre_caps_sig,
                                "phase_kinetics_caps_signature": pre_pk_caps_sig,
                                "phase_kinetics_eval_events": pre_pk_events,
                            }
                            dt_ctrl["next_dt_s"] = float(next_dt)
                            dt_ctrl["last_rejected_dt_s"] = float(last_rej_dt)
                            dt_ctrl["reject_cooldown_remaining"] = int(
                                reject_cooldown_steps)
                            dt_ctrl["entries"].append({
                                "event": "presolve_ready_reused",
                                "time_s": float(model.time_s),
                                "rejected_dt_s": float(last_rej_dt),
                                "dt_s": float(next_dt),
                                "iterations": int(pre_it),
                                "anderson_steps": int(pre_and),
                                "newton_steps": int(pre_new),
                                "next_dt_s": float(next_dt),
                                "reject_cooldown_remaining": int(
                                    reject_cooldown_steps),
                            })
                            print(f"PRESOLVE_READY {series} t={before['time_s']:.1f}s "
                                  f"dt={next_dt:.3f}s it={pre_it} "
                                  f"(reused as next accepted step)", flush=True)
                            return False
                        wall_p = time.time() - twp
                        rollback_p = sd.checkpoint_hash(model) == h_before
                        if not rollback_p:
                            raise RuntimeError("physical rollback failed after rejected presolve") from pre_exc
                        if rollback is not None:
                            rollback.restore(model, presolve=True)
                        row_p = {
                            "particle_id": particle_id, "series": series,
                            "time_s_before_s": float(before["time_s"]),
                            "attempted_dt_s": float(next_dt),
                            "substep_depth": int(depth),
                            "wall_s": float(wall_p),
                            "error_type": type(pre_exc).__name__,
                            "error": str(pre_exc),
                            "checkpoint_rollback_equal": rollback_p,
                            "solver_attempts": copy.deepcopy(
                                getattr(model, "_n2_attempts", [])),
                            "presolve_attempt": True,
                        }
                        rejection_rows.append(row_p)
                        persist()
                        print(f"PRESOLVE_REJECT {series} t={before['time_s']:.1f}s "
                              f"dt={next_dt:.3f}s rollback_equal={rollback_p} "
                              f"{type(pre_exc).__name__}: {str(pre_exc)[:220]}",
                              flush=True)
                        last_exc = pre_exc
                        last_rej_dt = float(next_dt)
                        dt_ctrl["last_rejected_dt_s"] = float(last_rej_dt)
                        dt_ctrl["reject_cooldown_remaining"] = int(
                            reject_cooldown_steps)
                        next_dt = max(1e-6, float(next_dt) * shrink)
                if not bool(scfg.get("substep_on_rejection", True)) or depth >= int(num["max_substep_depth"]):
                    raise
                half = target_dt / 2.0
                start_time = float(model.time_s)
                goal_time = start_time + target_dt
                advance_interval(half, interval_start=start_time, depth=depth + 1,
                                 max_depth=max_depth)
                rem = goal_time - float(model.time_s)
                if rem > 1e-6:
                    advance_interval(rem, interval_start=float(model.time_s), depth=depth + 1,
                                     max_depth=max_depth)
                return True

        (step_index, max_abs_face_bulk, max_abs_face_audit,
         max_release_resid, max_release_water_resid) = on_begin(locals())
        times = targets
        for target in times:
            if float(model.time_s) >= target - 1e-6:
                continue
            while float(model.time_s) < target - 1e-6:
                remaining = float(target) - float(model.time_s)
                if v3_enabled:
                    proposed = float(dt_ctrl.get("next_dt_s") or remaining)
                    dt = min(remaining, proposed)
                    if not (math.isfinite(dt) and dt > 0.0):
                        dt = remaining
                else:
                    dt = remaining
                on_boundary(locals())
                advanced = advance_interval(dt, interval_start=float(model.time_s), depth=0,
                                            max_depth=int(num["max_substep_depth"]))
                if v3_enabled and advanced is False:
                    continue
            print(f"{series} reached target t={target/DAY:.6f} d", flush=True)

        landmark_summary = []
        for d in sorted(landmark_days):
            snap = [r for r in timeline_rows if abs(float(r["time_s"]) - d * DAY) < 1e-4]
            if not snap:
                raise RuntimeError(f"{series}: landmark day {d} missing")
            landmark_summary.append(snap[-1])
        all_ok = bool(step_log) and all(r["accepted"] for r in step_log)
        def _step_controls_ok(r: dict[str, Any]) -> bool:
            base = r["audit_passed"] is True and r["h_o_passed"] is True
            if v6_stepcons:
                return bool(base and r.get("step_conservation_v6_passed") is True)
            return bool(base)
        controls_ok = all(_step_controls_ok(r) for r in step_log)
        step_closure_ok = all(r["step_closure_passed"] for r in closure_rows)
        morph_closure_ok = all(r["morph_closure_passed"] for r in closure_rows)
        release_closure_ok = all(r["release_closure_passed"] for r in closure_rows)
        final_geometry_record = geometry_record(model, geom_info0)
        max_step_closure = {
            "max_element_mol_per_particle": max(
                r["max_element_mol_per_particle"] for r in closure_rows),
            "max_legacy_element_mol_per_particle": max(
                r["max_legacy_element_mol_per_particle"] for r in closure_rows),
            "max_extra_element_mol_per_particle": max(
                r["max_extra_element_mol_per_particle"] for r in closure_rows),
            "n_mol_per_particle": max(
                abs(r["n_mol_per_particle"]) for r in closure_rows),
            "acetate_mol_per_particle": max(
                abs(r["acetate_mol_per_particle"]) for r in closure_rows),
            "charge_net_eq_per_particle": max(
                abs(r["charge_net_eq_per_particle"]) for r in closure_rows),
            "max_split_charge_eq_per_particle": max(
                r["max_split_charge_eq_per_particle"] for r in closure_rows),
            "water_kg_per_particle": max(
                abs(r["water_kg_per_particle"]) for r in closure_rows),
        }
        if mpi is not None:
            mpi_block = {
                "enabled": True,
                "ranks": int(mpi.size),
                "coordinator_rank": 0,
                "worker_ranks": list(range(1, int(mpi.size))),
                "layout": paths.get("mpi_layout"),
                "worker_domains": (chem.domain_assignment()
                                   if hasattr(chem, "domain_assignment") else None),
                "worker_info": ({str(k): v for k, v in chem.worker_info().items()}
                                if hasattr(chem, "worker_info") else None),
                "batch_equilibrate": (
                    "stage10_mpi_solver.equilibrate_items: one chemistry.react_batch "
                    "per evaluate_all / Jacobian column batch, serial-order reset/zero "
                    "fallback per failed domain"),
            }
        else:
            mpi_block = {"enabled": False, "ranks": 1}
        if int(rm_threads) > 1:
            threads_block = {
                "enabled": True,
                "threads": int(rm_threads),
                "coordinator_thread": "main",
                "worker_threads": int(rm_threads),
                "total_threads": int(rm_threads) + 1,
                "layout": paths.get("thread_layout"),
                "domain_assignment": (chem.domain_assignment()
                                      if hasattr(chem, "domain_assignment") else None),
                "batch_equilibrate": (
                    "stage10_mpi_solver.equilibrate_items: one chemistry.react_batch "
                    "per evaluate_all / Jacobian column batch, slot threads run their "
                    "domains sequentially in batch order, serial-order reset/zero "
                    "fallback per failed domain"),
            }
        else:
            threads_block = {"enabled": False, "threads": 1}
        source_hash_paths = {p.name: p for p in Path(__file__).parent.glob("*.py")}
        source_hash_paths["template"] = Path(template["_path"])
        source_hashes = {name: sha256_file(path) for name, path in source_hash_paths.items()
                         if path.is_file()}
        summary = {
            "case": "moving_boundary_single_grain", "series": series,
            "schema_version": "stage10_moving_boundary_v1",
            "particle_id": particle_id, "status": "completed",
            "solver_version": solver_version,
            "solver_impl": solver_impl,
            "mpi": mpi_block,
            "threads": threads_block,
            "numerics": s10n.public_numerics(num),
            "template_path": str(Path(template["_path"]).resolve()),
            "template_sha256": sha256_file(Path(template["_path"]).resolve()),
            "out_dir": str(out_dir), "work_dir": str(work_dir),
            "started_utc": started.isoformat(),
            "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "elapsed_s": time.time() - t_wall0,
            "model_parameters": {
                **loading_record,
                **({"inventory_ledger": "remaining_taa_v1"} if track_remaining else {}),
                "series": series, "sieve": pcfg["sieve"],
                "n_shells": int(pcfg["n_shells"]),
                "mesh_power": float(pcfg["mesh_power"]),
                "porosity": float(pcfg["porosity"]),
                "density_kg_L": float(pcfg["density_kg_L"]),
                "taa_scenario": ccfg["taa_scenario"],
                "diffusivity_factor": float(ccfg["diffusivity_factor"]),
                "effective_diffusivity_m2_s": float(model.base_diffusivity_m2_s),
                **({"interfacial_transfer_m_per_s": model.interfacial_transfer_m_per_s}
                   if model.interfacial_transfer_m_per_s is not None else {}),
                "bulk_phases": bool(ccfg.get("bulk_phases", False)),
                "temperature_C": float(ccfg["temperature_C"]),
                "pressure_approx_bar": float(ccfg["pressure_bar"]),
                "pH_charge_mode": bool(ccfg.get("pH_charge_mode", True)),
                "solver_tol": float(sol["tol"]),
                "solver_max_iter": int(sol["max_iter"]),
                "solver_eps_rel": float(sol["eps_rel"]),
                "solver_box_step": float(sol["box_step"]),
                "solver_warm_divisor": float(sol["warm_divisor"]),
                "solver_warm_depth": int(sol["warm_depth"]),
                "water_scale": float(model.water_scale),
                "water_density_kg_m3": float(model.water_density_kg_m3),
                "initial_porosity_effective": float(model.initial_porosity_effective),
                "geometry_note": (
                    "conservative moving-boundary morphology is spliced into the trajectory: "
                    "per accepted step the shell envelope, pore volume, capacity, kernel "
                    "porosity and (optionally) scalar diffusivity are updated and the native "
                    "diffusion kernel is rebuilt from the live geometry"),
            },
            "moving_boundary": {
                "enabled": bool(model.moving_boundary),
                "label": mb_cfg.get("label"),
                "porosity_min": float(model.porosity_min),
                "porosity_diffusivity_exponent": float(model.porosity_diffusivity_exponent),
                "closure_tol_per_particle": float(model.morph_closure_tol),
                "cap_noise_rtol": float(model._cap_noise_rtol),
                "rule_text": (
                    "V_occ,k = max(V_occ0,k, V_s,k/(1-porosity_min)); V_p,k = V_occ,k - V_s,k; "
                    "phi_k = V_p,k/V_occ,k; F_k = (3/(4*pi)*sum_{i<=k} V_occ,i)^(1/3); "
                    "cap_k = rho_w*V_p,k*water_scale; kernel porosity phi_k*water_scale; "
                    "released pore water (delta>0) enters bulk at old pore-water "
                    "concentration; imbibition (delta<0) is drawn from bulk at bulk "
                    "concentration; all 15 channels mixed conservatively "
                    "(N/Acetate extra residuals folded into the same morph gate)"),
                "molar_volume_meta": model.molar_volume_meta,
                "initial_solid_volume_check": model.initial_solid_volume_check,
                "initial_geometry_record": initial_geometry_record,
                "final_geometry_record": final_geometry_record,
                "morph_steps": int(model.morph_steps),
                "morph_changed_steps": int(model.morph_changed_steps),
                "morph_ledger_entries": int(len(model.morph_ledger)),
                "morph_cumulative": copy.deepcopy(model.morph_cumulative),
                "morph_closure_max_per_particle": copy.deepcopy(model.morph_closure_max),
                "step_closure_max_per_particle": max_step_closure,
                "all_step_closure_within_limit": bool(step_closure_ok),
                "all_morph_closure_within_limit": bool(morph_closure_ok),
                "all_release_closure_within_limit": bool(release_closure_ok),
                "release_inventory_residual_limit_mol_batch": float(release_resid_tol),
                "max_release_inventory_residual_mol_batch": float(max_release_resid),
            },
            "heating_scenario": heating_scenario,
            "release_scenario": release_metadata,
            "release_state": {
                "enabled": bool(rel_enabled),
                "taa_nominal_total_mol": float(getattr(model, "taa_nominal_total_mol", 0.0)),
                "taa_initial_released_mol": float(getattr(model, "taa_initial_released_mol", 0.0)),
                "external_unreleased_taa_mol": (
                    model.remaining_taa() if track_remaining else
                    float(getattr(model, "taa_total_releasable_mol", 0.0))),
                "taa_dynamic_released_mol": float(getattr(model, "_released_mol", 0.0)),
                "taa_total_released_mol": float(
                    getattr(model, "taa_initial_released_mol", 0.0)
                    + getattr(model, "_released_mol", 0.0)),
                "taa_remaining_mol": float(
                    getattr(model, "taa_nominal_total_mol", 0.0)
                    - getattr(model, "taa_initial_released_mol", 0.0)
                    - getattr(model, "_released_mol", 0.0)),
                "release_inventory_residual_limit_mol_batch": float(release_resid_tol),
                "max_release_inventory_residual_mol_batch": float(max_release_resid),
                "max_release_water_residual_kg_batch": float(max_release_water_resid),
                "all_release_closure_within_limit": bool(release_closure_ok),
                "source_net_mol": getattr(model, "source_net_mol", {}),
                "source_log": getattr(model, "source_log", []),
            },
            "rate_control": {
                "enabled": bool(rc_enabled),
                "template_block": dict(rc_cfg) if rc_enabled else None,
                "model_metadata": (
                    model.rate_control_metadata() if rc_enabled else None),
                "log_entries": len(getattr(model, "rate_control_log", [])),
            },
            "phase_selection": {
                "enabled": bool(ps_enabled),
                "template_block": dict(ps_cfg) if ps_enabled else None,
                "model_metadata": (
                    chem.phase_selection_metadata() if ps_enabled else None),
            },
            "phase_kinetics": {
                "enabled": bool(pk_enabled),
                "template_block": dict(pk_cfg) if pk_enabled else None,
                "model_metadata": (
                    model.phase_kinetics_metadata()
                    if pk_enabled and hasattr(model, "phase_kinetics_metadata")
                    else None),
                "log_entries": (
                    len(getattr(model, "phase_kinetics_log", []))
                    if pk_enabled else 0),
            },
            "bath_gold": {
                "enabled": bool(
                    getattr(model, "bath_gold", None) is not None),
                "template_block": dict(bg_cfg) if bg_enabled else None,
                "model_metadata": (
                    s10bgr.bath_gold_metadata_any(model.bath_gold)
                    if getattr(model, "bath_gold", None) is not None
                    else None),
                "state": (
                    s10bgr.bath_gold_runtime_state(model.bath_gold)
                    if getattr(model, "bath_gold", None) is not None
                    else None),
            },
            "stage10_chemistry": {
                "module": f"{type(chem).__module__}.{type(chem).__name__}",
                "chemistry_backend": chemistry_backend,
                "rm_mode": getattr(chem, "mode", None),
                "vessel_class": type(model).__name__,
                "channels": list(CHANNELS),
                "element_channels": list(STATE_ELEMENTS),
                "extra_species": list(s10.STAGE10_EXTRA_SPECIES),
                "n_extra_species": len(s10.STAGE10_EXTRA_SPECIES),
                "new_species_columns": list(STAGE10_NEW_SPECIES),
                "pH_charge_mode": bool(getattr(chem, "pH_charge_mode", None)),
                "solution_extras": dict(getattr(chem, "solution_extras", {}) or {}),
                "external_atoms": (model.external_inventory() if track_remaining else
                                   dict(getattr(model, "external_atoms", {}) or {})),
                "p0_balance": getattr(model, "p0_balance", {}),
                "extension": "ACETATE_EXTENSION (explicit LLNL aqueous acetate block appended to Thermoddem V1.10)",
            },
            "engine": {
                "chemistry_backend": chemistry_backend,
                "rm_mode": paths.get("rm_mode"),
                "rm_threads": paths.get("rm_threads"),
                "rm_dll": paths.get("rm_dll_path"),
                "rm_dll_sha256": paths.get("rm_dll_sha256"),
                "database": str(paths["database_path"]),
                "database_sha256": paths.get("database_sha256"),
                "dll": str(paths["dll_path"]),
                "dll_sha256": paths.get("dll_sha256"),
            },
            "geometry": geom_info0,
            "molar_volume_table_cm3_per_mol": model.molar_volume_meta["molar_volumes_cm3_per_mol"],
            "molar_volume_meta": model.molar_volume_meta,
            "initial_inventory_mol": [float(x) for x in model.initial_inventory],
            "initial_water_kg": float(model.initial_water_kg),
            "bulk_water_kg": float(model.bulk_water_kg),
            "bulk_volume_m3": float(model.bulk_volume_m3),
            "total_pore_water_kg": float(model.total_pore_water_kg),
            "source_hashes": source_hashes,
            "runtime": {"python": sys.version, "platform": platform.platform()},
            "accepted_steps": int(step_index),
            "rejections_count": len(rejection_rows),
            "all_steps_accepted": bool(all_ok),
            "all_original_controls_passed": bool(controls_ok),
            "landmarks": landmark_summary,
            "checkpoints": checkpoint_manifest,
            "max_global_relative_drift": max(
                (float(r["global_relative_drift"]) for r in step_log
                 if r.get("global_relative_drift") is not None), default=None),
            "max_face_outer_vs_bulk_max_abs_mol": float(max_abs_face_bulk),
            "max_face_outer_vs_audit_max_abs_mol": float(max_abs_face_audit),
            "solver_attempts_total": [a for r in step_log for a in (r.get("solver_attempts") or [])],
            "output_files": {},
            "caveats": [
                "Single representative grain with spherical symmetry; radial profile and concentric section are a symmetry reconstruction, not a 3D/grain-boundary/crack/asymmetric-front observation.",
                "Experiment days are independent quenched snapshots; the model continuously tracks one grain under the declared schedule/scenario.",
                "Initial fast_initial_all sulfur availability and effective diffusivity factor 0.001 are archived synthetic scenarios, not measurements.",
                "Molar volumes of the five main phases are ambient stage-06 reference-density values; Chalcocite(alpha), Au(element) and Cu(element) use nominal ambient densities 5.6/19.3/8.96 g/cm3 as declared screening proxies, not 240 C thermodynamic data.",
                "Moving-boundary morph is an operator-split conservative geometric update (fill-pore-first envelope rule); per-shell diffusivity is not supported by the native kernel and the Archie sensitivity uses one series-resistance equivalent scalar.",
                "Stage-10 chemistry adds explicit N(-3)/phosphate/trace reduced-P/pyrophosphate and aqueous acetate species on the 15-channel layout (Stage10Chemistry); the acetate block is an explicit LLNL aqueous extension appended to Thermoddem V1.10, a declared extension, not a dialect switch. Initial N(-3)/Acetate from the TAA fast_initial_all scenario are synthetic scenario values.",
            ],
        }
        if v3_enabled:
            summary.update({
                "numerics_profile": numerics_profile,
                "engine_knobs": s10n.engine_knobs(num),
                "v3_solver_config": copy.deepcopy(
                    getattr(model, "_v3_solver_cfg", {})),
                "dt_controller": copy.deepcopy(dt_ctrl),
                "initial_equilibrium": copy.deepcopy(
                    getattr(model, "initial_equilibrium_metadata", None)),
            })
            knobs = s10n.engine_knobs(num) or {}
            summary["caveats"].append(
                f"{numerics_profile}: initial-equilibrium pre-solve (when enabled) "
                "keeps declared loading inventory/water fixed and books solvent "
                "water change in chemical_water_change_kg; KNOBS "
                f"{knobs.get('convergence_tolerance')}/{knobs.get('iterations')} "
                f"and the {numerics_profile} globalized solver are numerical "
                "settings, not changes to scientific targets.")
        sc_max_by_element: dict[str, float | None] = {
            e: None for e in STATE_ELEMENTS}
        for _row in step_conservation_rows:
            _e = _row.get("element")
            _v = _row.get("ratio_to_limit")
            if (_e in sc_max_by_element and isinstance(_v, (int, float))
                    and math.isfinite(float(_v))):
                _prev = sc_max_by_element[_e]
                sc_max_by_element[_e] = (
                    float(_v) if _prev is None else max(_prev, float(_v)))
        _sc_ratios = [v for v in sc_max_by_element.values() if v is not None]
        sc_max_ratio = max(_sc_ratios) if _sc_ratios else None
        sc_worst_element = (
            max(sc_max_by_element.items(),
                key=lambda kv: (-1.0 if kv[1] is None else kv[1]))[0]
            if any(v is not None for v in sc_max_by_element.values()) else None)
        _region_ratios = [
            float(_r["ratio_to_limit"]) for _r in step_conservation_region_rows
            if isinstance(_r.get("ratio_to_limit"), (int, float))
            and math.isfinite(float(_r["ratio_to_limit"]))]
        cga_max_by_element: dict[str, float | None] = {
            e: None for e in STATE_ELEMENTS}
        for _row in cumulative_global_audit_rows:
            _e = _row.get("element")
            _v = _row.get("stage09_relative_drift")
            if (_e in cga_max_by_element and isinstance(_v, (int, float))
                    and math.isfinite(float(_v))):
                _prev = cga_max_by_element[_e]
                cga_max_by_element[_e] = (
                    float(_v) if _prev is None else max(_prev, float(_v)))
        _exceed_steps = sorted({
            int(_r["step_index"]) for _r in step_log
            if _r.get("cumulative_global_audit_exceeds_reference_limit") is True}
            | {int(_row["step_index"]) for _row in cumulative_global_audit_rows
               if _row.get("exceeds_reference_limit") is True})
        _element_rows_complete = bool(
            len(step_conservation_rows) == len(STATE_ELEMENTS) * len(step_log))
        _region_rows_complete = bool(
            len(step_conservation_region_rows)
            == len(step_log) * (1 + int(pcfg["n_shells"])) * len(STATE_ELEMENTS))
        _cga_rows_complete = bool(
            len(cumulative_global_audit_rows)
            == len(STATE_ELEMENTS) * len(step_log))
        _sc_rtol = getattr(model, "step_conservation_rtol", None)
        _sc_atol = getattr(model, "step_conservation_atol_mol", None)
        if (v6_stepcons and (_sc_rtol is None or _sc_atol is None)
                and step_conservation_rows):
            _sc_rtol = step_conservation_rows[0].get("rtol")
            _sc_atol = step_conservation_rows[0].get("atol_mol")
        _cga_reference_limit = float(model.control.global_element_residual_max)
        cumulative_global_audit_summary = {
            "schema_version": (s10sc6.CUMULATIVE_AUDIT_SCHEMA
                               if v6_stepcons else None),
            "mode": s10sc6.CUMULATIVE_AUDIT_MODE if v6_stepcons else "disabled",
            "enforced": False,
            "audit_only": True,
            "definition": s10sc6.CUMULATIVE_AUDIT_DEFINITION,
            "reference_limit": _cga_reference_limit,
            "reference_limit_meaning": (
                "demoted v5 global_element_residual_max/control value, kept as "
                "audit comparison reference only; not a rejection gate in v6"),
            "max_global_relative_drift": summary["max_global_relative_drift"],
            "max_relative_drift_by_element": cga_max_by_element,
            "steps_exceeding_reference_limit": _exceed_steps,
            "steps_exceeding_reference_limit_count": len(_exceed_steps),
            "steps_checked": len(step_log),
            "rows_written": len(cumulative_global_audit_rows),
            "expected_rows": len(STATE_ELEMENTS) * len(step_log),
            "all_steps_present": _cga_rows_complete,
            "audit_csv": ("cumulative_global_audit_v6.csv"
                          if v6_stepcons else None),
            "role": ("post-hoc audit / step-size monitoring only; never rejects "
                     "a step or candidate in v6_stepcons"),
        }
        step_conservation_summary = {
            "enabled": bool(v6_stepcons),
            "schema_version": (s10sc6.STEPCONS_SCHEMA if v6_stepcons else None),
            "version": (s10sc6.STEPCONS_VERSION if v6_stepcons else None),
            "mode": s10sc6.STEPCONS_MODE if v6_stepcons else "disabled",
            "formula": (
                "R_e=sum_r w_r*(post[r,e]-pre[r,e]); "
                "B_e=sum_r w_r*pre[r,e]+inert_e; "
                "pass iff |R_e| <= rtol*|B_e|+atol for all 12 element channels"),
            "definition": s10sc6.STEPCONS_DEFINITION,
            "normalization": s10sc6.STEPCONS_NORMALIZATION,
            "selection_basis": s10sc6.STEPCONS_SELECTION_BASIS,
            "rtol": float(_sc_rtol) if _sc_rtol is not None else None,
            "atol_mol": float(_sc_atol) if _sc_atol is not None else None,
            "atol_units": "mol per element per vessel step",
            "steps_checked": len(step_log),
            "all_steps_passed": bool(
                v6_stepcons and step_log
                and all(r.get("step_conservation_v6_passed") is True
                        for r in step_log)),
            "max_ratio_to_limit": sc_max_ratio,
            "max_ratio_by_element": sc_max_by_element,
            "worst_element": sc_worst_element,
            "all_finite": bool(
                v6_stepcons and step_conservation_rows
                and all(r.get("finite") is True
                        for r in step_conservation_rows)),
            "element_rows": len(step_conservation_rows),
            "expected_element_rows": len(STATE_ELEMENTS) * len(step_log),
            "element_rows_complete": _element_rows_complete,
            "per_region_audit": {
                "informational_only": True,
                "definition": s10sc6.PER_REGION_AUDIT_DEFINITION,
                "rows": len(step_conservation_region_rows),
                "expected_rows": (
                    len(step_log) * (1 + int(pcfg["n_shells"]))
                    * len(STATE_ELEMENTS)),
                "all_rows_present": _region_rows_complete,
                "all_regions_within_same_limit": (
                    bool(step_conservation_region_rows
                         and all(r.get("passed") is True
                                 for r in step_conservation_region_rows))
                    if v6_stepcons else None),
                "max_ratio_to_limit": (
                    max(_region_ratios) if _region_ratios else None),
                "audit_csv": ("step_conservation_regions_v6.csv"
                              if v6_stepcons else None),
            },
            "rejected_attempts_rows": len(step_conservation_rejected_rows),
            "rejected_attempts_csv": (
                "step_conservation_rejected_v6.csv" if v6_stepcons else None),
            "audit_csv": "step_conservation_v6.csv" if v6_stepcons else None,
            "cumulative_global_audit": cumulative_global_audit_summary,
            "all_audit_complete": bool(
                v6_stepcons and _element_rows_complete
                and _region_rows_complete and _cga_rows_complete),
            "caveat": (
                "v6_stepcons enforces single-step equilibrium-solve element "
                "conservation; cumulative global drift is written only for "
                "post-hoc audit/step-size monitoring and never rejects steps."),
        }
        summary["step_conservation_v6"] = step_conservation_summary
        summary["cumulative_global_audit"] = cumulative_global_audit_summary
        if v6_stepcons:
            summary["caveats"].append(
                "v6_stepcons profile: the cumulative initial-inventory "
                "global_elements gate (1e-6) is demoted to audit-only; the hard "
                "acceptance gate is the vessel-total single-step conservation "
                "criterion |R_e| <= 1e-6*|B_e| + 1e-16 mol for all 12 element "
                "channels, with per-element/per-region/step CSVs recorded. "
                "Stage B one-factor preregistration uses this unchanged v6 "
                "single-step conservation hard gate.")
        write_json(ckpt_dir / "final_checkpoint.json", model.checkpoint())
        write_json(out_dir / "summary.json", summary)
        if v3_enabled:
            write_json(out_dir / "dt_controller_log.json", dt_ctrl["entries"])
        if rc_enabled:
            write_json(out_dir / "rate_control_log.json",
                       list(getattr(model, "rate_control_log", [])))
        if pk_enabled:
            write_json(out_dir / "phase_kinetics_log.json",
                       list(getattr(model, "phase_kinetics_log", [])))
        manifest = []
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                manifest.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
        (out_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n", encoding="utf-8")
        print(f"COMPLETED moving boundary series={series} steps={step_index} "
              f"rejections={len(rejection_rows)} morph_steps={model.morph_steps} "
              f"morph_changed={model.morph_changed_steps} "
              f"R_final={final_geometry_record['outer_radius_um']:.3f}um "
              f"elapsed={time.time()-t_wall0:.1f}s", flush=True)
        return summary
    finally:
        if model is not None:
            try:
                model.close()
            except Exception:
                pass
        if chem is not None:
            try:
                chem.close()
            except Exception:
                pass
