"""Particle diagnostics and checkpoint representation shared by the A/B cases."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from phreeqpyne.icdr.linked import CHANNELS, STOICH, phase_amounts  # noqa: E402
from phreeqpyne.particle.vessel import StepRejected  # noqa: E402

PHASES = tuple(STOICH)
FIVE_PHASES = ("Hematite", "Chalcopyrite(alpha)", "Bornite(alpha)", "Pyrite", "Magnetite")
PHASE_SAFE = {
    "Hematite": "Hematite",
    "Pyrite": "Pyrite",
    "Chalcopyrite(alpha)": "Chalcopyrite_alpha",
    "Bornite(alpha)": "Bornite_alpha",
    "Magnetite": "Magnetite",
    "Chalcocite(alpha)": "Chalcocite_alpha",
    "Au(element)": "Au_element",
    "Cu(element)": "Cu_element",
}
PHASE_BY_SAFE = {v: k for k, v in PHASE_SAFE.items()}
ELEMENTS = tuple(CHANNELS[:8])
STATE_ELEMENTS = (*ELEMENTS, "H", "O")
N_CHANNELS = len(CHANNELS)
ACTIVE_CHANNELS = ("Cu", "Fe", "S", "Au", "O")
ACTIVE_IDX = tuple(CHANNELS.index(e) for e in ACTIVE_CHANNELS)
CU_IDX = CHANNELS.index("Cu")
AU_IDX = CHANNELS.index("Au")
FE_IDX = CHANNELS.index("Fe")
S_IDX = CHANNELS.index("S")
O_IDX = CHANNELS.index("O")
H_IDX = CHANNELS.index("H")
WATER_IDX = CHANNELS.index("water")

P_MATRIX = np.zeros((len(PHASES), N_CHANNELS), dtype=float)
for _pi, _phase in enumerate(PHASES):
    for _e, _n in STOICH[_phase].items():
        P_MATRIX[_pi, CHANNELS.index(_e)] = float(_n)

SPECIES_MAP = (
    ("H2S", "m_H2S"),
    ("HS-", "m_HS_minus"),
    ("SO4-2", "m_SO4_2minus"),
    ("CuHS", "m_CuHS"),
    ("Cu(HS)2-", "m_Cu_HS_2minus"),
    ("CuCl+", "m_CuCl_plus"),
    ("CuCl2", "m_CuCl2"),
    ("CuCl2-", "m_CuCl2_minus"),
    ("CuCl3-2", "m_CuCl3_2minus"),
    ("Fe+2", "m_Fe_2plus"),
    ("Fe+3", "m_Fe_3plus"),
    ("FeCl+", "m_FeCl_plus"),
    ("FeCl2", "m_FeCl2"),
    ("Au(HS)2-", "m_Au_HS_2minus"),
    ("AuHS", "m_AuHS"),
    ("AuCl2-", "m_AuCl2_minus"),
    ("AuCl4-", "m_AuCl4_minus"),
    ("Au+", "m_Au_plus"),
    ("Au+3", "m_Au_3plus"),
)
GOLD_LA_MAP = (
    ("la_Au(HS)2-", "la_Au_HS_2minus"),
    ("la_AuHS", "la_AuHS"),
    ("la_AuCl", "la_AuCl"),
    ("la_AuCl2-", "la_AuCl2_minus"),
    ("la_AuCl3-2", "la_AuCl3_2minus"),
    ("la_AuCl4-", "la_AuCl4_minus"),
    ("la_AuOH", "la_AuOH"),
    ("la_Au(OH)2-", "la_Au_OH_2minus"),
    ("la_Au+", "la_Au_plus"),
    ("la_Au+3", "la_Au_3plus"),
)
MASTER_ACTIVITY_MAP = (
    ("Au(1)", "log_a_Au1"),
    ("Au(3)", "log_a_Au3"),
    ("Cu(1)", "log_a_Cu1"),
    ("Cu(2)", "log_a_Cu2"),
    ("Fe(2)", "log_a_Fe2"),
    ("Fe(3)", "log_a_Fe3"),
    ("S(-2)", "log_a_S_minus2"),
    ("S(2)", "log_a_S2"),
    ("S(4)", "log_a_S4"),
    ("S(6)", "log_a_S6"),
    ("Cl(-1)", "log_a_Cl_minus1"),
    ("Na", "log_a_Na"),
    ("K", "log_a_K"),
    ("E", "log_a_electron"),
    ("H(0)", "log_a_H0"),
    ("O(0)", "log_a_O0"),
)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def parse_activities(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    in_section = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("-activities"):
            in_section = True
            continue
        if in_section:  # type: ignore[unbound]
            if stripped.startswith("-"):
                break
            parts = stripped.split()
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


def phase_map(state) -> dict[str, float]:
    pm = phase_amounts(state.raw)
    return {p: float(pm.get(p, 0.0)) for p in PHASES}


def phase_vec(state) -> np.ndarray:
    pm = phase_map(state)
    return np.array([pm[p] for p in PHASES], dtype=float)


def formula_masses(model) -> dict[str, float]:
    atomic = model.config["atomic_g_mol"]
    return {
        p: float(sum(atomic[e] * n for e, n in STOICH[p].items()))
        for p in PHASES
    }


def state_metrics(*, state, capacity: float, count: float, class_name: str,
                  zone: str, shell_index: int, geometry=None,
                  step_index: int, time_s: float, segment_dt_s: float | None,
                  case: str, series: str, model, mw: dict[str, float]) -> dict[str, Any]:
    aq_pop = [count * capacity * float(a) for a in state.amounts]
    pm_ref = phase_map(state)
    pm_pop = {p: count * capacity * pm_ref[p] for p in PHASES}
    solid_el = {e: 0.0 for e in STATE_ELEMENTS}
    for p in PHASES:
        for e, n in STOICH[p].items():
            solid_el[e] += pm_pop[p] * float(n)
    diag = state.diagnostics
    acts = parse_activities(state.raw)
    row: dict[str, Any] = {
        "case": case, "series": series,
        "step_index": int(step_index), "time_s": float(time_s),
        "segment_dt_s": None if segment_dt_s is None else float(segment_dt_s),
        "day": float(time_s) / 86400.0,
        "zone": zone, "shell_index": int(shell_index), "class_name": class_name,
        "particle_count": float(count), "reference_water_kg": float(capacity),
        "water_kg_pop": float(count * capacity * float(state.amounts[WATER_IDX])),
    }
    if geometry is None:
        row.update({
            "R_um": None, "r_low_um": None, "r_high_um": None,
            "r_over_R_low": None, "r_over_R_high": None,
            "volume_m3_per_particle": None, "volume_fraction": None,
            "bulk_volume_m3": float(model.bulk_volume_m3),
        })
    else:
        faces = geometry.faces_m
        R = float(geometry.radius_m)
        row.update({
            "R_um": R * 1e6,
            "r_low_um": float(faces[shell_index]) * 1e6,
            "r_high_um": float(faces[shell_index + 1]) * 1e6,
            "r_over_R_low": float(faces[shell_index]) / R,
            "r_over_R_high": float(faces[shell_index + 1]) / R,
            "volume_m3_per_particle": float(geometry.shell_volume_m3[shell_index]),
            "volume_fraction": float(geometry.shell_volume_fraction[shell_index]),
            "bulk_volume_m3": None,
        })
    row.update({
        "pH": float(diag.get("pH", math.nan)) if "pH" in diag else None,
        "pe": float(diag.get("pe", math.nan)) if "pe" in diag else None,
        "log_a_e_minus": -float(diag["pe"]) if "pe" in diag else None,
        "water_activity": float(diag.get("water_activity", math.nan)) if "water_activity" in diag else None,
        "ionic_strength_mol_kgw": float(diag.get("ionic_strength_mol_kgw", math.nan)) if "ionic_strength_mol_kgw" in diag else None,
        "density_kg_L": float(diag.get("density_kg_L", math.nan)) if "density_kg_L" in diag else None,
        "pressure_atm": float(diag.get("pressure_atm", math.nan)) if "pressure_atm" in diag else None,
        "aq_H2S_fugacity_atm": float(diag.get("equilibrium_fugacity_H2S(g)_atm", math.nan)) if "equilibrium_fugacity_H2S(g)_atm" in diag else None,
    })
    for e in STATE_ELEMENTS:
        idx = CHANNELS.index(e)
        row[f"{e}_aq_mol_pop"] = float(aq_pop[idx])
        row[f"{e}_solid_mol_pop"] = float(solid_el[e])
        row[f"{e}_total_mol_pop"] = float(aq_pop[idx] + solid_el[e])
    for p in PHASES:
        s = PHASE_SAFE[p]
        row[f"phase_{s}_mol_pop"] = float(pm_pop[p])
        row[f"phase_{s}_mol_per_particle"] = float(capacity * pm_ref[p])
        row[f"phase_{s}_mass_g_pop"] = float(pm_pop[p] * mw[p])
        row[f"SI_{s}"] = (float(diag[f"SI_{p}"]) if f"SI_{p}" in diag else None)
    five_mass = sum(pm_pop[p] * mw[p] for p in FIVE_PHASES)
    for p in FIVE_PHASES:
        row[f"mass_frac_{PHASE_SAFE[p]}"] = (
            float(pm_pop[p] * mw[p] / five_mass) if five_mass > 0 else None)
    row["five_phase_mass_g_pop"] = float(five_mass)
    for sp_name, col in SPECIES_MAP:
        key = f"sp_{sp_name}"
        row[col] = float(diag[key]) if key in diag else None
    for key, col in GOLD_LA_MAP:
        row[col] = float(diag[key]) if key in diag else None
    for key, col in MASTER_ACTIVITY_MAP:
        row[col] = float(acts[key]) if key in acts else None
    row["log_a_Hplus_from_pH"] = (-float(diag["pH"]) if "pH" in diag else None)
    return row


def zone_rows_for_step(shell_rows: list[dict[str, Any]], step_index: int,
                       time_s: float, case: str, series: str,
                       segment_dt_s: float | None, n_shells: int) -> list[dict[str, Any]]:
    specs = [
        ("core_le_0.25", lambda r: r["r_over_R_high"] <= 0.25 + 1e-9),
        ("core_le_0.5", lambda r: r["r_over_R_high"] <= 0.5 + 1e-9),
        ("whole_particle", lambda r: True),
        ("outer_shell", lambda r: int(r["shell_index"]) == n_shells - 1),
        ("adjacent_shell", lambda r: int(r["shell_index"]) == n_shells - 2),
    ]
    out: list[dict[str, Any]] = []
    for zname, pred in specs:
        members = sorted([r for r in shell_rows if pred(r)],
                         key=lambda r: int(r["shell_index"]))
        if not members:
            continue
        row: dict[str, Any] = {
            "case": case, "series": series, "step_index": int(step_index),
            "time_s": float(time_s), "segment_dt_s": segment_dt_s,
            "day": float(time_s) / 86400.0, "zone": zname,
            "shell_indices": "|".join(str(int(r["shell_index"])) for r in members),
            "n_shells_included": len(members),
            "r_low_um": min(float(r["r_low_um"]) for r in members),
            "r_high_um": max(float(r["r_high_um"]) for r in members),
            "r_over_R_low": min(float(r["r_over_R_low"]) for r in members),
            "r_over_R_high": max(float(r["r_over_R_high"]) for r in members),
            "volume_fraction": float(sum(float(r["volume_fraction"]) for r in members)),
            "particle_count": float(members[0]["particle_count"]),
        }
        for p in PHASES:
            s = PHASE_SAFE[p]
            row[f"phase_{s}_mol_pop"] = float(sum(float(m[f"phase_{s}_mol_pop"]) for m in members))
        five_vals = {}
        for p in FIVE_PHASES:
            s = PHASE_SAFE[p]
            pm = float(row[f"phase_{s}_mol_pop"])
            # mass from summed mol via population average of per-pop mass is exact
            # if all members share the same molar mass: multiply mol by mw indirectly
            five_vals[p] = sum(float(m[f"phase_{s}_mass_g_pop"]) for m in members)
        five_mass = sum(five_vals.values())
        for p in FIVE_PHASES:
            row[f"mass_frac_{PHASE_SAFE[p]}"] = (
                float(five_vals[p] / five_mass) if five_mass > 0 else None)
            row[f"phase_{PHASE_SAFE[p]}_mass_g_pop"] = float(five_vals[p])
        row["five_phase_mass_g_pop"] = float(five_mass)
        for e in STATE_ELEMENTS:
            row[f"{e}_total_mol_pop"] = float(sum(float(m[f"{e}_total_mol_pop"]) for m in members))
        # water-weighted observation diagnostics; solid aggregates above are exact
        w = np.array([float(m["water_kg_pop"]) for m in members])
        wsum = float(w.sum())
        if wsum > 0:
            for key in ("pH", "pe", "water_activity", "ionic_strength_mol_kgw"):
                vals = np.array([float(m[key]) if m.get(key) is not None else math.nan for m in members])
                mask = np.isfinite(vals)
                row[f"{key}_water_weighted"] = (
                    float(np.sum(vals[mask] * w[mask]) / np.sum(w[mask]))
                    if np.any(mask) and float(np.sum(w[mask])) > 0 else None)
        for key in ("pH", "pe"):
            vals = [float(m[key]) for m in members if m.get(key) is not None]
            row[f"{key}_min"] = min(vals) if vals else None
            row[f"{key}_max"] = max(vals) if vals else None
        out.append(row)
    return out


def initial_structures(model) -> dict[str, Any]:
    assert len(model.classes) == 1, "day-scale ledger assumes one particle class"
    item = model.classes[0]
    geom = item["geometry"]
    return {
        "class_name": item["name"],
        "count": float(item["count"]),
        "capacities": [float(x) for x in item["capacities"]],
        "faces_m": [float(x) for x in geom.faces_m],
        "shell_volume_m3": [float(x) for x in geom.shell_volume_m3],
        "shell_volume_fraction": [float(x) for x in geom.shell_volume_fraction],
        "shell_hem_mol_per_particle": [float(x) for x in geom.shell_hem_mol],
        "R_um": float(geom.radius_m) * 1e6,
    }


def front_metric(model, shell_rows: list[dict[str, Any]], geom_info: dict[str, Any]) -> dict[str, Any]:
    n = len(geom_info["capacities"])
    nelem = len(shell_rows)
    assert nelem == n
    hem_pop = [0.0] * n
    for r in shell_rows:
        hem_pop[int(r["shell_index"])] = float(r["phase_Hematite_mol_pop"])
    count = geom_info["count"]
    initial_pp = geom_info["shell_hem_mol_per_particle"]
    depletion = []
    for k in range(n):
        init_pp = initial_pp[k]
        cur_pp = hem_pop[k] / count if count else 0.0
        depletion.append(1.0 - cur_pp / init_pp if init_pp > 0 else 0.0)
    # contiguous altered rim from the surface inward: depletion >= 0.5
    depleted_flag = [d >= 0.5 for d in depletion]
    # front is the inner boundary of the contiguous depleted rim
    front_r = geom_info["faces_m"][-1]
    k = n - 1
    while k >= 0 and depleted_flag[k]:
        front_r = geom_info["faces_m"][k]
        k -= 1
    if all(depleted_flag):
        front_r = geom_info["faces_m"][0]
    return {
        "front_r_over_R_hem50": float(front_r / geom_info["faces_m"][-1]),
        "front_r_um_hem50": float(front_r * 1e6),
        "hem_depletion_outer": float(depletion[-1]),
        "hem_depletion_adjacent": float(depletion[-2]) if n >= 2 else None,
        "hem_depletion_core": float(depletion[0]),
        "hem_depletion_by_shell": "|".join(f"{d:.6g}" for d in depletion),
    }


def extract_step(model, *, geom_info, mw, case, series, step_index, time_s,
                 segment_dt_s) -> dict[str, Any]:
    class_name = geom_info["class_name"]
    item = model.classes[0]
    geom = item["geometry"]
    bulk_row = state_metrics(
        state=model.bulk, capacity=model.bulk_water_kg, count=1.0,
        class_name="bulk", zone="bulk", shell_index=-1, geometry=None,
        step_index=step_index, time_s=time_s, segment_dt_s=segment_dt_s,
        case=case, series=series, model=model, mw=mw)
    shell_rows = []
    for k, (state, cap) in enumerate(zip(item["states"], item["capacities"])):
        shell_rows.append(state_metrics(
            state=state, capacity=float(cap), count=float(item["count"]),
            class_name=class_name, zone="shell", shell_index=k, geometry=geom,
            step_index=step_index, time_s=time_s, segment_dt_s=segment_dt_s,
            case=case, series=series, model=model, mw=mw))
    zone_rows = zone_rows_for_step(
        shell_rows, step_index, time_s, case, series, segment_dt_s,
        len(item["capacities"]))
    # bulk precipitates ledger (all eight STOICH phases)
    bulk_phases = phase_map(model.bulk)
    bulk_phase_mol = {p: model.bulk_water_kg * bulk_phases[p] for p in PHASES}
    bulk_precip_row: dict[str, Any] = {
        "case": case, "series": series, "step_index": int(step_index),
        "time_s": float(time_s), "day": float(time_s) / 86400.0,
        "bulk_phases_enabled": bool(getattr(model, "bulk_phases_enabled", False)),
        "bulk_water_kg": float(model.bulk_water_kg),
        "bulk_volume_m3": float(model.bulk_volume_m3),
    }
    for p in PHASES:
        bulk_precip_row[f"bulk_phase_{PHASE_SAFE[p]}_mol"] = float(bulk_phase_mol[p])
    bulk_precip_row["bulk_total_solid_mol"] = float(sum(bulk_phase_mol.values()))
    for e in STATE_ELEMENTS:
        bulk_precip_row[f"bulk_solid_{e}_mol"] = float(sum(
            bulk_phase_mol[p] * STOICH[p].get(e, 0) for p in PHASES))
    # budgets
    all_rows = [bulk_row] + shell_rows
    initial_inv = model.initial_inventory
    feed = model.ledger.row.elements_mol
    def sum_field(rows, key):
        return float(sum(float(r[key]) for r in rows if r.get(key) is not None))
    cu_bulk = float(bulk_row["Cu_aq_mol_pop"])
    cu_pore = float(sum(float(r["Cu_aq_mol_pop"]) for r in shell_rows))
    ccp_mol = sum(float(r["phase_Chalcopyrite_alpha_mol_pop"]) for r in shell_rows)
    bn_mol = sum(float(r["phase_Bornite_alpha_mol_pop"]) for r in shell_rows)
    cc_mol = sum(float(r["phase_Chalcocite_alpha_mol_pop"]) for r in shell_rows)
    cu_metal_mol = sum(float(r["phase_Cu_element_mol_pop"]) for r in shell_rows)
    bulk_precip_cu = float(sum(
        bulk_phase_mol[p] * STOICH[p].get("Cu", 0) for p in PHASES))
    foreign_cu = float(sum(
        sum(float(r[f"phase_{PHASE_SAFE[p]}_mol_pop"]) for r in shell_rows)
        * STOICH[p].get("Cu", 0) for p in PHASES
        if p not in ("Chalcopyrite(alpha)", "Bornite(alpha)",
                     "Chalcocite(alpha)", "Cu(element)")))
    accounted_cu = (cu_bulk + cu_pore + ccp_mol + 5.0 * bn_mol + 2.0 * cc_mol
                    + cu_metal_mol + bulk_precip_cu + foreign_cu)
    initial_cu = float(initial_inv[CU_IDX])
    cu_row = {
        "case": case, "series": series, "step_index": int(step_index),
        "time_s": float(time_s), "day": float(time_s) / 86400.0,
        "initial_Cu_mol": initial_cu,
        "ledger_feed_Cu_mol": float(feed.get("Cu", 0.0)),
        "bulk_aq_Cu_mol": cu_bulk,
        "pore_aq_Cu_mol": cu_pore,
        "aqueous_Cu_mol": cu_bulk + cu_pore,
        "chalcopyrite_Cu_mol": ccp_mol,
        "bornite_Cu_mol": 5.0 * bn_mol,
        "chalcocite_Cu_mol": 2.0 * cc_mol,
        "sulfide_Cu_mol": ccp_mol + 5.0 * bn_mol + 2.0 * cc_mol,
        "Cu_metal_mol": cu_metal_mol,
        "bulk_precip_Cu_mol": bulk_precip_cu,
        "other_solid_Cu_mol": foreign_cu,
        "accounted_Cu_mol": accounted_cu,
        "unallocated_Cu_mol": initial_cu - accounted_cu,
        "relative_unallocated_Cu": (initial_cu - accounted_cu) / initial_cu if initial_cu else None,
    }
    au_bulk = float(bulk_row["Au_aq_mol_pop"])
    au_pore = float(sum(float(r["Au_aq_mol_pop"]) for r in shell_rows))
    au_shell_metal = sum(float(r["phase_Au_element_mol_pop"]) for r in shell_rows)
    au_bulk_metal = bulk_phase_mol.get("Au(element)", 0.0)
    accounted_au = au_bulk + au_pore + au_shell_metal + au_bulk_metal
    initial_au = float(initial_inv[AU_IDX])
    au_row = {
        "case": case, "series": series, "step_index": int(step_index),
        "time_s": float(time_s), "day": float(time_s) / 86400.0,
        "initial_Au_mol": initial_au,
        "ledger_feed_Au_mol": float(feed.get("Au", 0.0)),
        "bulk_aq_Au_mol": au_bulk,
        "pore_aq_Au_mol": au_pore,
        "aqueous_Au_mol": au_bulk + au_pore,
        "Au_element_shell_mol": au_shell_metal,
        "Au_element_bulk_precip_mol": au_bulk_metal,
        "other_host_Au_mol": 0.0,
        "adsorbed_Au_mol": 0.0,
        "accounted_Au_mol": accounted_au,
        "unallocated_Au_mol": initial_au - accounted_au,
        "relative_unallocated_Au": (initial_au - accounted_au) / initial_au if initial_au else None,
    }
    front = front_metric(model, shell_rows, geom_info)
    return {
        "bulk_row": bulk_row,
        "shell_rows": shell_rows,
        "zone_rows": zone_rows,
        "bulk_precip_row": bulk_precip_row,
        "cu_row": cu_row,
        "au_row": au_row,
        "front": front,
    }


def checkpoint_hash(model) -> str:
    payload = json.dumps(to_jsonable(model.checkpoint()), ensure_ascii=False,
                         sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
