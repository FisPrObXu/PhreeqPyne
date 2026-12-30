"""Floor-consistent independent transport audit with optional gross scaling.

The frozen stage-09 ``audit_coupled_transport_moving`` applies
``absolute_floor_mol`` to the global and interface residuals but compares the
per-row maximum relative residual against ``tolerance`` with no floor.  Under
``v4_refdefault`` a trace channel may be clipped at the reference trace cutoff
``negative_tolerance_mol = 1e-20``, leaving an absolute residual below the
encoded roundoff floor ``audit_floor_eps_factor * eps * initial_inventory``
while its relative residual on a tiny cell scale is large.  This version keeps
the frozen audit equations and applies the declared absolute floor consistently
to every cell row and to the corruption probe.  ``audit_tolerance`` remains the
v4 1e-6 relative default; no solver or scientific criterion is changed.

The optional v7 gross-scale normalization (environment
``PHREEQPYNE_AUDIT_SCALE_MODE``) changes only the global/interface
normalization to the nonnegative gross scale
``max(G_storage, G_source, G_flux)`` while keeping the same residual formulas,
``tolerance`` and ``absolute_floor_mol``; row residuals, the corruption probe,
candidate interface checks and single-step conservation are untouched.

Modes:
  legacy (default): identical to the frozen v4 audit; ``passed`` uses the
      canceling net-change scale (``max(|bath_change|, |particle_change|,
      |source|)`` and ``max(|bath_change|, |outer_flux|)``).
  shadow: keeps the legacy gate for ``passed`` but computes and reports the
      gross metrics; an optional JSONL trace is written when
      ``PHREEQPYNE_AUDIT_V7_LOG`` names a file.
  gross: ``passed`` uses the gross-scale global/interface limits, with the
      same row gate and floor.
"""
from __future__ import annotations

import json
import os
from math import pi
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import moving_boundary as _smb

backward_euler_transport_residual = _smb.backward_euler_transport_residual

AUDIT_SCALE_MODE_ENV = "PHREEQPYNE_AUDIT_SCALE_MODE"
AUDIT_TRACE_LOG_ENV = "PHREEQPYNE_AUDIT_V7_LOG"
AUDIT_SCALE_MODES = ("legacy", "shadow", "gross")
GROSS_SCALE_DEFINITION = (
    "G_storage = W_b*(|b_old|+|b_new|) + sum_j count_j sum_k "
    "cap_jk*(|init_jk|+|prof_jk|); G_source = sum_j count_j sum_k "
    "|source_jk|; G_flux = sum_j count_j dt_s sum_unique_faces |J_face| "
    "(internal faces once plus outer bath face once, using transported "
    "concentrations); S_gross = max(G_storage, G_source, G_flux, 1e-30); "
    "global_limit = interface_limit = tolerance*S_gross + absolute_floor_mol"
)


def _audit_scale_mode() -> str:
    raw = os.environ.get(AUDIT_SCALE_MODE_ENV, "legacy").strip().lower()
    if raw not in AUDIT_SCALE_MODES:
        raise ValueError(
            f"{AUDIT_SCALE_MODE_ENV} must be one of {AUDIT_SCALE_MODES}, got {raw!r}")
    return raw


def _gross_flux_scale_class_mol(
    *,
    faces,
    porosity,
    water_mass_kg,
    totals_after,
    bath_totals,
    bulk_water_kg: float,
    bulk_volume_m3: float,
    d_eff_m2_per_s: float,
    dt_s: float,
    interfacial_transfer_m_per_s: float | None,
    count: float,
) -> np.ndarray:
    face_arr = np.asarray(faces, dtype=float)
    phi = np.asarray(porosity, dtype=float)
    caps = np.asarray(water_mass_kg, dtype=float)
    after = np.asarray(totals_after, dtype=float)
    r3 = face_arr ** 3
    volumes = 4.0 * pi / 3.0 * np.diff(r3)
    centroids = 0.75 * np.diff(face_arr ** 4) / np.diff(r3)
    areas = 4.0 * pi * face_arr ** 2
    areas[0] = 0.0
    n = len(volumes)
    pore = phi * volumes
    c_after = caps[:, None] * after / pore[:, None]
    c_bath = bulk_water_kg * np.asarray(bath_totals, dtype=float) / bulk_volume_m3
    absolute_flux_mol = np.zeros(after.shape[1], dtype=float)
    for face in range(1, n):
        g = d_eff_m2_per_s * areas[face] / (
            centroids[face] - centroids[face - 1])
        absolute_flux_mol += np.abs(g * (c_after[face] - c_after[face - 1]))
    length = face_arr[n] - centroids[n - 1]
    if interfacial_transfer_m_per_s is not None and interfacial_transfer_m_per_s > 0.0:
        if d_eff_m2_per_s > 0.0:
            g_outer = areas[n] / (
                length / d_eff_m2_per_s + 1.0 / interfacial_transfer_m_per_s)
        else:
            g_outer = 0.0
    else:
        g_outer = d_eff_m2_per_s * areas[n] / length
    absolute_flux_mol += np.abs(g_outer * (c_after[n - 1] - c_bath))
    return count * dt_s * absolute_flux_mol


def _append_audit_trace(record: dict[str, Any]) -> None:
    path = os.environ.get(AUDIT_TRACE_LOG_ENV, "").strip()
    if not path:
        return
    target = Path(path)
    if str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with target.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _floor_array(absolute_floor_mol, m: int) -> np.ndarray:
    if absolute_floor_mol is None:
        return np.zeros(m, dtype=float)
    arr = np.asarray(absolute_floor_mol, dtype=float)
    if arr.ndim == 0:
        arr = np.full(m, float(arr))
    if (arr.shape != (m,) or not np.all(np.isfinite(arr))
            or np.any(arr < 0.0)):
        raise ValueError("absolute_floor_mol must be finite nonnegative")
    return arr


def _row_floor_metrics(result, tolerance: float, floor: np.ndarray) -> tuple[bool, float, float]:
    """Return (row_pass, floor-aware max relative, raw max relative)."""
    res = np.asarray(result.cell_residual_mol, dtype=float)
    scale = np.asarray(result.cell_scale_mol, dtype=float)
    abs_res = np.abs(res)
    limit = tolerance * scale + floor[None, :]
    row_pass = bool(np.all(abs_res <= limit))
    if tolerance > 0.0:
        eff = abs_res / (scale + floor[None, :] / tolerance)
        eff_max = float(np.max(eff)) if eff.size else 0.0
    else:
        eff_max = float("inf") if np.any(abs_res > 0.0) else 0.0
    raw_max = float(np.max(np.asarray(result.cell_relative, dtype=float))) \
        if np.asarray(result.cell_relative).size else 0.0
    return row_pass, eff_max, raw_max


def _corruption_probe_moving(*, item, active_channels, porosity,
                             d_eff_m2_per_s, dt_s, init_active, profiles_active,
                             source_active, bath_active, bulk_water_kg,
                             bulk_volume_m3, interfacial_transfer_m_per_s,
                             tolerance, floor):
    caps = np.asarray(item["capacities"], dtype=float)
    phi = np.asarray(porosity, dtype=float)
    before = np.asarray(init_active, dtype=float)
    after = np.asarray(profiles_active, dtype=float)
    source = np.asarray(source_active, dtype=float)
    if after.shape[0] < 2:
        return {"available": False, "reason": "fewer than two shells"}
    n_mol = caps[:, None] * after
    candidates = []
    for e in range(after.shape[1]):
        if np.any(after[:, e] < 0.0):
            continue
        pair_records = []
        for k in range(after.shape[0] - 1):
            donor = k if n_mol[k, e] >= n_mol[k + 1, e] else k + 1
            receiver = k + 1 if donor == k else k
            moved = 1e-3 * float(n_mol[donor, e])
            if not (moved > 0.0):
                continue
            trial = after.copy()
            trial[donor, e] -= moved / caps[donor]
            trial[receiver, e] += moved / caps[receiver]
            if np.any(trial[:, e] < 0.0):
                continue
            pair_records.append((k, donor, receiver, moved, trial))
        if pair_records:
            candidates.append((float(np.sum(n_mol[:, e])), e, pair_records))
    if not candidates:
        return {"available": False, "reason": "no positive adjacent pair"}
    _, element_index, pairs = max(candidates, key=lambda rec: rec[0])
    pair_index, donor, receiver, moved, trial = pairs[0]
    kwargs = dict(
        face_radii_m=item["faces_m"], porosity=phi.tolist(),
        water_mass_kg=caps, d_eff_m2_per_s=d_eff_m2_per_s, dt_s=dt_s,
        totals_before=before, source_mol=source,
        boundary="fixed_bath", bath_totals_before=bath_active,
        bath_water_kg=bulk_water_kg, bath_volume_m3=bulk_volume_m3,
        interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
    base = backward_euler_transport_residual(totals_after=after, **kwargs)
    corrupted = backward_euler_transport_residual(totals_after=trial, **kwargs)
    base_pass, base_eff, base_raw = _row_floor_metrics(base, tolerance, floor)
    bad_pass, bad_eff, bad_raw = _row_floor_metrics(corrupted, tolerance, floor)
    count = float(item["count"])
    base_storage = count * np.sum(caps[:, None] * (after - before), axis=0)
    corrupted_storage = count * np.sum(caps[:, None] * (trial - before), axis=0)
    storage_delta = float(np.max(np.abs(corrupted_storage - base_storage)))
    row_detected = bool(base_pass and not bad_pass)
    return {
        "available": True,
        "element": active_channels[element_index],
        "pair_shells": [pair_index, pair_index + 1],
        "donor_shell": donor,
        "receiver_shell": receiver,
        "moved_mol_one_particle": moved,
        "baseline_row_max_relative": base_raw,
        "corrupted_row_max_relative": bad_raw,
        "baseline_row_floor_aware_max_relative": base_eff,
        "corrupted_row_floor_aware_max_relative": bad_eff,
        "baseline_row_floor_passed": base_pass,
        "corrupted_row_floor_passed": bad_pass,
        "row_detected": row_detected,
        "count_weighted_storage_change_mol": storage_delta,
        "global_storage_detected": storage_delta > 1e-15 * max(
            1.0, float(np.max(np.abs(base_storage)))),
    }


def audit_coupled_transport_moving(
    *,
    classes: Sequence[dict[str, Any]],
    active_names: Sequence[str],
    active_channels: Sequence[int],
    old_bulk_active,
    new_bulk_active,
    init_by_class,
    profiles_active_by_class,
    source_by_class,
    bulk_water_kg: float,
    bulk_volume_m3: float,
    dt_s: float,
    tolerance: float = 1e-9,
    corruption_test: bool = True,
    absolute_floor_mol: float | Sequence[float] | None = None,
    interfacial_transfer_m_per_s: float | None = None,
    default_porosity: float | Sequence[float] | None = None,
    default_d_eff_m2_per_s: float | None = None,
) -> dict[str, Any]:
    mode = _audit_scale_mode()
    names = list(active_names)
    old_bath = np.asarray(old_bulk_active, dtype=float)
    new_bath = np.asarray(new_bulk_active, dtype=float)
    m = len(names)
    if old_bath.shape != (m,) or new_bath.shape != (m,):
        raise ValueError("active bath shape mismatch")
    floor = _floor_array(absolute_floor_mol, m)
    per_class = []
    bath_change = bulk_water_kg * (new_bath - old_bath)
    particle_change_total = np.zeros(m)
    source_total = np.zeros(m)
    outer_flux_total = np.zeros(m)
    particle_gross_storage_total = np.zeros(m)
    gross_source_total = np.zeros(m)
    gross_flux_total = np.zeros(m)
    corruption = None
    row_pass_all = True
    row_eff_max = 0.0
    row_raw_max = 0.0
    for j, item in enumerate(classes):
        caps = np.asarray(item["capacities"], dtype=float)
        phi = _smb._class_porosity_profile(item, len(caps), default_porosity)
        d_eff = _smb._class_diffusivity(item, default_d_eff_m2_per_s)
        init = np.asarray(init_by_class[j], dtype=float)[:, list(active_channels)]
        prof = np.asarray(profiles_active_by_class[j], dtype=float)[:, list(active_channels)]
        src = np.asarray(source_by_class[j], dtype=float)
        count = float(item["count"])
        result = backward_euler_transport_residual(
            face_radii_m=item["faces_m"], porosity=phi.tolist(),
            water_mass_kg=caps, d_eff_m2_per_s=d_eff, dt_s=dt_s,
            totals_before=init, totals_after=prof, source_mol=src,
            boundary="fixed_bath", bath_totals_before=new_bath,
            bath_water_kg=bulk_water_kg, bath_volume_m3=bulk_volume_m3,
            interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
        row_pass, row_eff, row_raw = _row_floor_metrics(result, float(tolerance), floor)
        row_pass_all = row_pass_all and row_pass
        row_eff_max = max(row_eff_max, row_eff)
        row_raw_max = max(row_raw_max, row_raw)
        particle_change = count * np.sum(caps[:, None] * (prof - init), axis=0)
        source_class = count * np.sum(src, axis=0)
        outer_flux = count * _smb._outer_flux_to_bath_moving(
            faces=item["faces_m"], porosity=phi, water_mass_kg=caps,
            totals_after=prof, bath_totals=new_bath,
            bulk_water_kg=bulk_water_kg, bulk_volume_m3=bulk_volume_m3,
            d_eff_m2_per_s=d_eff, dt_s=dt_s,
            interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
        particle_gross_storage = count * np.sum(
            caps[:, None] * (np.abs(prof) + np.abs(init)), axis=0)
        gross_source_class = count * np.sum(np.abs(src), axis=0)
        gross_flux_class = _gross_flux_scale_class_mol(
            faces=item["faces_m"], porosity=phi, water_mass_kg=caps,
            totals_after=prof, bath_totals=new_bath,
            bulk_water_kg=bulk_water_kg, bulk_volume_m3=bulk_volume_m3,
            d_eff_m2_per_s=d_eff, dt_s=dt_s,
            interfacial_transfer_m_per_s=interfacial_transfer_m_per_s,
            count=count)
        particle_change_total += particle_change
        source_total += source_class
        outer_flux_total += outer_flux
        particle_gross_storage_total += particle_gross_storage
        gross_source_total += gross_source_class
        gross_flux_total += gross_flux_class
        per_class.append({
            "name": item["name"],
            "count": count,
            "boundary": result.boundary,
            "outer_flux_to_bath_mol": outer_flux.tolist(),
            "particle_storage_change_mol": particle_change.tolist(),
            "source_mol": source_class.tolist(),
            "max_row_relative": result.max_relative,
            "max_row_floor_aware_relative": row_eff,
            "row_floor_passed": row_pass,
            "max_row_absolute_mol": result.max_absolute_mol,
            "cell_residual_mol": [list(row) for row in result.cell_residual_mol],
            "cell_relative": [list(row) for row in result.cell_relative],
            "cell_scale_mol": [list(row) for row in result.cell_scale_mol],
        })
        if corruption_test and j == 0 and corruption is None:
            corruption = _corruption_probe_moving(
                item=item, active_channels=names, porosity=phi,
                d_eff_m2_per_s=d_eff, dt_s=dt_s, init_active=init,
                profiles_active=prof, source_active=src, bath_active=new_bath,
                bulk_water_kg=bulk_water_kg, bulk_volume_m3=bulk_volume_m3,
                interfacial_transfer_m_per_s=interfacial_transfer_m_per_s,
                tolerance=float(tolerance), floor=floor)
    global_residual = bath_change + particle_change_total - source_total
    scale = np.maximum.reduce((
        np.abs(bath_change), np.abs(particle_change_total), np.abs(source_total),
        np.full(m, 1e-30)))
    global_scaled = np.abs(global_residual) / scale
    interface_residual = bath_change - outer_flux_total
    interface_scale = np.maximum.reduce((
        np.abs(bath_change), np.abs(outer_flux_total), np.full(m, 1e-30)))
    interface_scaled = np.abs(interface_residual) / interface_scale
    global_limit = tolerance * scale + floor
    interface_limit = tolerance * interface_scale + floor
    global_pass = np.abs(global_residual) <= global_limit
    interface_pass = np.abs(interface_residual) <= interface_limit
    legacy_passed = bool(row_pass_all and bool(np.all(global_pass))
                         and bool(np.all(interface_pass)))

    bath_gross_storage = bulk_water_kg * (np.abs(old_bath) + np.abs(new_bath))
    gross_storage_scale = bath_gross_storage + particle_gross_storage_total
    gross_scale = np.maximum.reduce((
        gross_storage_scale, gross_source_total, gross_flux_total,
        np.full(m, 1e-30)))
    gross_global_scaled = np.abs(global_residual) / gross_scale
    gross_interface_scaled = np.abs(interface_residual) / gross_scale
    gross_global_limit = tolerance * gross_scale + floor
    gross_interface_limit = tolerance * gross_scale + floor
    gross_global_pass = (
        np.isfinite(gross_global_scaled) & np.isfinite(gross_global_limit)
        & (np.abs(global_residual) <= gross_global_limit))
    gross_interface_pass = (
        np.isfinite(gross_interface_scaled) & np.isfinite(gross_interface_limit)
        & (np.abs(interface_residual) <= gross_interface_limit))
    gross_passed = bool(
        row_pass_all and bool(np.all(gross_global_pass))
        and bool(np.all(gross_interface_pass)))

    passed = gross_passed if mode == "gross" else legacy_passed
    active_global_scaled = gross_global_scaled if mode == "gross" else global_scaled
    active_interface_scaled = gross_interface_scaled if mode == "gross" else interface_scaled
    active_global_limit = gross_global_limit if mode == "gross" else global_limit
    active_interface_limit = gross_interface_limit if mode == "gross" else interface_limit
    active_global_pass = gross_global_pass if mode == "gross" else global_pass
    active_interface_pass = gross_interface_pass if mode == "gross" else interface_pass

    active_rows = [
        {
            "element": name,
            "bath_storage_change_mol": float(bath_change[e]),
            "particle_storage_change_mol": float(particle_change_total[e]),
            "source_mol": float(source_total[e]),
            "global_residual_mol": float(global_residual[e]),
            "global_scaled_residual": float(active_global_scaled[e]),
            "absolute_floor_mol": float(floor[e]),
            "global_limit_mol": float(active_global_limit[e]),
            "global_passed": bool(active_global_pass[e]),
            "outer_interface_flux_mol": float(outer_flux_total[e]),
            "interface_residual_mol": float(interface_residual[e]),
            "interface_scaled_residual": float(active_interface_scaled[e]),
            "interface_limit_mol": float(active_interface_limit[e]),
            "interface_passed": bool(active_interface_pass[e]),
            "legacy_global_scale_mol": float(scale[e]),
            "legacy_global_scaled_residual": float(global_scaled[e]),
            "legacy_global_limit_mol": float(global_limit[e]),
            "legacy_global_passed": bool(global_pass[e]),
            "legacy_interface_scale_mol": float(interface_scale[e]),
            "legacy_interface_scaled_residual": float(interface_scaled[e]),
            "legacy_interface_limit_mol": float(interface_limit[e]),
            "legacy_interface_passed": bool(interface_pass[e]),
            "gross_bath_storage_scale_mol": float(bath_gross_storage[e]),
            "gross_particle_storage_scale_mol": float(particle_gross_storage_total[e]),
            "gross_storage_scale_mol": float(gross_storage_scale[e]),
            "gross_source_scale_mol": float(gross_source_total[e]),
            "gross_flux_scale_mol": float(gross_flux_total[e]),
            "gross_scale_mol": float(gross_scale[e]),
            "gross_global_scaled_residual": float(gross_global_scaled[e]),
            "gross_global_limit_mol": float(gross_global_limit[e]),
            "gross_global_passed": bool(gross_global_pass[e]),
            "gross_interface_scaled_residual": float(gross_interface_scaled[e]),
            "gross_interface_limit_mol": float(gross_interface_limit[e]),
            "gross_interface_passed": bool(gross_interface_pass[e]),
        }
        for e, name in enumerate(names)
    ]
    trace_rows = [
        {
            "element": name,
            "global_residual_mol": float(global_residual[e]),
            "interface_residual_mol": float(interface_residual[e]),
            "legacy_global_scale_mol": float(scale[e]),
            "legacy_interface_scale_mol": float(interface_scale[e]),
            "legacy_global_scaled_residual": float(global_scaled[e]),
            "legacy_interface_scaled_residual": float(interface_scaled[e]),
            "legacy_global_passed": bool(global_pass[e]),
            "legacy_interface_passed": bool(interface_pass[e]),
            "gross_storage_scale_mol": float(gross_storage_scale[e]),
            "gross_source_scale_mol": float(gross_source_total[e]),
            "gross_flux_scale_mol": float(gross_flux_total[e]),
            "gross_scale_mol": float(gross_scale[e]),
            "gross_global_scaled_residual": float(gross_global_scaled[e]),
            "gross_interface_scaled_residual": float(gross_interface_scaled[e]),
            "gross_global_passed": bool(gross_global_pass[e]),
            "gross_interface_passed": bool(gross_interface_pass[e]),
        }
        for e, name in enumerate(names)
    ]
    record = {
        "schema": "stage10_audit_v7_trace_1",
        "pid": os.getpid(),
        "mode": mode,
        "tolerance": float(tolerance),
        "legacy_passed": legacy_passed,
        "gross_passed": gross_passed,
        "passed": passed,
        "row_passed": row_pass_all,
        "rescued_by_gross": bool((not legacy_passed) and gross_passed),
        "regressed_by_gross": bool(legacy_passed and (not gross_passed)),
        "legacy_global_max_scaled_residual": float(np.max(global_scaled)),
        "legacy_interface_max_scaled_residual": float(np.max(interface_scaled)),
        "gross_global_max_scaled_residual": float(np.max(gross_global_scaled)),
        "gross_interface_max_scaled_residual": float(np.max(gross_interface_scaled)),
        "gross_global_max_absolute_mol": float(np.max(np.abs(global_residual))),
        "gross_interface_max_absolute_mol": float(np.max(np.abs(interface_residual))),
        "rows": trace_rows,
    }
    _append_audit_trace(record)
    return {
        "active_names": names,
        "active_channels": [int(i) for i in active_channels],
        "n_classes": len(classes),
        "particle_counts": [float(item["count"]) for item in classes],
        "tolerance": tolerance,
        "absolute_floor_mol": [float(x) for x in floor],
        "row_floor_applied": True,
        "row_floor_definition": (
            "abs(cell_residual) <= tolerance*cell_scale + absolute_floor_mol"),
        "per_row_max_relative": row_eff_max,
        "per_row_max_raw_relative": row_raw_max,
        "per_row_max_floor_aware_relative": row_eff_max,
        "per_row_floor_passed": row_pass_all,
        "global_max_scaled_residual": float(np.max(active_global_scaled)),
        "legacy_global_max_scaled_residual": float(np.max(global_scaled)),
        "gross_global_max_scaled_residual": float(np.max(gross_global_scaled)),
        "global_max_absolute_mol": float(np.max(np.abs(global_residual))),
        "interface_max_scaled_residual": float(np.max(active_interface_scaled)),
        "legacy_interface_max_scaled_residual": float(np.max(interface_scaled)),
        "gross_interface_max_scaled_residual": float(np.max(gross_interface_scaled)),
        "interface_max_absolute_mol": float(np.max(np.abs(interface_residual))),
        "audit_mode": mode,
        "scale_mode": mode,
        "legacy_passed": legacy_passed,
        "gross_passed": gross_passed,
        "passed": passed,
        "gross_scale_definition": GROSS_SCALE_DEFINITION,
        "gross_max_storage_scale_mol": float(np.max(gross_storage_scale)),
        "gross_max_source_scale_mol": float(np.max(gross_source_total)),
        "gross_max_flux_scale_mol": float(np.max(gross_flux_total)),
        "gross_max_scale_mol": float(np.max(gross_scale)),
        "per_class": per_class,
        "active_rows": active_rows,
        "corruption_test": corruption,
    }


def install_v4_transport_audit() -> None:
    """Install this audit in the frozen stage-09 module for this process."""
    _smb.audit_coupled_transport_moving = audit_coupled_transport_moving
