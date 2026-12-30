"""Independent audit of a real coupled transport step.

The audit evaluates the native backward-Euler equation on the actual transported
profiles, sources, class counts and shared finite-bath concentrations.  It also
checks global storage closure and the count-weighted outer interface flux, and
exposes an adjacent equal-and-opposite corruption test that global closure cannot
see but per-row residuals must detect.
"""
from __future__ import annotations

from math import pi
from typing import Any, Sequence

import numpy as np

from phreeqpyne.particle.transport_residual import backward_euler_transport_residual


def _class_geometry(face_radii_m):
    faces = np.asarray(face_radii_m, dtype=float)
    r3 = faces ** 3
    volumes = 4.0 * pi / 3.0 * np.diff(r3)
    centroids = 0.75 * np.diff(faces ** 4) / np.diff(r3)
    outer_radius = float(faces[-1])
    outer_area = 4.0 * pi * outer_radius ** 2
    outer_distance = outer_radius - float(centroids[-1])
    return volumes, centroids, outer_radius, outer_area, outer_distance


def _outer_conductance(outer_area, outer_distance, d_eff_m2_per_s,
                       interfacial_transfer_m_per_s):
    if interfacial_transfer_m_per_s is not None and interfacial_transfer_m_per_s > 0.0:
        if d_eff_m2_per_s <= 0.0:
            return 0.0
        return outer_area / (outer_distance / d_eff_m2_per_s
                             + 1.0 / interfacial_transfer_m_per_s)
    return d_eff_m2_per_s * outer_area / outer_distance


def _outer_flux_to_bath(*, faces, porosity, water_mass_kg, totals_after,
                        bath_totals, bulk_water_kg, bulk_volume_m3,
                        d_eff_m2_per_s, dt_s,
                        interfacial_transfer_m_per_s=None):
    volumes, centroids, outer_radius, outer_area, outer_distance = _class_geometry(faces)
    n = len(volumes)
    pore = porosity * volumes
    c_outer = water_mass_kg[-1] * np.asarray(totals_after[-1], dtype=float) / pore[-1]
    c_bath = bulk_water_kg * np.asarray(bath_totals, dtype=float) / bulk_volume_m3
    g_outer = _outer_conductance(
        outer_area, outer_distance, d_eff_m2_per_s, interfacial_transfer_m_per_s)
    return dt_s * g_outer * (c_outer - c_bath)


def _corruption_probe(*, item: dict[str, Any], active_channels, porosity,
                      d_eff_m2_per_s, dt_s, init_active, profiles_active,
                      source_active, bath_active, bulk_water_kg, bulk_volume_m3,
                      interfacial_transfer_m_per_s=None):
    caps = np.asarray(item["capacities"], dtype=float)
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
    _, element_index, pairs = max(candidates, key=lambda item: item[0])
    pair_index, donor, receiver, moved, trial = pairs[0]
    base = backward_euler_transport_residual(
        face_radii_m=item["faces_m"], porosity=[porosity] * after.shape[0],
        water_mass_kg=caps, d_eff_m2_per_s=d_eff_m2_per_s, dt_s=dt_s,
        totals_before=before, totals_after=after, source_mol=source,
        boundary="fixed_bath", bath_totals_before=bath_active,
        bath_water_kg=bulk_water_kg, bath_volume_m3=bulk_volume_m3,
        interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
    corrupted = backward_euler_transport_residual(
        face_radii_m=item["faces_m"], porosity=[porosity] * after.shape[0],
        water_mass_kg=caps, d_eff_m2_per_s=d_eff_m2_per_s, dt_s=dt_s,
        totals_before=before, totals_after=trial, source_mol=source,
        boundary="fixed_bath", bath_totals_before=bath_active,
        bath_water_kg=bulk_water_kg, bath_volume_m3=bulk_volume_m3,
        interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
    count = float(item["count"])
    base_storage = count * np.sum(caps[:, None] * (after - before), axis=0)
    corrupted_storage = count * np.sum(caps[:, None] * (trial - before), axis=0)
    storage_delta = float(np.max(np.abs(corrupted_storage - base_storage)))
    return {
        "available": True,
        "element": active_channels[element_index],
        "pair_shells": [pair_index, pair_index + 1],
        "donor_shell": donor,
        "receiver_shell": receiver,
        "moved_mol_one_particle": moved,
        "baseline_row_max_relative": base.max_relative,
        "corrupted_row_max_relative": corrupted.max_relative,
        "row_detected": corrupted.max_relative > max(base.max_relative * 10.0, 1e-8),
        "count_weighted_storage_change_mol": storage_delta,
        "global_storage_detected": storage_delta > 1e-15 * max(1.0, float(np.max(np.abs(base_storage)))),
    }


def audit_coupled_transport(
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
    porosity: float,
    d_eff_m2_per_s: float,
    dt_s: float,
    tolerance: float = 1e-9,
    corruption_test: bool = True,
    absolute_floor_mol: float | Sequence[float] | None = None,
    interfacial_transfer_m_per_s: float | None = None,
) -> dict[str, Any]:
    """Audit every active channel row and global closure on a real step.

    ``absolute_floor_mol`` is an optional per-element additive tolerance in
    system moles for the global and interface closure checks only.  ``None``
    preserves the original behaviour (zero floor).  Row residuals remain
    purely relative unless the caller inspects the exposed absolute rows.
    """
    names = list(active_names)
    old_bath = np.asarray(old_bulk_active, dtype=float)
    new_bath = np.asarray(new_bulk_active, dtype=float)
    m = len(names)
    if old_bath.shape != (m,) or new_bath.shape != (m,):
        raise ValueError("active bath shape mismatch")
    if absolute_floor_mol is None:
        floor = np.zeros(m, dtype=float)
    else:
        floor = np.asarray(absolute_floor_mol, dtype=float)
        if floor.ndim == 0:
            floor = np.full(m, float(floor))
        if (floor.shape != (m,) or not np.all(np.isfinite(floor))
                or np.any(floor < 0.0)):
            raise ValueError("absolute_floor_mol must be finite nonnegative")
    per_class = []
    bath_change = bulk_water_kg * (new_bath - old_bath)
    particle_change_total = np.zeros(m)
    source_total = np.zeros(m)
    outer_flux_total = np.zeros(m)
    corruption = None
    for j, item in enumerate(classes):
        caps = np.asarray(item["capacities"], dtype=float)
        init = np.asarray(init_by_class[j], dtype=float)[:, list(active_channels)]
        prof = np.asarray(profiles_active_by_class[j], dtype=float)[:, list(active_channels)]
        src = np.asarray(source_by_class[j], dtype=float)
        count = float(item["count"])
        result = backward_euler_transport_residual(
            face_radii_m=item["faces_m"], porosity=[porosity] * len(caps),
            water_mass_kg=caps, d_eff_m2_per_s=d_eff_m2_per_s, dt_s=dt_s,
            totals_before=init, totals_after=prof, source_mol=src,
            boundary="fixed_bath", bath_totals_before=new_bath,
            bath_water_kg=bulk_water_kg, bath_volume_m3=bulk_volume_m3,
            interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
        particle_change = count * np.sum(caps[:, None] * (prof - init), axis=0)
        source_class = count * np.sum(src, axis=0)
        outer_flux = count * _outer_flux_to_bath(
            faces=item["faces_m"], porosity=porosity, water_mass_kg=caps,
            totals_after=prof, bath_totals=new_bath,
            bulk_water_kg=bulk_water_kg, bulk_volume_m3=bulk_volume_m3,
            d_eff_m2_per_s=d_eff_m2_per_s, dt_s=dt_s,
            interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
        particle_change_total += particle_change
        source_total += source_class
        outer_flux_total += outer_flux
        per_class.append({
            "name": item["name"],
            "count": count,
            "boundary": result.boundary,
            "outer_flux_to_bath_mol": outer_flux.tolist(),
            "particle_storage_change_mol": particle_change.tolist(),
            "source_mol": source_class.tolist(),
            "max_row_relative": result.max_relative,
            "max_row_absolute_mol": result.max_absolute_mol,
            "cell_residual_mol": [list(row) for row in result.cell_residual_mol],
            "cell_relative": [list(row) for row in result.cell_relative],
        })
        if corruption_test and j == 0 and corruption is None:
            corruption = _corruption_probe(
                item=item, active_channels=names, porosity=porosity,
                d_eff_m2_per_s=d_eff_m2_per_s, dt_s=dt_s, init_active=init,
                profiles_active=prof, source_active=src, bath_active=new_bath,
                bulk_water_kg=bulk_water_kg, bulk_volume_m3=bulk_volume_m3,
                interfacial_transfer_m_per_s=interfacial_transfer_m_per_s)
    global_residual = bath_change + particle_change_total - source_total
    scale = np.maximum.reduce((
        np.abs(bath_change), np.abs(particle_change_total), np.abs(source_total),
        np.full(m, 1e-30)))
    global_scaled = np.abs(global_residual) / scale
    interface_residual = bath_change - outer_flux_total
    interface_scale = np.maximum.reduce((
        np.abs(bath_change), np.abs(outer_flux_total), np.full(m, 1e-30)))
    interface_scaled = np.abs(interface_residual) / interface_scale
    row_max = max((item["max_row_relative"] for item in per_class), default=0.0)
    global_limit = tolerance * scale + floor
    interface_limit = tolerance * interface_scale + floor
    global_pass = np.abs(global_residual) <= global_limit
    interface_pass = np.abs(interface_residual) <= interface_limit
    passed = bool(
        row_max <= tolerance
        and bool(np.all(global_pass))
        and bool(np.all(interface_pass))
    )
    active_rows = [
        {
            "element": name,
            "bath_storage_change_mol": float(bath_change[e]),
            "particle_storage_change_mol": float(particle_change_total[e]),
            "source_mol": float(source_total[e]),
            "global_residual_mol": float(global_residual[e]),
            "global_scaled_residual": float(global_scaled[e]),
            "absolute_floor_mol": float(floor[e]),
            "global_limit_mol": float(global_limit[e]),
            "global_passed": bool(global_pass[e]),
            "outer_interface_flux_mol": float(outer_flux_total[e]),
            "interface_residual_mol": float(interface_residual[e]),
            "interface_scaled_residual": float(interface_scaled[e]),
            "interface_limit_mol": float(interface_limit[e]),
            "interface_passed": bool(interface_pass[e]),
        }
        for e, name in enumerate(names)
    ]
    return {
        "active_names": names,
        "active_channels": [int(i) for i in active_channels],
        "n_classes": len(classes),
        "particle_counts": [float(item["count"]) for item in classes],
        "tolerance": tolerance,
        "absolute_floor_mol": [float(x) for x in floor],
        "per_row_max_relative": row_max,
        "global_max_scaled_residual": float(np.max(global_scaled)),
        "global_max_absolute_mol": float(np.max(np.abs(global_residual))),
        "interface_max_scaled_residual": float(np.max(interface_scaled)),
        "interface_max_absolute_mol": float(np.max(np.abs(interface_residual))),
        "per_class": per_class,
        "active_rows": active_rows,
        "corruption_test": corruption,
        "passed": passed,
    }
