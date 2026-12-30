"""Independent per-cell residual of the native backward-Euler transport equation.

This module evaluates the discretised equation that the ICDR kernel solves; it
never solves a step and never changes a state.  For shell ``i`` and element ``e``
the residual is, in mol,

    R[i,e] = (N[i,e]^new - N[i,e]^old - S[i,e])
             + dt * sum_faces g_f * (c[i,e]^new - c[neighbour,e]^new)

where ``N = water_mass_kg * totals``, ``V_pore = porosity * shell_volume``,
``c = N / V_pore`` and ``g = D_eff * face_area / node_distance``.  The outer
neighbour is absent for a closed boundary, the prescribed bath concentration
for a fixed bath and the updated bath concentration for a finite bath.  The
finite-bath reservoir adds one row with the same storage-plus-flux form.

Rows are normalised by the largest absolute term in that row (storage before,
storage after, source or absolute face flux), with a ``1e-30 mol`` floor.  This
is an original-equation per-row residual, not the global closure difference.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi
from typing import Sequence

import numpy as np

BOUNDARIES = ("closed", "fixed_bath", "finite_bath")


@dataclass(frozen=True)
class TransportResidual:
    boundary: str
    n_shells: int
    n_elements: int
    cell_residual_mol: tuple[tuple[float, ...], ...]
    cell_scale_mol: tuple[tuple[float, ...], ...]
    cell_relative: tuple[tuple[float, ...], ...]
    bath_residual_mol: tuple[float, ...] | None
    bath_scale_mol: tuple[float, ...] | None
    bath_relative: tuple[float, ...] | None
    max_relative: float
    max_absolute_mol: float


def _array(value, shape: tuple[int, ...], name: str, *, nonnegative: bool) -> np.ndarray:
    out = np.asarray(value, dtype=float)
    if out.shape != shape or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    if nonnegative and np.any(out < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return out


def _geometry(face_radii_m, porosity, water_mass_kg):
    faces = np.asarray(face_radii_m, dtype=float)
    if (faces.ndim != 1 or len(faces) < 2 or not np.all(np.isfinite(faces))
            or faces[0] != 0.0 or not np.all(np.diff(faces) > 0.0)):
        raise ValueError("face radii must increase from zero")
    n = len(faces) - 1
    phi = _array(porosity, (n,), "porosity", nonnegative=False)
    if np.any(phi <= 0.0) or np.any(phi > 1.0):
        raise ValueError("porosity must be in (0, 1]")
    water = _array(water_mass_kg, (n,), "water_mass_kg", nonnegative=False)
    if np.any(water <= 0.0):
        raise ValueError("water_mass_kg must be positive")
    r3 = faces ** 3
    volumes = 4.0 * pi / 3.0 * np.diff(r3)
    centroids = 0.75 * np.diff(faces ** 4) / np.diff(r3)
    areas = 4.0 * pi * faces ** 2
    areas[0] = 0.0
    return faces, volumes, centroids, areas, phi, water


def backward_euler_transport_residual(
    *,
    face_radii_m: Sequence[float],
    porosity: Sequence[float],
    water_mass_kg: Sequence[float],
    d_eff_m2_per_s: float,
    dt_s: float,
    totals_before: Sequence[Sequence[float]],
    totals_after: Sequence[Sequence[float]],
    source_mol: Sequence[Sequence[float]] | None = None,
    boundary: str = "closed",
    bath_totals_before: Sequence[float] | None = None,
    bath_totals_after: Sequence[float] | None = None,
    bath_water_kg: float | None = None,
    bath_volume_m3: float | None = None,
    interfacial_transfer_m_per_s: float | None = None,
) -> TransportResidual:
    if boundary not in BOUNDARIES:
        raise ValueError("unknown boundary mode")
    if not isfinite(d_eff_m2_per_s) or d_eff_m2_per_s < 0.0:
        raise ValueError("d_eff_m2_per_s must be finite and nonnegative")
    if interfacial_transfer_m_per_s is not None:
        if not isfinite(interfacial_transfer_m_per_s) or interfacial_transfer_m_per_s < 0.0:
            raise ValueError("interfacial_transfer_m_per_s must be finite and nonnegative")
    if not isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    faces, volumes, centroids, areas, phi, water = _geometry(
        face_radii_m, porosity, water_mass_kg)
    n = len(volumes)
    if boundary == "closed":
        if any(x is not None for x in (bath_totals_before, bath_totals_after,
                                       bath_water_kg, bath_volume_m3)):
            raise ValueError("closed boundary takes no bath data")
    elif not (isfinite(bath_water_kg) and bath_water_kg > 0.0
              and isfinite(bath_volume_m3) and bath_volume_m3 > 0.0):
        raise ValueError("bath water mass and volume must be positive")

    probe = np.asarray(totals_before, dtype=float)
    if probe.ndim != 2 or probe.shape[0] != n:
        raise ValueError("totals must have shape (n_shells, n_elements)")
    m = probe.shape[1]
    if m < 1:
        raise ValueError("at least one element is required")
    shape = (n, m)
    before = _array(totals_before, shape, "totals_before", nonnegative=True)
    after = _array(totals_after, shape, "totals_after", nonnegative=True)
    source = (np.zeros(shape) if source_mol is None
              else _array(source_mol, shape, "source_mol", nonnegative=False))

    if boundary == "closed":
        bath_before = bath_after = None
        c_bath = None
    else:
        bath_before = _array(bath_totals_before, (m,), "bath_totals_before", nonnegative=True)
        if boundary == "fixed_bath":
            if bath_totals_after is not None:
                raise ValueError("fixed bath takes only its prescribed totals")
            bath_after = None
            c_bath = bath_water_kg * bath_before / bath_volume_m3
        else:
            bath_after = _array(bath_totals_after, (m,), "bath_totals_after", nonnegative=True)
            c_bath = bath_water_kg * bath_after / bath_volume_m3

    pore = phi * volumes
    c_before = water[:, None] * before / pore[:, None]
    c_after = water[:, None] * after / pore[:, None]
    N_before = water[:, None] * before
    N_after = water[:, None] * after
    g = np.zeros(n + 1)
    for face in range(1, n):
        g[face] = d_eff_m2_per_s * areas[face] / (centroids[face] - centroids[face - 1])
    g_outer = 0.0
    if boundary != "closed":
        length = faces[n] - centroids[n - 1]
        if interfacial_transfer_m_per_s is not None and interfacial_transfer_m_per_s > 0.0:
            if d_eff_m2_per_s > 0.0:
                g_outer = areas[n] / (
                    length / d_eff_m2_per_s + 1.0 / interfacial_transfer_m_per_s)
            else:
                g_outer = 0.0
        else:
            g_outer = d_eff_m2_per_s * areas[n] / length

    residual = np.zeros(shape)
    scale = np.zeros(shape)
    for i in range(n):
        flux = np.zeros(m)
        flux_abs = np.zeros(m)
        if i > 0:
            face_flux = g[i] * (c_after[i] - c_after[i - 1])
            flux += face_flux
            flux_abs += dt_s * np.abs(face_flux)
        if i < n - 1:
            face_flux = g[i + 1] * (c_after[i] - c_after[i + 1])
            flux += face_flux
            flux_abs += dt_s * np.abs(face_flux)
        elif boundary != "closed":
            face_flux = g_outer * (c_after[i] - c_bath)
            flux += face_flux
            flux_abs += dt_s * np.abs(face_flux)
        residual[i] = N_after[i] - N_before[i] - source[i] + dt_s * flux
        scale[i] = np.maximum.reduce((
            np.abs(N_after[i]), np.abs(N_before[i]), np.abs(source[i]),
            flux_abs, np.full(m, 1e-30)))
    relative = np.abs(residual) / scale

    bath_residual = bath_scale = bath_relative = None
    if boundary == "finite_bath":
        N_bath_before = bath_water_kg * bath_before
        N_bath_after = bath_water_kg * bath_after
        pooled = g_outer * (c_bath - c_after[n - 1])
        bath_residual = N_bath_after - N_bath_before + dt_s * pooled
        bath_scale = np.maximum.reduce((
            np.abs(N_bath_after), np.abs(N_bath_before),
            dt_s * np.abs(pooled), np.full(m, 1e-30)))
        bath_relative = np.abs(bath_residual) / bath_scale

    maxima = [float(np.max(relative)), float(np.max(np.abs(residual)))]
    if bath_relative is not None:
        maxima[0] = max(maxima[0], float(np.max(bath_relative)))
        maxima[1] = max(maxima[1], float(np.max(np.abs(bath_residual))))
    return TransportResidual(
        boundary=boundary, n_shells=n, n_elements=m,
        cell_residual_mol=tuple(tuple(float(x) for x in row) for row in residual),
        cell_scale_mol=tuple(tuple(float(x) for x in row) for row in scale),
        cell_relative=tuple(tuple(float(x) for x in row) for row in relative),
        bath_residual_mol=None if bath_residual is None else tuple(float(x) for x in bath_residual),
        bath_scale_mol=None if bath_scale is None else tuple(float(x) for x in bath_scale),
        bath_relative=None if bath_relative is None else tuple(float(x) for x in bath_relative),
        max_relative=maxima[0], max_absolute_mol=maxima[1],
    )
