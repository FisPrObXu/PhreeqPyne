"""Stage-09 conservative moving-boundary extension of the coupled vessel.

Stage-09 module: it subclasses the archived stage-05 vessel.  The coupled
transport/reaction step was originally the frozen ``CoupledVessel.step`` body
with two changes: the independent transport audit receives the live per-shell
porosity and per-class scalar diffusivity actually configured on each native
kernel, and a conservative geometry update (morph) runs after the
transport/reaction step has been committed.  Any morph failure restores the
complete pre-step state (geometry, capacities, kernels, bulk water/volume,
morph ledgers) and raises ``StepRejected`` so the runner's existing bisection
retries the step.  The versioned bath_gold v1h/v1i protocol later added the
same bulk gold hook to both the shared ``CoupledVessel.step`` and this
subclass, so the shared module is no longer byte-frozen at its v1h baseline.

Historical v1h provenance (recorded before the versioned bath-gold hooks):
  - ``src/phreeqpyne/particle/coupled_vessel.py``
    sha256 0661a9c7a0b9e2ffd8bbdb5931bd601330697dce5d799fa486e2916deef9ee33
  - ``src/phreeqpyne/particle/step_audit.py``
    sha256 adb9365063dff396686b46ff0ff9e4abc3181eb18c84d19b80dac8647921c97f
  - ``src/phreeqpyne/particle/transport_residual.py`` (imported unchanged)
  - ``outputs/pyneral_stage5_v1/stage5_core.py``
    sha256 3790fa50f68d32858bd50732b794e9fee76228969280f365f7f105e662825af1

Morph rule (pre-registered before any run, see TASK_LEDGER_CN.md section 1.1):
  * per shell, solid volume ``V_s,k`` = molar volumes of all eight phases
    (five from the stage-06 molar-volume CSV, three nominal-density screening
    proxies: Chalcocite(alpha) 5.6, Au(element) 19.3, Cu(element) 8.96 g/cm^3)
    plus inaccessible inert hematite;
  * "fill pore first, then grow outward":
    ``V_occ,k = max(V_occ0,k, V_s,k/(1-porosity_min))``,
    ``V_p,k = V_occ,k - V_s,k``, ``phi_k = V_p,k/V_occ,k``,
    cumulative faces ``F_k = (3/(4*pi) * sum_{i<=k} V_occ,i)^(1/3)``.
    ``V_occ0`` is the initial template shell envelope (no collapse below it).
  * capacity transfer: ``cap_k = rho_w * V_p,k * water_scale``; kernel
    porosity ``phi_k * water_scale``.  Released pore water ``delta_k > 0``
    (``delta = cap_old - cap_new``) moves its dissolved load to the bulk at
    the old pore-water concentration; imbibition ``delta_k < 0`` is filled
    from the bulk at the bulk concentration (no new water is invented, and
    the morph step is rejected when bulk water is insufficient).  The shell
    phase molalities are rescaled by ``cap_old/cap_new`` so solid moles per
    particle are unchanged while aqueous concentrations stay as defined.
    All 13 channels (8 elements, H, O, split charge, water) are mixed with
    the same exact-conservation formula and the complete per-particle
    inventory change is independently checked against ``closure_tol``.
  * diffusion: the primary scenario keeps the template scalar ``D_eff``; the
    declared Archie-style sensitivity uses one series-resistance equivalent
    scalar ``D_eq = sum(dr) / sum(dr/D_k)`` with
    ``D_k = D0 * (phi_eff,k/phi_eff,0)^m`` (the native kernel supports only
    one scalar diffusivity, not per-shell diffusivity).
"""
from __future__ import annotations

import copy
import csv
import dataclasses
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .vessel import Stage5Vessel  # noqa: E402
from . import phase_kinetics as s10pk  # noqa: E402
from . import bath_gold as s10bg  # noqa: E402
from . import bath_gold_rate as s10bgr  # noqa: E402
from phreeqpyne.icdr.linked import (  # noqa: E402
    CHANNELS, CHANNEL_UNITS, ELEMENTS, STOICH, ChemicalState, phase_amounts,
)
from phreeqpyne.icdr.native import SphericalDiffusion  # noqa: E402
from phreeqpyne.icdr.targeted_coupling import trial_phase_state  # noqa: E402
from phreeqpyne.particle.coupled_vessel import (  # noqa: E402
    ACTIVE, ACTIVE_NAMES, CANDIDATE_VERSIONS, MATRIX, PHASES, phase_vector,
)
from phreeqpyne.particle.geometry import ClassGeometry  # noqa: E402
from phreeqpyne.particle.step_audit import (  # noqa: E402
    _class_geometry, _outer_conductance,
)
from phreeqpyne.particle.transport_residual import (  # noqa: E402
    backward_euler_transport_residual,
)
from phreeqpyne.particle.vessel import (  # noqa: E402
    ELEMENT_CHANNELS, N_CHANNELS, StepRejected,
)

# Read-only provenance recorded for auditability of the copied step body.
COUPLED_VESSEL_SHA256 = (
    "0661a9c7a0b9e2ffd8bbdb5931bd601330697dce5d799fa486e2916deef9ee33")
STEP_AUDIT_SHA256 = (
    "adb9365063dff396686b46ff0ff9e4abc3181eb18c84d19b80dac8647921c97f")

from ..runtime import RESOURCES
DEFAULT_MOLAR_VOLUME_CSV = RESOURCES / "mineral_molar_volume_framework.csv"
CSV_MOLAR_VOLUME_PHASES = (
    "Hematite", "Magnetite", "Pyrite", "Chalcopyrite(alpha)", "Bornite(alpha)")
NOMINAL_DENSITY_PROXIES_G_CM3 = {
    "Chalcocite(alpha)": (5.6, {"Cu": 2.0, "S": 1.0}),
    "Au(element)": (19.3, {"Au": 1.0}),
    "Cu(element)": (8.96, {"Cu": 1.0}),
}
GEOMETRY_TUPLE_FIELDS = (
    "faces_m", "shell_volume_m3", "shell_volume_fraction",
    "shell_pore_volume_m3", "shell_water_kg", "shell_hem_mol",
)
PROXY_NOTE = (
    "nominal ambient-density molar volume screening proxy (not a calibrated "
    "240 C thermodynamic data); same convention as the stage-08 capacity audit")


# ---------------------------------------------------------------------------
# Molar volumes
# ---------------------------------------------------------------------------
def load_molar_volumes(csv_path: Path | str | None = None,
                       atomic_g_mol: dict[str, float] | None = None
                       ) -> tuple[dict[str, float], dict[str, Any]]:
    """Return phase molar volumes in m^3/mol for all eight STOICH phases."""
    import hashlib

    path = Path(csv_path) if csv_path is not None else DEFAULT_MOLAR_VOLUME_CSV
    if not path.is_file():
        raise RuntimeError(f"missing stage-06 molar volume table: {path}")
    if not atomic_g_mol:
        raise ValueError("atomic_g_mol is required for the nominal-density proxies")
    csv_rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            csv_rows[row["phase"]] = row
    missing = [p for p in CSV_MOLAR_VOLUME_PHASES if p not in csv_rows]
    if missing:
        raise RuntimeError(f"molar volume CSV lacks phases: {missing}")
    mv_cm3: dict[str, float] = {}
    rows_used: dict[str, dict[str, Any]] = {}
    for phase in CSV_MOLAR_VOLUME_PHASES:
        row = csv_rows[phase]
        value = float(row["molar_volume_cm3_per_mol"])
        if not (math.isfinite(value) and value > 0.0):
            raise RuntimeError(f"invalid molar volume for {phase}: {value}")
        mv_cm3[phase] = value
        rows_used[phase] = {
            "formula": row.get("formula"),
            "ambient_reference_density_g_cm3": float(
                row.get("ambient_reference_density_g_cm3", "nan")),
            "molar_volume_cm3_per_mol": value,
            "source": "stage-06 mineral_molar_volume_framework.csv",
        }
    proxies: dict[str, dict[str, Any]] = {}
    for phase, (density, formula) in NOMINAL_DENSITY_PROXIES_G_CM3.items():
        molar_mass = 0.0
        for element, n in formula.items():
            if element not in atomic_g_mol:
                raise ValueError(f"atomic mass missing for {element}")
            molar_mass += float(atomic_g_mol[element]) * float(n)
        value = molar_mass / float(density)
        mv_cm3[phase] = value
        proxies[phase] = {
            "formula": formula,
            "molar_mass_g_mol": molar_mass,
            "nominal_density_g_cm3": float(density),
            "molar_volume_cm3_per_mol": value,
            "source": PROXY_NOTE,
        }
    missing_all = [p for p in PHASES if p not in mv_cm3]
    if missing_all:
        raise RuntimeError(f"molar volumes missing for STOICH phases: {missing_all}")
    mv_m3 = {p: mv_cm3[p] * 1e-6 for p in PHASES}
    meta = {
        "units": "m3_per_mol",
        "csv_path": str(path.resolve()),
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "csv_phases": rows_used,
        "nominal_density_proxies": proxies,
        "molar_volumes_cm3_per_mol": {p: mv_cm3[p] for p in PHASES},
        "molar_volumes_m3_per_mol": dict(mv_m3),
        "note": ("five phases from the stage-06 ambient reference density table; "
                 "Chalcocite(alpha)/Au(element)/Cu(element) are nominal-density "
                 "screening proxies; ambient proxies, not corrected to 240 C"),
    }
    return mv_m3, meta


# ---------------------------------------------------------------------------
# Pure morph arithmetic (unit-testable without any chemistry engine)
# ---------------------------------------------------------------------------
def shell_envelope_update(solid_volume_m3: Sequence[float],
                          initial_envelope_m3: Sequence[float],
                          porosity_min: float) -> dict[str, np.ndarray]:
    """Fill-pore-first envelope rule with cumulative spherical faces."""
    solid = np.asarray(solid_volume_m3, dtype=float)
    initial = np.asarray(initial_envelope_m3, dtype=float)
    if solid.ndim != 1 or solid.size == 0 or solid.shape != initial.shape:
        raise ValueError("solid and initial envelope volumes must be equal 1-D vectors")
    if not (isinstance(porosity_min, float) and math.isfinite(porosity_min)
            and 0.0 < porosity_min < 1.0):
        raise ValueError("porosity_min must be finite in (0, 1)")
    if not np.all(np.isfinite(solid)) or np.any(solid < 0.0):
        raise ValueError("solid volumes must be finite and nonnegative")
    if not np.all(np.isfinite(initial)) or np.any(initial <= 0.0):
        raise ValueError("initial envelope volumes must be finite and positive")
    envelope = np.maximum(initial, solid / (1.0 - porosity_min))
    pore = envelope - solid
    if not np.all(pore > 0.0):
        raise RuntimeError("nonpositive pore volume in envelope update")
    phi = pore / envelope
    cumulative = np.cumsum(envelope)
    faces = np.empty(envelope.size + 1, dtype=float)
    faces[0] = 0.0
    faces[1:] = (3.0 * cumulative / (4.0 * math.pi)) ** (1.0 / 3.0)
    if not np.all(np.isfinite(faces)) or np.any(np.diff(faces) <= 0.0):
        raise RuntimeError("non-increasing envelope faces")
    return {
        "envelope_volume_m3": envelope,
        "pore_volume_m3": pore,
        "porosity": phi,
        "faces_m": faces,
    }


def advanced_class_geometry(geometry: ClassGeometry,
                            solid_volume_m3: Sequence[float],
                            initial_envelope_m3: Sequence[float],
                            porosity_min: float,
                            water_density_kg_m3: float) -> tuple[ClassGeometry, dict[str, np.ndarray]]:
    """Return the morphed ClassGeometry and the raw envelope update arrays."""
    solid = np.asarray(solid_volume_m3, dtype=float)
    if len(geometry.faces_m) - 1 != solid.size:
        raise ValueError("solid volume vector does not match shell count")
    if not (math.isfinite(water_density_kg_m3) and water_density_kg_m3 > 0.0):
        raise ValueError("invalid water density")
    update = shell_envelope_update(solid, initial_envelope_m3, porosity_min)
    envelope = update["envelope_volume_m3"]
    pore = update["pore_volume_m3"]
    faces = update["faces_m"]
    total_env = float(np.sum(envelope))
    total_solid = float(np.sum(solid))
    if not (total_env > 0.0 and total_solid >= 0.0):
        raise RuntimeError("invalid morphed particle volumes")
    geom = dataclasses.replace(
        geometry,
        particle_volume_m3=total_env,
        solid_volume_fraction=total_solid / total_env,
        particle_solid_volume_m3=total_solid,
        radius_m=float(faces[-1]),
        faces_m=tuple(float(x) for x in faces),
        shell_volume_m3=tuple(float(x) for x in envelope),
        shell_volume_fraction=tuple(float(x / total_env) for x in envelope),
        shell_pore_volume_m3=tuple(float(x) for x in pore),
        shell_water_kg=tuple(float(water_density_kg_m3 * x) for x in pore),
    )
    return geom, update


def shell_capacity_exchange(caps_old: Sequence[float],
                            caps_new: Sequence[float],
                            aqueous_old: Sequence[Sequence[float]],
                            bulk_old: Sequence[float]) -> dict[str, Any]:
    """Conservative pore-water transfer for changed shell capacities.

    ``delta = caps_old - caps_new`` > 0 releases pore water to the bulk at the
    old pore-water concentration; delta < 0 fills the new pore volume from the
    bulk at the bulk concentration.  ``transfer`` is the net channel transfer
    from a shell to the bulk (same units as ``caps * aqueous``); shell content
    change equals ``-transfer`` for every channel by construction.
    """
    old = np.asarray(caps_old, dtype=float)
    new = np.asarray(caps_new, dtype=float)
    a_old = np.asarray(aqueous_old, dtype=float)
    b = np.asarray(bulk_old, dtype=float)
    if old.ndim != 1 or new.shape != old.shape or old.size == 0:
        raise ValueError("invalid capacity vectors")
    if a_old.shape != (old.size, N_CHANNELS) or b.shape != (N_CHANNELS,):
        raise ValueError("aqueous/bulk shape mismatch")
    for arr, name in ((old, "caps_old"), (new, "caps_new")):
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError(f"{name} must be finite and positive")
    if not np.all(np.isfinite(a_old)) or np.any(a_old < 0.0):
        raise ValueError("aqueous_old must be finite and nonnegative")
    if not np.all(np.isfinite(b)) or np.any(b < 0.0):
        raise ValueError("bulk_old must be finite and nonnegative")
    delta = old - new
    absorb = np.minimum(delta, 0.0)
    release = np.maximum(delta, 0.0)
    a_new = a_old.copy()
    absorbing = absorb < 0.0
    if np.any(absorbing):
        a_new[absorbing] = (
            old[absorbing, None] * a_old[absorbing]
            + (-absorb[absorbing])[:, None] * b[None, :]
        ) / new[absorbing, None]
    transfer = np.zeros_like(a_old)
    releasing = delta > 0.0
    if np.any(releasing):
        transfer[releasing] = delta[releasing, None] * a_old[releasing]
    if np.any(absorbing):
        transfer[absorbing] = delta[absorbing, None] * b[None, :]
    if not np.all(np.isfinite(a_new)) or np.any(a_new < 0.0):
        raise RuntimeError("invalid post-exchange aqueous vector")
    # Exact conservation identity: new*new_aq == old*old_aq - transfer.
    residual = np.abs(new[:, None] * a_new - (old[:, None] * a_old - transfer))
    scale = np.maximum.reduce((np.abs(new[:, None] * a_new),
                               np.abs(old[:, None] * a_old),
                               np.abs(transfer), np.full_like(residual, 1e-30)))
    if float(np.max(residual / scale)) > 1e-12:
        raise RuntimeError("shell capacity exchange failed its conservation identity")
    transfer_pos = np.sum(np.where(releasing[:, None], transfer, 0.0), axis=0)
    return {
        "delta": delta,
        "aqueous_new": a_new,
        "transfer": transfer,
        "transfer_positive_total": transfer_pos,
        "water_neg": float(np.sum(absorb)),
        "water_pos": float(np.sum(release)),
    }


def mix_bulk_after_exchange(*, water_old: float, water_negative_total: float,
                            water_positive_total: float,
                            bulk_old: Sequence[float],
                            transfer_positive_total: Sequence[float]
                            ) -> tuple[np.ndarray, float]:
    """Regrouped vessel-scale bulk mix after all shell exchanges.

    bulk channel content is ``W * b``; after the exchange its change is
    ``W_neg * b_old + transfer_positive_total`` where ``W_neg <= 0`` is the
    reference water imbibed by growing shells and ``transfer_positive_total``
    is the summed channel load released by shrinking shells.
    """
    W_old = float(water_old)
    W_neg = float(water_negative_total)
    W_pos = float(water_positive_total)
    b_old = np.asarray(bulk_old, dtype=float)
    T_pos = np.asarray(transfer_positive_total, dtype=float)
    if b_old.shape != (N_CHANNELS,) or T_pos.shape != (N_CHANNELS,):
        raise ValueError("bulk channel shape mismatch")
    if not (math.isfinite(W_old) and W_old > 0.0):
        raise ValueError("bulk water must be finite and positive")
    if not (math.isfinite(W_neg) and W_neg <= 0.0
            and math.isfinite(W_pos) and W_pos >= 0.0):
        raise ValueError("invalid water transfer totals")
    if not (np.all(np.isfinite(b_old)) and np.all(np.isfinite(T_pos))):
        raise ValueError("nonfinite bulk mix inputs")
    remaining = W_old + W_neg
    if not (math.isfinite(remaining) and remaining > 0.0):
        raise RuntimeError(
            "bulk water insufficient for shell imbibition: "
            f"W_old={W_old}, imbibed={-W_neg}")
    W_new = remaining + W_pos
    if not (math.isfinite(W_new) and W_new > 0.0):
        raise RuntimeError("invalid post-exchange bulk water")
    numerator = remaining * b_old + T_pos
    if np.any(numerator < 0.0):
        raise RuntimeError("negative post-exchange bulk channel content")
    b_new = numerator / W_new
    if not np.all(np.isfinite(b_new)):
        raise RuntimeError("nonfinite post-exchange bulk composition")
    return b_new, W_new


def equivalent_series_diffusivity(faces_m: Sequence[float],
                                  porosity_effective: Sequence[float],
                                  reference_porosity_effective: float,
                                  base_diffusivity_m2_s: float,
                                  exponent: float) -> float:
    """Single scalar equivalent D_eff for a per-shell Archie-type D field."""
    faces = np.asarray(faces_m, dtype=float)
    phi = np.asarray(porosity_effective, dtype=float)
    base = float(base_diffusivity_m2_s)
    m = float(exponent)
    if not (math.isfinite(base) and base > 0.0):
        raise ValueError("base diffusivity must be finite and positive")
    if not (math.isfinite(m) and m >= 0.0):
        raise ValueError("porosity diffusivity exponent must be finite and >= 0")
    if faces.ndim != 1 or faces.shape != (phi.size + 1,):
        raise ValueError("faces/porosity shape mismatch")
    if not (math.isfinite(reference_porosity_effective)
            and reference_porosity_effective > 0.0):
        raise ValueError("invalid reference effective porosity")
    if not np.all(np.isfinite(phi)) or np.any(phi <= 0.0) or np.any(phi > 1.0):
        raise ValueError("effective porosities must be finite in (0, 1]")
    dr = np.diff(faces)
    if np.any(dr <= 0.0) or not np.all(np.isfinite(dr)):
        raise ValueError("faces must strictly increase")
    if m == 0.0:
        return base
    d_k = base * (phi / reference_porosity_effective) ** m
    if not np.all(np.isfinite(d_k)) or np.any(d_k <= 0.0):
        raise RuntimeError("invalid per-shell diffusivity")
    return float(np.sum(dr) / np.sum(dr / d_k))


# ---------------------------------------------------------------------------
# Independent transport audit generalized to per-shell porosity / class D
# ---------------------------------------------------------------------------
def _class_porosity_profile(item: dict[str, Any], n_shells: int,
                            fallback: float | Sequence[float] | None) -> np.ndarray:
    value = item.get("porosity", fallback)
    if value is None:
        raise ValueError(f"class {item.get('name')} lacks porosity")
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n_shells, float(arr))
    if (arr.shape != (n_shells,) or not np.all(np.isfinite(arr))
            or np.any(arr <= 0.0) or np.any(arr > 1.0)):
        raise ValueError("class porosity must be a finite vector in (0, 1]")
    return arr


def _class_diffusivity(item: dict[str, Any], fallback: float | None) -> float:
    value = item.get("d_eff_m2_per_s", fallback)
    if value is None:
        raise ValueError(f"class {item.get('name')} lacks d_eff_m2_per_s")
    d = float(value)
    if not (math.isfinite(d) and d > 0.0):
        raise ValueError("class d_eff_m2_per_s must be finite and positive")
    return d


def _outer_flux_to_bath_moving(*, faces, porosity, water_mass_kg, totals_after,
                               bath_totals, bulk_water_kg, bulk_volume_m3,
                               d_eff_m2_per_s, dt_s,
                               interfacial_transfer_m_per_s=None):
    volumes, centroids, outer_radius, outer_area, outer_distance = _class_geometry(faces)
    phi = np.asarray(porosity, dtype=float)
    if phi.shape != volumes.shape:
        raise ValueError("porosity profile shape mismatch")
    pore = phi * volumes
    c_outer = water_mass_kg[-1] * np.asarray(totals_after[-1], dtype=float) / pore[-1]
    c_bath = bulk_water_kg * np.asarray(bath_totals, dtype=float) / bulk_volume_m3
    g_outer = _outer_conductance(
        outer_area, outer_distance, d_eff_m2_per_s, interfacial_transfer_m_per_s)
    return dt_s * g_outer * (c_outer - c_bath)


def _corruption_probe_moving(*, item: dict[str, Any], active_channels, porosity,
                             d_eff_m2_per_s, dt_s, init_active, profiles_active,
                             source_active, bath_active, bulk_water_kg,
                             bulk_volume_m3, interfacial_transfer_m_per_s=None):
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
    """Same audit as ``step_audit.audit_coupled_transport`` for a moving grid.

    Each class entry may carry ``porosity`` (sequence of n shell porosities)
    and ``d_eff_m2_per_s`` (scalar); when omitted, the function-level defaults
    are used.  With uniform porosity and one diffusivity the numeric result is
    identical to the shared audit (checked by tests/test_moving_boundary.py).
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
        phi = _class_porosity_profile(item, len(caps), default_porosity)
        d_eff = _class_diffusivity(item, default_d_eff_m2_per_s)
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
        particle_change = count * np.sum(caps[:, None] * (prof - init), axis=0)
        source_class = count * np.sum(src, axis=0)
        outer_flux = count * _outer_flux_to_bath_moving(
            faces=item["faces_m"], porosity=phi, water_mass_kg=caps,
            totals_after=prof, bath_totals=new_bath,
            bulk_water_kg=bulk_water_kg, bulk_volume_m3=bulk_volume_m3,
            d_eff_m2_per_s=d_eff, dt_s=dt_s,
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
            corruption = _corruption_probe_moving(
                item=item, active_channels=names, porosity=phi,
                d_eff_m2_per_s=d_eff, dt_s=dt_s, init_active=init,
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
    row_max = max((rec["max_row_relative"] for rec in per_class), default=0.0)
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


def _geometry_from_dict(data: dict[str, Any]) -> ClassGeometry:
    payload = dict(data)
    for key in GEOMETRY_TUPLE_FIELDS:
        if key in payload:
            payload[key] = tuple(float(x) for x in payload[key])
    return ClassGeometry(**payload)


# ---------------------------------------------------------------------------
# Moving-boundary vessel
# ---------------------------------------------------------------------------
class MovingBoundaryVessel(Stage5Vessel):
    """Stage5Vessel with a conservative operator-split moving boundary."""

    def __init__(self, ledger, config: dict, chemistry, *,
                 moving_boundary: bool = True,
                 porosity_min: float = 0.01,
                 porosity_diffusivity_exponent: float = 0.0,
                 closure_tol_per_particle: float = 1e-15,
                 molar_volumes: dict[str, float] | None = None,
                 cap_noise_rtol: float = 1e-13,
                 phase_kinetics: dict[str, Any] | None = None,
                 bath_gold: dict[str, Any] | None = None,
                 **kwargs):
        if not (isinstance(porosity_min, (int, float))
                and math.isfinite(float(porosity_min))
                and 0.0 < float(porosity_min) < 1.0):
            raise ValueError("porosity_min must be in (0, 1)")
        if not (math.isfinite(float(porosity_diffusivity_exponent))
                and float(porosity_diffusivity_exponent) >= 0.0):
            raise ValueError("porosity_diffusivity_exponent must be >= 0")
        if not (math.isfinite(float(closure_tol_per_particle))
                and float(closure_tol_per_particle) > 0.0):
            raise ValueError("closure_tol_per_particle must be positive")
        self.phase_kinetics: dict[str, Any] | None = (
            None if phase_kinetics is None
            else s10pk.parse_phase_kinetics(phase_kinetics))
        self.bath_gold: dict[str, Any] | None = (
            None if bath_gold is None
            else s10bgr.parse_bath_gold_any(bath_gold))
        bulk_gold_only = bool(kwargs.pop(
            "bulk_gold_only", self.bath_gold is not None))
        if bulk_gold_only != (self.bath_gold is not None):
            raise ValueError(
                "bulk_gold_only requires a versioned enabled bath_gold block")
        super().__init__(ledger, config, chemistry,
                         bulk_gold_only=bulk_gold_only, **kwargs)
        if self.bulk_phases_enabled:
            raise ValueError(
                "moving-boundary morph supports an aqueous bulk only; "
                "disable bulk_phases")
        self.moving_boundary = bool(moving_boundary)
        self.porosity_min = float(porosity_min)
        self.porosity_diffusivity_exponent = float(porosity_diffusivity_exponent)
        self.morph_closure_tol = float(closure_tol_per_particle)
        self._cap_noise_rtol = float(cap_noise_rtol)
        if molar_volumes is None:
            mv_m3, mv_meta = load_molar_volumes(
                DEFAULT_MOLAR_VOLUME_CSV, self.config.get("atomic_g_mol"))
        else:
            mv_m3 = {p: float(molar_volumes[p]) for p in PHASES}
            mv_meta = {"source": "caller-provided molar volumes",
                       "units": "m3_per_mol"}
            if any(not (math.isfinite(v) and v > 0.0) for v in mv_m3.values()):
                raise ValueError("invalid molar volumes")
        self.molar_volumes_m3_per_mol = mv_m3
        self.molar_volume_meta = mv_meta
        self.mv_vector = np.array([mv_m3[p] for p in PHASES], dtype=float)
        self.hematite_molar_volume_m3_per_mol = mv_m3["Hematite"]
        self.water_scale = float(self.chemical_water_kg) / float(self.ledger.row.water_kg)
        self.water_density_kg_m3 = float(self.ledger.population.water_density_kg_m3)
        self.base_diffusivity_m2_s = float(
            self.config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"])
        self.initial_porosity_effective = (
            float(self.ledger.population.porosity) * self.water_scale)
        self.initial_shell_volume_m3: list[tuple[float, ...]] = []
        self.initial_particle_volume_m3: list[float] = []
        self.initial_solid_volume_m3: list[float] = []
        for item in self.classes:
            geom = item["geometry"]
            n = len(item["capacities"])
            self.initial_shell_volume_m3.append(
                tuple(float(x) for x in geom.shell_volume_m3))
            self.initial_particle_volume_m3.append(float(geom.particle_volume_m3))
            self.initial_solid_volume_m3.append(float(geom.particle_solid_volume_m3))
            item["kernel_porosity"] = [self.initial_porosity_effective] * n
            item["kernel_diffusion"] = self.base_diffusivity_m2_s
        self.morph_steps = 0
        self.morph_changed_steps = 0
        self.morph_ledger: list[dict[str, Any]] = []
        self.morph_cumulative = [{
            "class_name": item["name"],
            "count": float(item["count"]),
            "steps_changed": 0,
            "expelled_water_kg_per_particle": 0.0,
            "imbibed_water_kg_per_particle": 0.0,
            "net_water_transfer_kg_per_particle": 0.0,
            "bulk_transfer_by_channel_mol_per_particle": [0.0] * N_CHANNELS,
            "bulk_transfer_by_channel_mol_vessel": [0.0] * N_CHANNELS,
            "max_abs_delta_cap_kg_per_particle": 0.0,
            "final_outer_radius_um": float(item["geometry"].radius_m) * 1e6,
        } for item in self.classes]
        self.morph_closure_max = {
            "element_mol_per_particle": 0.0,
            "charge_net_eq_per_particle": 0.0,
            "split_charge_eq_per_particle": 0.0,
            "water_kg_per_particle": 0.0,
        }
        self.initial_solid_volume_check = self._initial_solid_volume_audit()
        self.phase_kinetics_log: list[dict[str, Any]] = []
        self._phase_kinetics_pending_rows: dict[tuple[str, str], dict[str, Any]] = {}
        self._phase_kinetics_eval_events: list[dict[str, Any]] = []
        # Frozen initial geometry signature so checkpoint validation keeps the
        # stage-07 restart protocol (geometry_signature is the initial template).
        self._frozen_geometry_signature = copy.deepcopy(self.geometry_signature())

    # -- initial consistency --------------------------------------------------
    def _initial_solid_volume_audit(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for j, item in enumerate(self.classes):
            count = float(item["count"])
            shells = []
            total = 0.0
            for k, (state, cap) in enumerate(zip(item["states"], item["capacities"])):
                p_vec = phase_vector(state)
                volume = float(np.dot(p_vec, self.mv_vector)) * float(cap)
                inert_pp = (float(item["inert_shell_mol"][k]) / count
                            if count > 0 else 0.0)
                volume += inert_pp * self.hematite_molar_volume_m3_per_mol
                total += volume
                shells.append({"shell": int(k), "solid_volume_m3_per_particle": volume})
            expected = float(self.initial_solid_volume_m3[j])
            rel = abs(total - expected) / expected if expected > 0 else float("inf")
            if not (math.isfinite(rel) and rel <= 1e-6):
                raise RuntimeError(
                    "molar-volume solid volume disagrees with the loading geometry: "
                    f"{item['name']} from_molar_volumes={total} "
                    f"loading={expected} rel={rel}")
            out.append({
                "class_name": item["name"],
                "solid_volume_m3_from_molar_volumes": total,
                "loading_particle_solid_volume_m3": expected,
                "relative_difference": rel,
                "shells": shells,
            })
        return out

    # -- kernels ---------------------------------------------------------------
    def _configure_kernel(self, kernel, diffusion: float) -> None:
        resolved = diffusion
        for item in self.classes:
            if item.get("kernel") is kernel:
                if item.get("kernel_diffusion") is not None:
                    resolved = float(item["kernel_diffusion"])
                break
        kernel.set_diffusion(resolved)
        if self.interfacial_transfer_m_per_s is not None:
            kernel.set_interfacial_transfer(self.interfacial_transfer_m_per_s)

    def _rebuild_kernel(self, item: dict[str, Any]) -> None:
        old = item.get("kernel")
        new_kernel = SphericalDiffusion(
            face_radii_m=[float(x) for x in item["geometry"].faces_m],
            porosity=[float(x) for x in item["kernel_porosity"]],
            water_mass_kg=[float(c) for c in item["capacities"]],
            n_elements=N_CHANNELS)
        item["kernel"] = new_kernel
        for idx, candidate in enumerate(self.classes):
            if candidate is item:
                self.kernels[idx] = new_kernel
                break
        self._configure_kernel(new_kernel, self.base_diffusivity_m2_s)
        if old is not None and old is not new_kernel:
            try:
                old.close()
            except Exception:
                pass

    # -- snapshot / restore / checkpoint ---------------------------------------
    def geometry_signature(self) -> dict[str, Any]:
        frozen = getattr(self, "_frozen_geometry_signature", None)
        if frozen is not None:
            return copy.deepcopy(frozen)
        return super().geometry_signature()

    def _stage9_state(self) -> dict[str, Any]:
        return {
            "morph_steps": self.morph_steps,
            "morph_changed_steps": self.morph_changed_steps,
            "morph_ledger_len": len(self.morph_ledger),
            "morph_cumulative": self.morph_cumulative,
            "morph_closure_max": self.morph_closure_max,
            "bulk_water_kg": float(self.bulk_water_kg),
            "bulk_volume_m3": float(self.bulk_volume_m3),
            "total_pore_water_kg": float(self.total_pore_water_kg),
            "classes": [{
                "capacities": [float(c) for c in item["capacities"]],
                "geometry": item["geometry"],
                "kernel_porosity": [float(x) for x in item["kernel_porosity"]],
                "kernel_diffusion": float(item["kernel_diffusion"]),
            } for item in self.classes],
        }

    def _apply_stage9_state(self, extra: dict[str, Any]) -> None:
        self.morph_steps = int(extra["morph_steps"])
        self.morph_changed_steps = int(extra["morph_changed_steps"])
        del self.morph_ledger[int(extra["morph_ledger_len"]):]
        self.morph_cumulative = extra["morph_cumulative"]
        self.morph_closure_max = extra["morph_closure_max"]
        self.bulk_water_kg = float(extra["bulk_water_kg"])
        self.bulk_volume_m3 = float(extra["bulk_volume_m3"])
        self.total_pore_water_kg = float(extra["total_pore_water_kg"])
        for item, saved in zip(self.classes, extra["classes"]):
            geometry = saved["geometry"]
            caps = tuple(float(c) for c in saved["capacities"])
            porosity = [float(x) for x in saved["kernel_porosity"]]
            diffusion = float(saved["kernel_diffusion"])
            needs_rebuild = (
                geometry != item["geometry"]
                or caps != tuple(float(c) for c in item["capacities"])
                or porosity != [float(x) for x in item["kernel_porosity"]]
                or diffusion != float(item["kernel_diffusion"]))
            item["geometry"] = geometry
            item["capacities"] = caps
            item["kernel_porosity"] = porosity
            item["kernel_diffusion"] = diffusion
            if needs_rebuild and item.get("kernel") is not None:
                self._rebuild_kernel(item)

    def snapshot(self) -> dict[str, Any]:
        snap = super().snapshot()
        snap["stage9"] = copy.deepcopy(self._stage9_state())
        if self.phase_kinetics is not None:
            snap[s10pk.STATE_KEY] = copy.deepcopy({
                "schema_version": s10pk.SCHEMA_VERSION,
                "phase_kinetics_log": self.phase_kinetics_log,
            })
        bath_gold = getattr(self, "bath_gold", None)
        if bath_gold is not None:
            snap[s10bgr.bath_gold_state_key(bath_gold)] = copy.deepcopy(
                s10bgr.bath_gold_snapshot_payload(bath_gold))
        return snap

    def restore(self, snapshot: dict[str, Any]) -> None:
        extra = copy.deepcopy(snapshot.get("stage9"))
        pk_extra = copy.deepcopy(snapshot.get(s10pk.STATE_KEY))
        s10bgr.validate_bath_gold_map(
            snapshot, getattr(self, "bath_gold", None), kind="snapshot")
        base = {k: v for k, v in snapshot.items()
                if k not in ("stage9", s10pk.STATE_KEY,
                             *s10bgr.BATH_GOLD_KEYS)}
        super().restore(base)
        if extra is not None:
            self._apply_stage9_state(extra)
        if self.phase_kinetics is not None:
            if not isinstance(pk_extra, dict):
                raise ValueError(
                    f"snapshot is missing {s10pk.STATE_KEY} state")
            if pk_extra.get("schema_version") != s10pk.SCHEMA_VERSION:
                raise ValueError(
                    f"snapshot {s10pk.STATE_KEY} schema mismatch: "
                    f"{pk_extra.get('schema_version')!r}")
            log = pk_extra.get("phase_kinetics_log")
            if not isinstance(log, list):
                raise ValueError(
                    f"snapshot {s10pk.STATE_KEY} state is malformed")
            self.phase_kinetics_log = copy.deepcopy(log)
        self.phase_kinetics_step_caps = None
        self._phase_kinetics_pending_rows = {}
        self._phase_kinetics_eval_events = []

    def checkpoint(self) -> dict[str, Any]:
        ck = super().checkpoint()
        if self.phase_kinetics is not None:
            ck[s10pk.STATE_KEY] = copy.deepcopy({
                "schema_version": s10pk.SCHEMA_VERSION,
                "config": s10pk.phase_kinetics_public_config(self.phase_kinetics),
                "phase_kinetics_log": self.phase_kinetics_log,
            })
        bath_gold = getattr(self, "bath_gold", None)
        if bath_gold is not None:
            ck[s10bgr.bath_gold_state_key(bath_gold)] = copy.deepcopy(
                s10bgr.bath_gold_checkpoint_payload(bath_gold))
        ck["stage9"] = copy.deepcopy({
            "morph_steps": self.morph_steps,
            "morph_changed_steps": self.morph_changed_steps,
            "morph_ledger": self.morph_ledger,
            "morph_cumulative": self.morph_cumulative,
            "morph_closure_max": self.morph_closure_max,
            "bulk_water_kg": float(self.bulk_water_kg),
            "bulk_volume_m3": float(self.bulk_volume_m3),
            "total_pore_water_kg": float(self.total_pore_water_kg),
            "porosity_min": self.porosity_min,
            "porosity_diffusivity_exponent": self.porosity_diffusivity_exponent,
            "closure_tol_per_particle": self.morph_closure_tol,
            "moving_boundary": self.moving_boundary,
            "water_scale": self.water_scale,
            "water_density_kg_m3": self.water_density_kg_m3,
            "base_diffusivity_m2_s": self.base_diffusivity_m2_s,
            "initial_porosity_effective": self.initial_porosity_effective,
            "initial_shell_volume_m3": [list(x) for x in self.initial_shell_volume_m3],
            "initial_particle_volume_m3": list(self.initial_particle_volume_m3),
            "initial_solid_volume_m3": list(self.initial_solid_volume_m3),
            "molar_volumes_m3_per_mol": dict(self.molar_volumes_m3_per_mol),
            "classes": [{
                "capacities": [float(c) for c in item["capacities"]],
                "geometry": dataclasses.asdict(item["geometry"]),
                "kernel_porosity": [float(x) for x in item["kernel_porosity"]],
                "kernel_diffusion": float(item["kernel_diffusion"]),
            } for item in self.classes],
        })
        return ck

    def restore_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        extra = checkpoint.get("stage9")
        pk_extra = checkpoint.get(s10pk.STATE_KEY)
        s10bgr.validate_bath_gold_map(
            checkpoint, getattr(self, "bath_gold", None), kind="checkpoint")
        base = {k: v for k, v in checkpoint.items()
                if k not in ("stage9", s10pk.STATE_KEY,
                             *s10bgr.BATH_GOLD_KEYS)}
        if extra is not None:
            if (bool(extra["moving_boundary"]) != self.moving_boundary
                    or abs(float(extra["porosity_min"]) - self.porosity_min) > 1e-15
                    or abs(float(extra["porosity_diffusivity_exponent"])
                           - self.porosity_diffusivity_exponent) > 1e-15):
                raise ValueError("checkpoint moving-boundary configuration differs")
            saved_mv = extra["molar_volumes_m3_per_mol"]
            if set(saved_mv) != set(self.molar_volumes_m3_per_mol):
                raise ValueError("checkpoint molar volume phases differ")
            for phase, value in saved_mv.items():
                current = self.molar_volumes_m3_per_mol[phase]
                if abs(float(value) - current) > 1e-12 * max(current, 1e-30):
                    raise ValueError("checkpoint molar volumes differ")
            if (len(extra["classes"]) != len(self.classes)):
                raise ValueError("checkpoint class count differs")
        if self.phase_kinetics is not None:
            if not isinstance(pk_extra, dict):
                raise ValueError(
                    f"checkpoint is missing {s10pk.STATE_KEY} state")
            if pk_extra.get("schema_version") != s10pk.SCHEMA_VERSION:
                raise ValueError(
                    f"checkpoint {s10pk.STATE_KEY} schema mismatch: "
                    f"{pk_extra.get('schema_version')!r}")
            if pk_extra.get("config") != s10pk.phase_kinetics_public_config(
                    self.phase_kinetics):
                raise ValueError(
                    f"checkpoint {s10pk.STATE_KEY} configuration differs")
            log = pk_extra.get("phase_kinetics_log")
            if not isinstance(log, list):
                raise ValueError(
                    f"checkpoint {s10pk.STATE_KEY} state is malformed")
        elif pk_extra is not None:
            raise ValueError(
                f"checkpoint {s10pk.STATE_KEY} configuration differs")
        super().restore_checkpoint(base)
        if self.phase_kinetics is not None:
            self.phase_kinetics_log = copy.deepcopy(pk_extra["phase_kinetics_log"])
        else:
            self.phase_kinetics_log = []
        self.phase_kinetics_step_caps = None
        self._phase_kinetics_pending_rows = {}
        self._phase_kinetics_eval_events = []
        if extra is not None:
            self.morph_steps = int(extra["morph_steps"])
            self.morph_changed_steps = int(extra["morph_changed_steps"])
            self.morph_ledger = copy.deepcopy(extra["morph_ledger"])
            self.morph_cumulative = copy.deepcopy(extra["morph_cumulative"])
            self.morph_closure_max = copy.deepcopy(extra["morph_closure_max"])
            self.bulk_water_kg = float(extra["bulk_water_kg"])
            self.bulk_volume_m3 = float(extra["bulk_volume_m3"])
            self.total_pore_water_kg = float(extra["total_pore_water_kg"])
            for item, saved in zip(self.classes, extra["classes"]):
                geometry = _geometry_from_dict(saved["geometry"])
                caps = tuple(float(c) for c in saved["capacities"])
                porosity = [float(x) for x in saved["kernel_porosity"]]
                diffusion = float(saved["kernel_diffusion"])
                needs_rebuild = (
                    geometry != item["geometry"]
                    or caps != tuple(float(c) for c in item["capacities"])
                    or porosity != [float(x) for x in item["kernel_porosity"]]
                    or diffusion != float(item["kernel_diffusion"]))
                item["geometry"] = geometry
                item["capacities"] = caps
                item["kernel_porosity"] = porosity
                item["kernel_diffusion"] = diffusion
                if needs_rebuild:
                    self._rebuild_kernel(item)

    # -- diagnostics rewrite ---------------------------------------------------
    @staticmethod
    def _rewrite_state_diagnostics(state: ChemicalState,
                                   aqueous: np.ndarray,
                                   phases: np.ndarray) -> None:
        diag = state.diagnostics
        for i, phase in enumerate(PHASES):
            diag[f"phase_{phase}_mol_per_reference_kg"] = float(phases[i])
        for element in ELEMENT_CHANNELS:
            idx = CHANNELS.index(element)
            total = float(aqueous[idx])
            for i, phase in enumerate(PHASES):
                n = STOICH[phase].get(element, 0.0)
                if n:
                    total += float(phases[i]) * float(n)
            diag[f"total_{element}_mol_per_reference_kg"] = total
        diag["water_kg_per_reference_kg"] = float(aqueous[12])

    def _refreshed_shell_state(self, old_state: ChemicalState,
                               a_new: np.ndarray, p_new: np.ndarray) -> ChemicalState:
        base = trial_phase_state(old_state, p_new, a_new)
        refreshed = self.chemistry.speciate_inert(base)
        st = trial_phase_state(refreshed, p_new, a_new)
        self._rewrite_state_diagnostics(st, a_new, p_new)
        return st

    def _refreshed_bulk_state(self, b_new: np.ndarray,
                              phase_scale: float = 1.0) -> ChemicalState:
        base = self._state_copy(self.bulk)
        base.amounts = np.asarray(b_new, dtype=float).tolist()
        if phase_scale != 1.0:
            if not (math.isfinite(float(phase_scale))
                    and float(phase_scale) > 0.0):
                raise ValueError(
                    f"invalid bulk phase scale: {phase_scale!r}")
            fluid, marker, tail = base.raw.partition(
                "EQUILIBRIUM_PHASES_RAW")
            if not marker:
                raise ValueError(
                    "bulk phase state is missing EQUILIBRIUM_PHASES_RAW")
            count = 0

            def _scale(match):
                nonlocal count
                count += 1
                value = float(match.group(2)) * float(phase_scale)
                if not math.isfinite(value):
                    raise ValueError("nonfinite scaled bulk phase amount")
                return match.group(1) + format(value, ".17g") + match.group(3)

            tail = re.sub(
                r"(?m)^(\s*-(?:moles|initial_moles|delta)\s+)(\S+)(\s*)$",
                _scale, tail)
            if count == 0:
                raise ValueError(
                    "bulk phase state has no scalable phase amounts")
            base.raw = fluid + marker + tail
        phases = phase_vector(base)
        refreshed = self.chemistry.speciate_inert(base)
        st = self._state_copy(refreshed)
        st.amounts = np.asarray(b_new, dtype=float).tolist()
        self._rewrite_state_diagnostics(st, np.asarray(b_new, dtype=float), phases)
        return st

    # -- phase kinetics caps ---------------------------------------------------
    def phase_kinetics_metadata(self) -> dict[str, Any] | None:
        if self.phase_kinetics is None:
            return None
        return s10pk.phase_kinetics_metadata(self.phase_kinetics)

    def step_phase_kinetics_caps(self, dt: float
                                 ) -> dict[str, dict[str, float]] | None:
        if self.phase_kinetics is None:
            self._phase_kinetics_pending_rows = {}
            self._phase_kinetics_eval_events = []
            return None
        shells = []
        for item in self.classes:
            states = item["states"]
            n = len(states)
            for k, state in enumerate(states):
                phases = phase_amounts(state.raw)
                shells.append({
                    "domain": str(state.domain),
                    "shell_index": int(k),
                    "n_shells": int(n),
                    "phase_moles_per_kgw": {
                        p: float(phases.get(p, 0.0)) for p in STOICH},
                })
        caps, rows = s10pk.evaluate_phase_kinetics_step(
            self.phase_kinetics, time_s=float(self.time_s), dt=float(dt),
            shells=shells)
        for row in rows:
            row["schema_version"] = s10pk.SCHEMA_VERSION
            row["label"] = self.phase_kinetics.get("label")
        pending = {(str(r["domain"]), str(r["phase"])): r for r in rows}
        self._phase_kinetics_pending_rows = pending
        self._phase_kinetics_eval_events = []
        self.phase_kinetics_log.extend(rows)
        return caps or None

    def _record_phase_kinetics_eval(self, info: dict[str, Any]) -> None:
        if self.phase_kinetics is None:
            return
        event = copy.deepcopy(dict(info))
        self._phase_kinetics_eval_events.append(event)
        domain = str(event.get("domain"))
        caps = event.get("caps") or {}
        uncon = event.get("unconstrained_mol_per_kgw") or {}
        final = event.get("final_mol_per_kgw") or {}
        fixed_info = set(event.get("fixed_phases") or [])
        for phase, raw_cap in caps.items():
            row = self._phase_kinetics_pending_rows.get((domain, str(phase)))
            if row is None:
                raise RuntimeError(
                    f"phase-kinetics evaluation without pending row for "
                    f"{domain}/{phase}")
            cap = float(raw_cap)
            logged_cap = row.get("cap_mol_per_kgw")
            if logged_cap is None or abs(float(logged_cap) - cap) > 1e-9 * max(
                    1.0, abs(cap)):
                raise RuntimeError(
                    f"phase-kinetics cap mismatch for {domain}/{phase}: "
                    f"evaluation={cap} logged={logged_cap}")
            row["equilibrium_calls"] = int(row["equilibrium_calls"]) + 1
            if bool(event.get("binding")):
                row["binding_calls"] = int(row["binding_calls"]) + 1
                row["binding"] = True
            fixed_union = set(row.get("fixed_phases") or []) | fixed_info
            row["fixed_phases"] = [p for p in PHASES if p in fixed_union]
            row["binding_rounds"] = max(
                int(row.get("binding_rounds", 0)),
                int(event.get("rounds", 0)))
            if phase in uncon:
                p_uncon = float(uncon[phase])
                row["last_unconstrained_mol_per_kgw"] = p_uncon
                excess = max(0.0, p_uncon - cap)
                row["max_unconstrained_excess_mol_per_kgw"] = max(
                    float(row.get("max_unconstrained_excess_mol_per_kgw", 0.0)),
                    excess)
            if phase in final:
                row["last_final_mol_per_kgw"] = float(final[phase])

    def _replay_phase_kinetics_evals(self, events) -> None:
        if self.phase_kinetics is None:
            if events:
                raise RuntimeError(
                    "cached phase-kinetics evaluations present while disabled")
            return
        for info in events or []:
            self._record_phase_kinetics_eval(copy.deepcopy(info))

    # -- morph -----------------------------------------------------------------
    def _apply_morph(self, dt: float) -> dict[str, Any]:
        time_now = float(self.time_s)
        if not self.moving_boundary:
            return {"applied": False, "time_s": time_now, "dt_s": float(dt),
                    "reason": "moving_boundary disabled by configuration"}
        inv_before = np.asarray(self.channel_inventory(), dtype=float)
        bulk_water_before = float(self.bulk_water_kg)
        bulk_volume_before = float(self.bulk_volume_m3)
        b_old = np.asarray(self.bulk.amounts, dtype=float)
        total_count = sum(float(item["count"]) for item in self.classes)
        if not (total_count > 0.0):
            raise StepRejected("morph: nonpositive total particle count")
        plans: list[dict[str, Any]] = []
        water_neg_total = 0.0
        water_pos_total = 0.0
        transfer_pos_total = np.zeros(N_CHANNELS, dtype=float)
        for j, item in enumerate(self.classes):
            geom_old = item["geometry"]
            caps_old = np.asarray(item["capacities"], dtype=float)
            count = float(item["count"])
            n = len(caps_old)
            solid_volume = np.zeros(n, dtype=float)
            phases_old: list[np.ndarray] = []
            for k, state in enumerate(item["states"]):
                p_vec = phase_vector(state)
                phases_old.append(p_vec)
                per_particle = float(np.dot(p_vec, self.mv_vector)) * float(caps_old[k])
                inert_pp = float(item["inert_shell_mol"][k]) / count if count > 0 else 0.0
                solid_volume[k] = per_particle + inert_pp * self.hematite_molar_volume_m3_per_mol
            try:
                geom_new, upd = advanced_class_geometry(
                    geom_old, solid_volume, self.initial_shell_volume_m3[j],
                    self.porosity_min, self.water_density_kg_m3)
            except (ValueError, RuntimeError) as exc:
                raise StepRejected(f"morph geometry failed: {exc}") from exc
            caps_new_raw = (self.water_density_kg_m3 * upd["pore_volume_m3"]
                            * self.water_scale)
            noise = np.abs(caps_new_raw - caps_old) <= (
                self._cap_noise_rtol * np.maximum(caps_old, 1e-30))
            caps_new = np.where(noise, caps_old, caps_new_raw)
            aqueous_old = np.asarray([s.amounts for s in item["states"]], dtype=float)
            try:
                exchange = shell_capacity_exchange(caps_old, caps_new, aqueous_old, b_old)
            except (ValueError, RuntimeError) as exc:
                raise StepRejected(f"morph capacity exchange failed: {exc}") from exc
            phi = upd["porosity"]
            phi_effective = phi * self.water_scale
            if np.any(phi_effective > 1.0) and np.all(phi_effective <= 1.0 + 1e-12):
                phi_effective = np.minimum(phi_effective, 1.0)
            if np.any(phi_effective <= 0.0) or np.any(phi_effective > 1.0):
                raise StepRejected("morph produced invalid effective porosity")
            try:
                d_eq = equivalent_series_diffusivity(
                    geom_new.faces_m, phi_effective, self.initial_porosity_effective,
                    self.base_diffusivity_m2_s, self.porosity_diffusivity_exponent)
            except (ValueError, RuntimeError) as exc:
                raise StepRejected(f"morph diffusivity update failed: {exc}") from exc
            changed = bool(
                geom_new != geom_old
                or not np.array_equal(caps_new, caps_old)
                or d_eq != float(item["kernel_diffusion"]))
            plans.append({
                "item": item, "geom_old": geom_old, "geom_new": geom_new,
                "caps_old": caps_old, "caps_new": caps_new,
                "phases_old": phases_old, "aqueous_new": exchange["aqueous_new"],
                "transfer": exchange["transfer"], "solid_volume": solid_volume,
                "porosity": phi, "porosity_effective": phi_effective,
                "diffusion": d_eq, "water_neg": exchange["water_neg"],
                "water_pos": exchange["water_pos"], "changed": changed,
            })
            water_neg_total += count * float(exchange["water_neg"])
            water_pos_total += count * float(exchange["water_pos"])
            transfer_pos_total += count * exchange["transfer_positive_total"]
        changed_any = any(plan["changed"] for plan in plans)
        if changed_any:
            try:
                b_new, W_new = mix_bulk_after_exchange(
                    water_old=bulk_water_before,
                    water_negative_total=water_neg_total,
                    water_positive_total=water_pos_total,
                    bulk_old=b_old,
                    transfer_positive_total=transfer_pos_total)
            except (ValueError, RuntimeError) as exc:
                raise StepRejected(f"morph bulk mix failed: {exc}") from exc
            V_new = bulk_volume_before * (W_new / bulk_water_before)
        else:
            b_new = b_old.copy()
            W_new = bulk_water_before
            V_new = bulk_volume_before
        # Apply per-class state/geometry updates.
        for j, plan in enumerate(plans):
            item = plan["item"]
            if not plan["changed"]:
                continue
            caps_old = plan["caps_old"]
            caps_new = plan["caps_new"]
            delta = caps_old - caps_new
            new_states: list[ChemicalState] = []
            for k, old_state in enumerate(item["states"]):
                if delta[k] == 0.0:
                    new_states.append(old_state)
                    continue
                a_new = plan["aqueous_new"][k]
                p_new = plan["phases_old"][k] * (
                    float(caps_old[k]) / float(caps_new[k]))
                try:
                    if delta[k] < 0.0:
                        st = self._refreshed_shell_state(old_state, a_new, p_new)
                    else:
                        st = trial_phase_state(old_state, p_new, a_new)
                        self._rewrite_state_diagnostics(st, a_new, p_new)
                except Exception as exc:
                    self.chemistry.reset_engine(old_state.domain)
                    raise StepRejected(
                        f"morph state refresh failed for {item['name']}[{k}]: {exc}"
                    ) from exc
                new_states.append(st)
            item["states"] = new_states
            item["capacities"] = tuple(float(x) for x in caps_new)
            item["geometry"] = plan["geom_new"]
            item["kernel_porosity"] = [float(x) for x in plan["porosity_effective"]]
            item["kernel_diffusion"] = float(plan["diffusion"])
            try:
                self._rebuild_kernel(item)
            except Exception as exc:
                raise StepRejected(f"morph kernel rebuild failed: {exc}") from exc
        if changed_any:
            from . import pilot_chc
            gold_only = getattr(self, "bath_gold", None) is not None or pilot_chc.enabled()
            need_refresh = bool(np.any(b_new != b_old)) or (
                gold_only and W_new != bulk_water_before)
            try:
                if need_refresh:
                    phase_scale = (
                        bulk_water_before / W_new if gold_only else 1.0)
                    new_bulk = self._refreshed_bulk_state(
                        b_new, phase_scale=phase_scale)
                else:
                    new_bulk = self.bulk
            except Exception as exc:
                self.chemistry.reset_engine(self.bulk.domain)
                raise StepRejected(f"morph bulk refresh failed: {exc}") from exc
            self.bulk = new_bulk
            self.bulk_water_kg = float(W_new)
            self.bulk_volume_m3 = float(V_new)
            self.total_pore_water_kg = float(sum(
                float(item["count"]) * sum(float(c) for c in item["capacities"])
                for item in self.classes))
        # Independent closure gate over the full 13-channel inventory.
        inv_after = np.asarray(self.channel_inventory(), dtype=float)
        residual_pp = (inv_after - inv_before) / total_count
        max_element = float(max(abs(float(residual_pp[i])) for i in range(10)))
        max_split_charge = float(max(abs(float(residual_pp[10])),
                                     abs(float(residual_pp[11]))))
        charge_net = float(
            ((inv_after[10] - inv_after[11]) - (inv_before[10] - inv_before[11]))
            / total_count)
        water_pp = float(residual_pp[12])
        tol = float(self.morph_closure_tol)
        closure_passed = bool(
            max_element <= tol and abs(charge_net) <= tol
            and max_split_charge <= tol and abs(water_pp) <= tol)
        closure = {
            "definition": ("(inventory_after_morph - inventory_before_morph) divided by "
                           "the total particle count for each channel; limit in "
                           "mol (elements, H, O), eq (charge), kg (water) per particle"),
            "per_particle_by_channel": {
                ch: float(residual_pp[i]) for i, ch in enumerate(CHANNELS)},
            "max_element_mol_per_particle": max_element,
            "charge_net_eq_per_particle": charge_net,
            "max_split_charge_eq_per_particle": max_split_charge,
            "water_kg_per_particle": water_pp,
            "limit_per_particle": tol,
            "passed": closure_passed,
        }
        self.morph_closure_max["element_mol_per_particle"] = max(
            self.morph_closure_max["element_mol_per_particle"], max_element)
        self.morph_closure_max["charge_net_eq_per_particle"] = max(
            self.morph_closure_max["charge_net_eq_per_particle"], abs(charge_net))
        self.morph_closure_max["split_charge_eq_per_particle"] = max(
            self.morph_closure_max["split_charge_eq_per_particle"], max_split_charge)
        self.morph_closure_max["water_kg_per_particle"] = max(
            self.morph_closure_max["water_kg_per_particle"], abs(water_pp))
        if not closure_passed:
            raise StepRejected(
                "morph conservation failed: element="
                f"{max_element:.3e} mol/particle, charge={abs(charge_net):.3e} eq/particle, "
                f"split_charge={max_split_charge:.3e} eq/particle, water={abs(water_pp):.3e} "
                f"kg/particle, limit={tol:.3e}")
        # Record the event.
        class_records = []
        total_transfer_by_channel = np.zeros(N_CHANNELS, dtype=float)
        for j, plan in enumerate(plans):
            item = plan["item"]
            count = float(item["count"])
            transfer_pp = plan["transfer"]
            class_transfer = count * np.sum(transfer_pp, axis=0)
            total_transfer_by_channel += class_transfer
            geom_new = plan["geom_new"]
            caps_old = plan["caps_old"]
            caps_new = plan["caps_new"]
            class_records.append({
                "name": item["name"], "count": count,
                "changed": bool(plan["changed"]),
                "caps_before": [float(x) for x in caps_old],
                "caps_after": [float(x) for x in caps_new],
                "delta_cap_kg": [float(x) for x in (caps_old - caps_new)],
                "solid_volume_m3": [float(x) for x in plan["solid_volume"]],
                "envelope_volume_m3_before": [float(x) for x in plan["geom_old"].shell_volume_m3],
                "envelope_volume_m3": [float(x) for x in geom_new.shell_volume_m3],
                "pore_volume_m3": [float(x) for x in geom_new.shell_pore_volume_m3],
                "porosity": [float(x) for x in plan["porosity"]],
                "kernel_porosity": [float(x) for x in plan["porosity_effective"]],
                "faces_m": [float(x) for x in geom_new.faces_m],
                "outer_radius_um": float(geom_new.radius_m) * 1e6,
                "particle_volume_m3": float(geom_new.particle_volume_m3),
                "particle_solid_volume_m3": float(geom_new.particle_solid_volume_m3),
                "solid_volume_fraction_overall": float(geom_new.solid_volume_fraction),
                "solid_to_initial_envelope_ratio": float(
                    geom_new.particle_solid_volume_m3
                    / self.initial_particle_volume_m3[j]),
                "envelope_to_initial_ratio": float(
                    geom_new.particle_volume_m3 / self.initial_particle_volume_m3[j]),
                "diffusion_m2_s": float(plan["diffusion"]),
                "transfer_mol_per_particle_by_shell": [
                    [float(v) for v in row] for row in transfer_pp],
                "water_released_kg_per_particle": float(plan["water_pos"]),
                "water_imbibed_kg_per_particle": float(-plan["water_neg"]),
                "bulk_transfer_by_channel_mol_vessel": [float(x) for x in class_transfer],
            })
            cum = self.morph_cumulative[j]
            cum["expelled_water_kg_per_particle"] += float(plan["water_pos"])
            cum["imbibed_water_kg_per_particle"] += float(-plan["water_neg"])
            cum["net_water_transfer_kg_per_particle"] += float(
                plan["water_pos"] + plan["water_neg"])
            trans_pp = np.sum(transfer_pp, axis=0)
            cum["bulk_transfer_by_channel_mol_per_particle"] = [
                float(a + b) for a, b in zip(
                    cum["bulk_transfer_by_channel_mol_per_particle"], trans_pp)]
            cum["bulk_transfer_by_channel_mol_vessel"] = [
                float(a + b) for a, b in zip(
                    cum["bulk_transfer_by_channel_mol_vessel"], class_transfer)]
            cum["max_abs_delta_cap_kg_per_particle"] = max(
                cum["max_abs_delta_cap_kg_per_particle"],
                float(np.max(np.abs(caps_old - caps_new))))
            cum["final_outer_radius_um"] = float(geom_new.radius_m) * 1e6
            if plan["changed"]:
                cum["steps_changed"] += 1
        self.morph_steps += 1
        if changed_any:
            self.morph_changed_steps += 1
        event = {
            "applied": True,
            "time_s": time_now,
            "dt_s": float(dt),
            "geometry_changed": bool(changed_any),
            "bulk_water_kg_before": bulk_water_before,
            "bulk_water_kg_after": float(W_new),
            "bulk_volume_m3_before": bulk_volume_before,
            "bulk_volume_m3_after": float(V_new),
            "bulk_water_transfer_kg": float(W_new - bulk_water_before),
            "bulk_transfer_released_mol_by_channel": [float(x) for x in transfer_pos_total],
            "bulk_transfer_net_mol_by_channel_vessel": [
                float(x) for x in total_transfer_by_channel],
            "bulk_transfer_definition": (
                "net channel transfer from all shells to the bulk over this morph, "
                "vessel scale (positive = shell -> bulk); released water uses the old "
                "pore-water concentration, imbibition is drawn from the bulk at the "
                "pre-morph bulk concentration"),
            "classes": class_records,
            "closure": closure,
        }
        self.morph_ledger.append(event)
        return event

    # -- coupled step (copied from CoupledVessel.step @ sha256 ...) -------------
    def step(self, dt: float) -> dict:
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError("dt must be finite and positive")
        saved = self.snapshot()
        try:
            self.hem_step_caps = self.step_phase_caps(dt)
            self.phase_kinetics_step_caps = self.step_phase_kinetics_caps(dt)
            old_bulk = np.asarray(self.bulk.amounts, dtype=float)
            old_inventory = self.channel_inventory()
            old_states_by_class = [[s for s in item["states"]] for item in self.classes]
            init_by_class = [np.asarray([s.amounts for s in item["states"]], dtype=float)
                             for item in self.classes]
            p_old_by_class = [np.asarray([phase_vector(s) for s in item["states"]], dtype=float)
                              for item in self.classes]
            ev, iterations = self._solve(dt)
            candidate_mode = self.feasibility_version in CANDIDATE_VERSIONS
            candidate_diag = ev.get("candidate_feasibility") if candidate_mode else None
            new_bulk_active = np.asarray(ev["new_bulk_active"], dtype=float)
            new_bulk = np.asarray(ev["new_bulk_nonactive"], dtype=float).copy()
            new_bulk[list(ACTIVE)] = new_bulk_active
            if not np.all(np.isfinite(new_bulk)):
                raise StepRejected("nonfinite coupled bulk composition")
            raw_profiles_full = []
            for j, item in enumerate(self.classes):
                prof = np.asarray(ev["profiles_nonactive"][j], dtype=float).copy()
                prof[:, list(ACTIVE)] = ev["profiles_active"][j]
                if not np.all(np.isfinite(prof)):
                    raise StepRejected("nonfinite coupled shell profile")
                raw_profiles_full.append(prof)
            raw_bulk = new_bulk.copy()
            raw_profiles = [p.copy() for p in raw_profiles_full]
            if candidate_mode:
                for i in range(N_CHANNELS):
                    if raw_bulk[i] < 0.0:
                        amount = self.bulk_water_kg * float(raw_bulk[i])
                        if -amount > self.negative_tolerance_mol:
                            raise StepRejected(
                                f"candidate negative bulk channel {CHANNELS[i]}: "
                                f"{raw_bulk[i]} per kg reference ({amount} mol capacity)")
                for j, item in enumerate(self.classes):
                    caps = np.asarray(item["capacities"], dtype=float)
                    for k, cap in enumerate(caps):
                        for i in range(N_CHANNELS):
                            if raw_profiles[j][k, i] < 0.0:
                                amount = float(cap) * float(raw_profiles[j][k, i])
                                if -amount > self.negative_tolerance_mol:
                                    raise StepRejected(
                                        f"candidate negative shell channel {CHANNELS[i]} "
                                        f"({item['name']}[{k}]): {raw_profiles[j][k, i]} "
                                        f"per kg reference ({amount} mol capacity)")
                new_bulk = np.where(raw_bulk < 0.0, 0.0, raw_bulk)
                profiles_full = [np.where(prof < 0.0, 0.0, prof) for prof in raw_profiles]
            else:
                for i in range(N_CHANNELS):
                    if new_bulk[i] < 0:
                        tol = 1e-13 * max(1.0, abs(old_bulk[i]))
                        if new_bulk[i] < -tol:
                            raise StepRejected(f"negative bulk channel {CHANNELS[i]}: {new_bulk[i]}")
                        new_bulk[i] = 0.0
                profiles_full = []
                for j, item in enumerate(self.classes):
                    prof = raw_profiles[j].copy()
                    init = init_by_class[j]
                    for i in range(N_CHANNELS):
                        bad = prof[:, i] < -1e-13 * np.maximum(1.0, np.abs(init[:, i]))
                        if np.any(bad):
                            raise StepRejected(f"negative coupled shell channel {CHANNELS[i]}")
                    prof = np.where(prof < 0, 0.0, prof)
                    profiles_full.append(prof)
            inv_before = self._transport_inventory_from_amounts(
                raw_bulk, raw_profiles, old_states_by_class)
            inv_after = self._transport_inventory_from_amounts(
                new_bulk, profiles_full, old_states_by_class)
            correction_delta = inv_after - inv_before
            negative_correction = {
                "method": (
                    "strict_nonnegative_candidate_feasible_v3_no_clip"
                    if self.feasibility_version == "candidate_feasible_v3"
                    else ("explicit_tiny_negative_clip_after_candidate_feasibility"
                          if candidate_mode else "legacy_negative_clip")),
                "negative_tolerance_mol": (
                    self.negative_tolerance_mol if candidate_mode else None),
                "channels": list(CHANNELS),
                "inventory_before": inv_before.tolist(),
                "inventory_after": inv_after.tolist(),
                "inventory_delta": correction_delta.tolist(),
                "max_abs_delta_mol": float(np.max(np.abs(correction_delta))),
            }
            audit_floor = None
            if self.audit_floor_eps_factor is not None:
                active_inventory = np.abs(np.asarray(
                    self.initial_inventory, dtype=float)[list(ACTIVE)])
                audit_floor = (
                    self.audit_floor_eps_factor * np.finfo(float).eps
                    * np.maximum(active_inventory, 1e-30)).tolist()
            # Stage-09 change: the independent audit receives the live per-shell
            # porosity and per-class scalar diffusivity of each native kernel.
            audit = audit_coupled_transport_moving(
                absolute_floor_mol=audit_floor,
                classes=[{
                    "name": item["name"], "count": item["count"],
                    "capacities": [float(c) for c in item["capacities"]],
                    "faces_m": [float(r) for r in item["geometry"].faces_m],
                    "porosity": [float(x) for x in item["kernel_porosity"]],
                    "d_eff_m2_per_s": float(item["kernel_diffusion"]),
                } for item in self.classes],
                active_names=ACTIVE_NAMES, active_channels=ACTIVE,
                old_bulk_active=old_bulk[list(ACTIVE)],
                new_bulk_active=new_bulk[list(ACTIVE)],
                init_by_class=init_by_class,
                profiles_active_by_class=profiles_full,
                source_by_class=ev["source"],
                bulk_water_kg=self.bulk_water_kg,
                bulk_volume_m3=self.bulk_volume_m3,
                dt_s=dt, tolerance=self.audit_tolerance, corruption_test=True,
                interfacial_transfer_m_per_s=self.interfacial_transfer_m_per_s)
            if candidate_mode and not audit["passed"]:
                raise StepRejected(
                    "independent transport audit failed: "
                    f"row={audit['per_row_max_relative']:.3e}, "
                    f"global={audit['global_max_scaled_residual']:.3e}, "
                    f"interface={audit['interface_max_scaled_residual']:.3e}")
            transported_bulk = self._state_copy(self.bulk)
            transported_bulk.amounts = new_bulk.tolist()
            shell_pre_states = []
            for j, item in enumerate(self.classes):
                states_j = []
                for k, old_state in enumerate(old_states_by_class[j]):
                    pre_state = self._state_copy(old_state)
                    pre_state.amounts = profiles_full[j][k].tolist()
                    states_j.append(pre_state)
                shell_pre_states.append(states_j)
            pre_totals = [self._region_totals(transported_bulk, self.bulk_water_kg)]
            region_labels = ["bulk"]
            water_kg_pre = [self.bulk_water_kg * max(float(transported_bulk.amounts[12]), 0.0)]
            water_pre_total = float(water_kg_pre[0])
            try:
                from . import pilot_chc
                if pilot_chc.enabled():
                    reacted_bulk = pilot_chc.react(self.chemistry, transported_bulk,
                        self.bulk_water_kg, self.time_s, dt)
                else:
                    reacted_bulk = self.chemistry.react(transported_bulk)
            except Exception:
                self.chemistry.reset_engine(self.bulk.domain)
                raise
            bath_gold = getattr(self, "bath_gold", None)
            if s10bgr.is_rate_limited_bath_gold(bath_gold):
                reacted_bulk, _bath_gold_info = (
                    s10bgr.apply_rate_limited_bulk_gold(
                        self.chemistry,
                        transported=transported_bulk,
                        reacted=reacted_bulk,
                        water_kg=float(self.bulk_water_kg),
                        time_s=float(self.time_s), dt=float(dt),
                        config=bath_gold))
            post_totals = [self._region_totals(reacted_bulk, self.bulk_water_kg)]
            source_by_class = ev["source"]
            for j, item in enumerate(self.classes):
                caps = np.asarray(item["capacities"], dtype=float)
                for k, cap in enumerate(caps):
                    pre_state = shell_pre_states[j][k]
                    pre_state_total = np.asarray(
                        self._region_totals(pre_state, float(cap)), dtype=float)
                    source_full = np.zeros(N_CHANNELS, dtype=float)
                    source_full[list(ACTIVE)] = source_by_class[j][k]
                    expected = pre_state_total - source_full
                    pre_totals.append(expected.tolist())
                    region_labels.append(f"{item['name']}[{k}]")
                    water_kg_pre.append(cap * max(float(profiles_full[j][k][12]), 0.0))
                    water_pre_total += float(item["count"]) * float(cap) * max(
                        float(profiles_full[j][k][12]), 0.0)
                    post_state = ev["eq_states"][j][k]
                    post_totals.append(self._region_totals(post_state, cap))
            self.bulk = reacted_bulk
            for j, item in enumerate(self.classes):
                item["states"] = list(ev["eq_states"][j])
            inventory_now = self.channel_inventory()
            bulk_water_change = self.bulk_water_kg * (
                float(reacted_bulk.amounts[12]) - float(transported_bulk.amounts[12]))
            shell_water_change = 0.0
            for j, item in enumerate(self.classes):
                caps = np.asarray(item["capacities"], dtype=float)
                count = float(item["count"])
                for k, (cap, post_state) in enumerate(zip(caps, ev["eq_states"][j])):
                    shell_water_change += count * float(cap) * (
                        float(post_state.amounts[12]) - float(profiles_full[j][k][12]))
            water_change_step = bulk_water_change + shell_water_change
            water_post_state = water_pre_total + water_change_step
            water_state_vs_inventory = inventory_now[12] - water_post_state
            self.chemical_water_change_kg += water_change_step
            local_rows = self._local_rows(pre_totals, post_totals, water_kg_pre)
            h_o_rows = []
            h_o_max_abs = 0.0
            h_o_max_ratio = 0.0
            for label, pre, post, water_kg in zip(
                    region_labels, pre_totals, post_totals, water_kg_pre):
                for element in ("H", "O"):
                    cidx = CHANNELS.index(element)
                    residual = float(post[cidx] - pre[cidx])
                    expected = max(0.0, float(pre[cidx]))
                    limit = self.control.local_limit_mol(expected, water_kg)
                    ratio = abs(residual) / limit
                    h_o_max_abs = max(h_o_max_abs, abs(residual))
                    h_o_max_ratio = max(h_o_max_ratio, ratio)
                    h_o_rows.append({
                        "region": label, "element": element,
                        "residual_mol": residual, "expected_mol": expected,
                        "water_kg": float(water_kg), "local_limit_mol": limit,
                        "ratio_to_limit": ratio,
                    })
            h_o_ledger = {
                "rows": h_o_rows,
                "max_abs_mol": h_o_max_abs,
                "max_ratio_to_local_limit": h_o_max_ratio,
                "passed": bool(h_o_max_ratio <= 1.0),
                "definition": (
                    "post region total minus (old total + capacity*(transported aqueous - "
                    "initial aqueous) - active reaction source), using element totals "
                    "including solid stoichiometry for both H and O"),
            }
            drift = {}
            for e in ELEMENT_CHANNELS:
                i = CHANNELS.index(e)
                denom_e = abs(self.initial_inventory[i])
                drift[e] = abs(inventory_now[i] - self.initial_inventory[i]) / (
                    denom_e if denom_e > 0 else 1.0)
            global_drift = max(drift.values())
            water_defect = abs(inventory_now[12] - self.initial_water_kg
                               - self.chemical_water_change_kg)
            charge_defect = abs((inventory_now[10] - inventory_now[11])
                                - (self.initial_inventory[10] - self.initial_inventory[11]))
            bulk_change = self.bulk_water_kg * (new_bulk - old_bulk)
            total_particle_change = np.zeros(N_CHANNELS, dtype=float)
            class_changes = []
            scale_den = np.abs(bulk_change)
            for j, item in enumerate(self.classes):
                caps = np.asarray(item["capacities"], dtype=float)
                prof = profiles_full[j]
                init = init_by_class[j]
                source_conc = np.zeros_like(prof)
                source_conc[:, list(ACTIVE)] = source_by_class[j] / caps[:, None]
                net_delta = prof - init - source_conc
                change_per_particle = np.sum(caps[:, None] * net_delta, axis=0)
                change = item["count"] * change_per_particle
                class_changes.append(change)
                total_particle_change += change
                scale_den += item["count"] * np.sum(caps[:, None] * np.abs(net_delta), axis=0)
            total_transport_change = bulk_change + total_particle_change
            transport_floor = np.abs(np.asarray(self.initial_inventory, dtype=float))
            denom_transport = np.maximum(scale_den, transport_floor)
            transport_scaled_residual = float(np.max(
                np.abs(total_transport_change) / np.where(denom_transport > 0, denom_transport, 1.0)))
            screen = self.control.screen(
                global_drift=global_drift, water_defect_kg=water_defect,
                water_scale_kg=self.initial_water_kg,
                charge_defect_eq=charge_defect,
                charge_scale_eq=self.initial_charge_scale,
                local_rows=local_rows,
                scaled_transport=transport_scaled_residual,
            )
            failed = [k for k, v in screen.items() if v is False]
            candidate_failed = []
            if candidate_mode and not h_o_ledger["passed"]:
                candidate_failed.append("h_o_ledger")
            local_ratios = [abs(r) / self.control.local_limit_mol(exp, kg)
                            for r, exp, kg in local_rows]
            if failed or candidate_failed:
                detail = (f"transport={transport_scaled_residual}, global={global_drift}, "
                          f"local_max={max(local_ratios) if local_ratios else 0.0}, "
                          f"water={water_defect}, charge={charge_defect}, "
                          f"h_o={h_o_ledger['max_ratio_to_local_limit']}")
                raise StepRejected(
                    "exploration control failed: "
                    + ", ".join(failed + candidate_failed)
                    + " (" + detail + ")")
            self.time_s += dt
            self.accepted_steps += 1
            self.rejections_streak = 0
            self.cumulative_bulk_transport_mol = [
                a + b for a, b in zip(self.cumulative_bulk_transport_mol, bulk_change.tolist())]
            for j, change in enumerate(class_changes):
                self.cumulative_class_transport_mol[j] = [
                    a + b for a, b in zip(self.cumulative_class_transport_mol[j], change.tolist())]
            report = {
                "accepted": True,
                "time_s": self.time_s,
                "dt_s": dt,
                "checks": screen,
                "coupled_iterations": iterations,
                "global_relative_drift": global_drift,
                "element_relative_drift": drift,
                "water_defect_kg": water_defect,
                "water_relative_defect": water_defect / self.initial_water_kg,
                "charge_defect_eq": charge_defect,
                "charge_scale_eq": self.initial_charge_scale,
                "transport_scaled_residual": transport_scaled_residual,
                "local_max_ratio": max(local_ratios) if local_ratios else 0.0,
                "local_row_count": len(local_rows),
                "bulk_transport_change_mol": bulk_change.tolist(),
                "class_transport_change_mol": [c.tolist() for c in class_changes],
                "chemical_water_change_step_kg": water_change_step,
                "cumulative_chemical_water_change_kg": self.chemical_water_change_kg,
                "total_transport_change_mol": total_transport_change.tolist(),
                "feasibility_version": self.feasibility_version,
                "candidate_feasibility": candidate_diag,
                "negative_correction": negative_correction,
                "transport_audit": audit,
                "reaction_water": {
                    "definition": (
                        "chemical water change from independently evaluated post-reaction "
                        "states minus pre-reaction transported states, per region"),
                    "pre_reaction_kg": float(water_pre_total),
                    "post_reaction_kg": float(water_post_state),
                    "bulk_reaction_change_kg": float(bulk_water_change),
                    "shell_reaction_change_kg": float(shell_water_change),
                    "reaction_change_kg": float(water_change_step),
                    "transport_change_before_reaction_kg": float(
                        water_pre_total - old_inventory[12]),
                    "state_vs_inventory_difference_kg": float(water_state_vs_inventory),
                    "cumulative_reaction_change_kg": float(
                        self.chemical_water_change_kg),
                },
                "h_o_ledger": h_o_ledger,
                "charge_check_applied": bool(self.initial_charge_scale > 0.0),
                "absolute_charge_defect_eq": float(charge_defect),
                "checks_empty": [k for k, v in screen.items() if v is None],
                "checks_applied": [k for k, v in screen.items() if v is not None],
                "checks_nonempty_all_passed": bool(
                    all(v is True for v in screen.values() if v is not None)
                    and any(v is not None for v in screen.values())),
                "empty_checks_counted_as_pass": False,
            }
            # Stage-09 change: conservative morph inside the same accepted-step
            # transaction; any morph failure restores the complete pre-step state.
            report["moving_boundary"] = self._apply_morph(dt)
            return report
        except Exception as exc:
            self.restore(saved)
            if isinstance(exc, StepRejected):
                raise
            raise StepRejected(f"coupled step failed: {exc}") from exc
        finally:
            self.hem_step_caps = None
            self.phase_kinetics_step_caps = None
            self._phase_kinetics_pending_rows = {}
            self._phase_kinetics_eval_events = []


__all__ = [
    "COUPLED_VESSEL_SHA256", "STEP_AUDIT_SHA256",
    "DEFAULT_MOLAR_VOLUME_CSV", "CSV_MOLAR_VOLUME_PHASES",
    "NOMINAL_DENSITY_PROXIES_G_CM3",
    "load_molar_volumes", "shell_envelope_update", "advanced_class_geometry",
    "shell_capacity_exchange", "mix_bulk_after_exchange",
    "equivalent_series_diffusivity", "audit_coupled_transport_moving",
    "MovingBoundaryVessel",
]
