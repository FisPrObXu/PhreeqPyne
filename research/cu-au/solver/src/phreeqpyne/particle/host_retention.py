"""Read-only host-gold retention what-if scenarios on checkpoints.

The pure-phase PHREEQC checkpoint has no structural Au in sulfides, so this
module never populates the modeled ledger. It reports the host gold amount
implied by a caller-supplied uniform host ppm assumption, its depth location
proportional to current host mineral mass, and the host-growth decomposition
between two checkpoints at that same assumed concentration.
"""
from __future__ import annotations

from math import fsum, isfinite

from .comparison import (
    STD_DEPTH_FRACTION_BOUNDARIES,
    depth_interval_phase_moles,
)
from .gold_pathway import GOLD_MOLAR_MASS_G_PER_MOL, host_concentration_decomposition
from .metals import gold_depth_profile, gold_reservoir_ledger

HOST_PHASES = ("Chalcopyrite(alpha)", "Bornite(alpha)")
HOST_RETENTION_CAVEAT = (
    "Synthetic what-if calculation only: the assumed uniform host ppm values are "
    "caller-supplied scenario inputs, not measured concentrations, not calibrated "
    "values, and not thermodynamic partition predictions. Host gold is not added to "
    "the pure-phase PHREEQC ledger; depth location assumes uniform concentration "
    "within each host phase and therefore follows host mineral mass."
)


def _nonnegative_finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite nonnegative number")
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return result


def _positive_finite(value: float, label: str) -> float:
    result = _nonnegative_finite(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _validate_ppm_map(ppm_by_host: dict) -> dict[str, float]:
    if set(ppm_by_host) != set(HOST_PHASES):
        raise ValueError("ppm_by_host must contain exactly the two host phases")
    return {phase: _nonnegative_finite(ppm_by_host[phase], phase) for phase in HOST_PHASES}


def _validate_molar_masses(molar_mass_g_mol: dict) -> dict[str, float]:
    masses = {}
    for phase in HOST_PHASES:
        if phase not in molar_mass_g_mol:
            raise ValueError(f"missing molar mass for {phase}")
        masses[phase] = _positive_finite(molar_mass_g_mol[phase], f"molar mass {phase}")
    return masses


def _validate_boundaries(boundaries: tuple[float, ...]) -> None:
    if (len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != 1.0
            or any(not isfinite(b) for b in boundaries)
            or any(b <= a for a, b in zip(boundaries, boundaries[1:]))):
        raise ValueError("depth band boundaries must increase from 0 to 1")


def uniform_host_gold_mol(
    host_mass_g: float,
    ppm: float,
    *,
    au_molar_mass_g_per_mol: float = GOLD_MOLAR_MASS_G_PER_MOL,
) -> float:
    """Au moles implied by a uniform host ppm, independent of any partition model."""
    mass = _nonnegative_finite(host_mass_g, "host_mass_g")
    concentration = _nonnegative_finite(ppm, "ppm")
    molar_mass = _positive_finite(au_molar_mass_g_per_mol, "au_molar_mass_g_per_mol")
    return mass * concentration * 1.0e-6 / molar_mass


def host_retention_scenario(
    checkpoint: dict,
    molar_mass_g_mol: dict,
    ppm_by_host: dict,
    *,
    boundaries: tuple[float, ...] = STD_DEPTH_FRACTION_BOUNDARIES,
    au_molar_mass_g_per_mol: float = GOLD_MOLAR_MASS_G_PER_MOL,
) -> dict:
    ppm = _validate_ppm_map(ppm_by_host)
    host_molar_masses = _validate_molar_masses(molar_mass_g_mol)
    _validate_boundaries(boundaries)
    au_molar_mass = _positive_finite(au_molar_mass_g_per_mol, "au_molar_mass_g_per_mol")
    ledger = gold_reservoir_ledger(checkpoint)
    profile = gold_depth_profile(checkpoint, boundaries)

    bands = []
    host_mass_totals = {phase: [] for phase in HOST_PHASES}
    host_amount_totals = {phase: [] for phase in HOST_PHASES}
    for f0, f1 in zip(boundaries, boundaries[1:]):
        band_profile = next(
            row for row in profile
            if row["depth_fraction_min"] == f0 and row["depth_fraction_max"] == f1)
        band_mass = {}
        band_amount = {}
        for phase in HOST_PHASES:
            moles = depth_interval_phase_moles(checkpoint, phase, f0, f1)
            mass = moles * host_molar_masses[phase]
            amount = uniform_host_gold_mol(
                mass, ppm[phase], au_molar_mass_g_per_mol=au_molar_mass)
            band_mass[phase] = mass
            band_amount[phase] = amount
            host_mass_totals[phase].append(mass)
            host_amount_totals[phase].append(amount)
        band_total = fsum(band_amount.values())
        modeled_total = band_profile["total_particle_Au_mol"]
        bands.append({
            "depth_fraction_min": f0,
            "depth_fraction_max": f1,
            "host_mass_g": band_mass,
            "assumed_host_Au_mol": band_amount,
            "total_assumed_host_Au_mol": band_total,
            "share_of_particle_host_capacity_pct": None,
            "modeled_aqueous_Au_mol": band_profile["aqueous_Au_mol"],
            "modeled_discrete_Au_element_mol": band_profile["discrete_Au_element_mol"],
            "modeled_other_solid_Au_mol": band_profile["other_modeled_Au_solid_mol"],
            "modeled_total_particle_Au_mol": modeled_total,
            "hypothetical_band_particle_plus_host_Au_mol": modeled_total + band_total,
        })

    total_host_mass = {phase: fsum(values) for phase, values in host_mass_totals.items()}
    total_host_amount = {phase: fsum(values) for phase, values in host_amount_totals.items()}
    total_host = fsum(total_host_amount.values())
    for band in bands:
        band["share_of_particle_host_capacity_pct"] = (
            None if total_host == 0
            else 100.0 * band["total_assumed_host_Au_mol"] / total_host)

    hosts = {}
    for phase in HOST_PHASES:
        amount = total_host_amount[phase]
        hosts[phase] = {
            "assumed_ppm": ppm[phase],
            "host_mass_g": total_host_mass[phase],
            "assumed_host_Au_mol": amount,
            "share_of_total_assumed_host_Au_pct": (
                None if total_host == 0 else 100.0 * amount / total_host),
            "fraction_of_initial_inventory_pct": (
                100.0 * amount / ledger["initial_inventory_Au_mol"]),
        }

    initial_inventory = ledger["initial_inventory_Au_mol"]
    modeled_summary = {
        key: ledger[key] for key in (
            "time_s", "day",
            "bulk_aqueous_Au_mol", "pore_aqueous_Au_mol", "total_aqueous_Au_mol",
            "bulk_discrete_Au_element_mol", "particle_discrete_Au_element_mol",
            "total_discrete_Au_element_mol", "other_modeled_Au_bearing_solid_mol",
            "particle_associated_Au_mol", "total_modeled_Au_mol",
            "initial_inventory_Au_mol", "inventory_residual_mol",
        )
    }
    return {
        "time_s": float(checkpoint["time_s"]),
        "day": float(checkpoint["time_s"]) / 86400.0,
        "scope": {
            "experimental_fit_allowed": False,
            "pure_phase_ledger_modified": False,
            "host_capacity_is_hypothetical": True,
            "scenario_inputs_are_synthetic_or_caller_assumed": True,
        },
        "assumption": (
            "Uniform host ppm within each host phase; host gold amount = host mass "
            "in grams * ppm * 1e-6 / Au molar mass in grams per mole."),
        "distribution_assumption": (
            "Each depth band receives host gold proportional to its current host "
            "mineral mass under the uniform concentration assumption; this is not a "
            "predicted diffusion or partition zonation."),
        "caveat": HOST_RETENTION_CAVEAT,
        "assumed_ppm_by_host": ppm,
        "au_molar_mass_g_per_mol": au_molar_mass,
        "host_molar_mass_g_per_mol": host_molar_masses,
        "modeled_ledger_summary": modeled_summary,
        "hosts": hosts,
        "total_host_mass_g": fsum(total_host_mass.values()),
        "total_assumed_host_Au_mol": total_host,
        "host_capacity_fraction_of_initial_inventory_pct": (
            100.0 * total_host / initial_inventory),
        "capacity_exceeds_initial_inventory": total_host > initial_inventory,
        "remaining_initial_inventory_for_nonhost_reservoirs_mol": (
            initial_inventory - total_host),
        "hypothetical_particle_associated_plus_host_Au_mol": (
            ledger["particle_associated_Au_mol"] + total_host),
        "bands": bands,
    }


def host_retention_change(
    checkpoint_before: dict,
    checkpoint_after: dict,
    molar_mass_g_mol: dict,
    ppm_by_host: dict,
    *,
    boundaries: tuple[float, ...] = STD_DEPTH_FRACTION_BOUNDARIES,
    au_molar_mass_g_per_mol: float = GOLD_MOLAR_MASS_G_PER_MOL,
) -> dict:
    before_time = float(checkpoint_before["time_s"])
    after_time = float(checkpoint_after["time_s"])
    if not isfinite(before_time) or not isfinite(after_time) or after_time <= before_time:
        raise ValueError("checkpoint_after time must be finite and greater than checkpoint_before")
    before = host_retention_scenario(
        checkpoint_before, molar_mass_g_mol, ppm_by_host,
        boundaries=boundaries, au_molar_mass_g_per_mol=au_molar_mass_g_per_mol)
    after = host_retention_scenario(
        checkpoint_after, molar_mass_g_mol, ppm_by_host,
        boundaries=boundaries, au_molar_mass_g_per_mol=au_molar_mass_g_per_mol)

    hosts = {}
    for phase in HOST_PHASES:
        b, a = before["hosts"][phase], after["hosts"][phase]
        hosts[phase] = {
            "host_mass_before_g": b["host_mass_g"],
            "host_mass_after_g": a["host_mass_g"],
            "delta_host_mass_g": a["host_mass_g"] - b["host_mass_g"],
            "assumed_host_Au_before_mol": b["assumed_host_Au_mol"],
            "assumed_host_Au_after_mol": a["assumed_host_Au_mol"],
            "delta_assumed_host_Au_mol": (
                a["assumed_host_Au_mol"] - b["assumed_host_Au_mol"]),
            "constant_ppm_concentration_decomposition": host_concentration_decomposition(
                mass_before_g=b["host_mass_g"],
                mass_after_g=a["host_mass_g"],
                au_before_mol=b["assumed_host_Au_mol"],
                au_after_mol=a["assumed_host_Au_mol"],
                au_molar_mass_g_per_mol=au_molar_mass_g_per_mol),
        }

    bands = []
    for b_band, a_band in zip(before["bands"], after["bands"]):
        if (b_band["depth_fraction_min"] != a_band["depth_fraction_min"]
                or b_band["depth_fraction_max"] != a_band["depth_fraction_max"]):
            raise ValueError("depth band mismatch between checkpoints")
        bands.append({
            "depth_fraction_min": b_band["depth_fraction_min"],
            "depth_fraction_max": b_band["depth_fraction_max"],
            "delta_host_mass_g": {
                phase: (a_band["host_mass_g"][phase] - b_band["host_mass_g"][phase])
                for phase in HOST_PHASES
            },
            "delta_assumed_host_Au_mol": {
                phase: (a_band["assumed_host_Au_mol"][phase]
                         - b_band["assumed_host_Au_mol"][phase])
                for phase in HOST_PHASES
            },
            "delta_total_assumed_host_Au_mol": (
                a_band["total_assumed_host_Au_mol"] - b_band["total_assumed_host_Au_mol"]),
            "before_share_of_particle_host_capacity_pct": (
                b_band["share_of_particle_host_capacity_pct"]),
            "after_share_of_particle_host_capacity_pct": (
                a_band["share_of_particle_host_capacity_pct"]),
        })

    modeled_keys = ("particle_associated_Au_mol", "total_aqueous_Au_mol",
                    "total_discrete_Au_element_mol", "total_modeled_Au_mol")
    modeled_change = {}
    for key in modeled_keys:
        before_value = before["modeled_ledger_summary"][key]
        after_value = after["modeled_ledger_summary"][key]
        modeled_change[key] = {
            "before": before_value,
            "after": after_value,
            "delta": after_value - before_value,
        }
    return {
        "time_s_before": before_time,
        "time_s_after": after_time,
        "dt_s": after_time - before_time,
        "scope": {
            "experimental_fit_allowed": False,
            "pure_phase_ledger_modified": False,
            "host_capacity_is_hypothetical": True,
            "scenario_inputs_are_synthetic_or_caller_assumed": True,
        },
        "assumption": before["assumption"],
        "distribution_assumption": before["distribution_assumption"],
        "caveat": HOST_RETENTION_CAVEAT,
        "assumed_ppm_by_host": before["assumed_ppm_by_host"],
        "total_host_mass_before_g": before["total_host_mass_g"],
        "total_host_mass_after_g": after["total_host_mass_g"],
        "total_assumed_host_Au_before_mol": before["total_assumed_host_Au_mol"],
        "total_assumed_host_Au_after_mol": after["total_assumed_host_Au_mol"],
        "delta_total_assumed_host_Au_mol": (
            after["total_assumed_host_Au_mol"] - before["total_assumed_host_Au_mol"]),
        "hosts": hosts,
        "bands": bands,
        "modeled_ledger_change": modeled_change,
    }
