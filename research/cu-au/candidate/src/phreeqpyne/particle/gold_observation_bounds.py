"""Read-only capacity bounds from manuscript Au-in-host observations and model checkpoints."""
from __future__ import annotations

from math import isfinite

from .comparison import STD_DEPTH_FRACTION_BOUNDARIES, depth_interval_phase_moles
from .gold_pathway import GOLD_MOLAR_MASS_G_PER_MOL
from .host_retention import HOST_PHASES, uniform_host_gold_mol
from .metals import gold_reservoir_ledger

GOLD_OBSERVATION_BOUNDS_CAVEAT = (
    "Diagnostic only, not an experimental fit: reported or plot-read Au-in-host "
    "ppm intervals are applied to modeled host mineral masses from existing P2 "
    "checkpoints whose phase assemblage FAILED P2 validation. The resulting "
    "capacity bounds test inventory consistency of that modeled host mass, not "
    "the real experiment; bornite Au is unobserved, the host gold is hypothetical "
    "and is not added to the pure-phase PHREEQC ledger, and no thermodynamic "
    "partition model is implied."
)

_ASSUMPTION = (
    "Observed host ppm interval is assumed uniform across the modeled host phase; "
    "host gold capacity bounds use host mass * ppm * 1e-6 / Au molar mass."
)


def _finite_nonnegative(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return value


def _positive_finite(value: float, label: str) -> float:
    value = _finite_nonnegative(value, label)
    if value <= 0.0:
        raise ValueError(f"{label} must be positive")
    return value


def _validate_boundaries(boundaries: tuple[float, ...]) -> None:
    if len(boundaries) < 2:
        raise ValueError("boundaries must contain at least two values")
    values = [float(item) for item in boundaries]
    if values[0] != 0.0 or values[-1] != 1.0:
        raise ValueError("boundaries must start at 0.0 and end at 1.0")
    if any(not isfinite(item) for item in values):
        raise ValueError("boundaries must be finite")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError("boundaries must be strictly increasing")


def observation_host_capacity(
    checkpoint: dict,
    molar_mass_g_mol: dict,
    observation: dict,
    *,
    host_phase: str = "Chalcopyrite(alpha)",
    boundaries: tuple[float, ...] = STD_DEPTH_FRACTION_BOUNDARIES,
    au_molar_mass_g_per_mol: float = GOLD_MOLAR_MASS_G_PER_MOL,
) -> dict:
    if host_phase not in HOST_PHASES:
        raise ValueError(f"host_phase must be one of {HOST_PHASES}")
    if not isinstance(molar_mass_g_mol, dict) or host_phase not in molar_mass_g_mol:
        raise ValueError("molar_mass_g_mol must provide host_phase")
    host_molar_mass = _positive_finite(molar_mass_g_mol[host_phase], "host molar mass")
    au_molar_mass = _positive_finite(au_molar_mass_g_per_mol, "Au molar mass")
    _validate_boundaries(boundaries)

    if "time_s" not in checkpoint:
        raise ValueError("checkpoint must contain time_s")
    time_s = _finite_nonnegative(checkpoint["time_s"], "checkpoint time_s")
    day = time_s / 86400.0
    geometry = checkpoint.get("geometry_signature", {})
    obs_series = observation.get("series")
    obs_day = observation.get("day")
    if obs_series is None or obs_day is None:
        raise ValueError("observation must contain series and day")
    if "series" in geometry and obs_series != geometry["series"]:
        raise ValueError("observation series does not match checkpoint series")
    obs_day = _finite_nonnegative(obs_day, "observation day")
    if abs(obs_day - day) > 1e-6:
        raise ValueError("observation day does not match checkpoint time")

    lower = observation.get("reported_ppm_lower")
    upper = observation.get("reported_ppm_upper")
    if (lower is None) != (upper is None):
        raise ValueError("observation ppm bounds must both be null or both numeric")
    if lower is not None:
        lower = _finite_nonnegative(lower, "observation lower ppm")
        upper = _finite_nonnegative(upper, "observation upper ppm")
        if upper < lower:
            raise ValueError("observation upper ppm must not be below lower ppm")
        interval_status = "observation_bound_capacity_computed"
    else:
        interval_status = "observation_interval_unavailable"

    ledger = gold_reservoir_ledger(checkpoint)
    initial_inventory = _positive_finite(
        ledger["initial_inventory_Au_mol"], "initial Au inventory")
    band_masses = []
    total_mass = 0.0
    for f0, f1 in zip(boundaries, boundaries[1:]):
        moles = depth_interval_phase_moles(
            checkpoint, host_phase, float(f0), float(f1))
        mass = moles * host_molar_mass
        if not isfinite(mass) or mass < 0.0:
            raise ValueError("computed host band mass must be finite non-negative")
        band_masses.append((float(f0), float(f1), mass))
        total_mass += mass

    if lower is None:
        cap_lower = cap_upper = None
    else:
        cap_lower = uniform_host_gold_mol(
            total_mass, lower, au_molar_mass_g_per_mol=au_molar_mass)
        cap_upper = uniform_host_gold_mol(
            total_mass, upper, au_molar_mass_g_per_mol=au_molar_mass)

    bands = []
    for f0, f1, mass in band_masses:
        if lower is None:
            band_lower = band_upper = None
        else:
            band_lower = uniform_host_gold_mol(
                mass, lower, au_molar_mass_g_per_mol=au_molar_mass)
            band_upper = uniform_host_gold_mol(
                mass, upper, au_molar_mass_g_per_mol=au_molar_mass)
        bands.append({
            "depth_fraction_min": f0,
            "depth_fraction_max": f1,
            "host_mass_g": mass,
            "host_Au_capacity_mol_lower": band_lower,
            "host_Au_capacity_mol_upper": band_upper,
            "share_of_host_mass_pct": (
                None if total_mass == 0.0 else 100.0 * mass / total_mass),
        })

    ledger_keys = (
        "total_aqueous_Au_mol", "total_discrete_Au_element_mol",
        "particle_associated_Au_mol", "total_modeled_Au_mol",
        "initial_inventory_Au_mol", "inventory_residual_Au_mol",
    )
    ledger_summary = {key: ledger.get(key) for key in ledger_keys}
    if interval_status == "observation_bound_capacity_computed":
        exceeds = cap_upper > initial_inventory
        remaining = initial_inventory - cap_upper
        lower_pct = 100.0 * cap_lower / initial_inventory
        upper_pct = 100.0 * cap_upper / initial_inventory
    else:
        exceeds = remaining = lower_pct = upper_pct = None

    return {
        "status": interval_status,
        "checkpoint": {
            "time_s": time_s,
            "day": day,
            "series": geometry.get("series"),
        },
        "observation": {key: observation.get(key) for key in (
            "series", "day", "kind", "unit", "reported_ppm_lower",
            "reported_ppm_upper", "interval_source", "mean_ppm", "bounds_ppm",
            "plot_bounds_ppm", "text_upper_ppm", "lod_ppm", "lod_status",
            "left_censored", "below_detection_semantics",
            "near_baseline_plot_only", "zero_is_not_a_measurement", "status",
        )},
        "host_phase": host_phase,
        "host_molar_mass_g_per_mol": host_molar_mass,
        "au_molar_mass_g_per_mol": au_molar_mass,
        "host_mass_g": total_mass,
        "assumed_ppm_lower": lower,
        "assumed_ppm_upper": upper,
        "host_Au_capacity_mol_lower": cap_lower,
        "host_Au_capacity_mol_upper": cap_upper,
        "capacity_fraction_of_initial_inventory_pct_lower": lower_pct,
        "capacity_fraction_of_initial_inventory_pct_upper": upper_pct,
        "upper_capacity_exceeds_initial_inventory": exceeds,
        "remaining_initial_inventory_at_upper_mol": remaining,
        "modeled_ledger_summary": ledger_summary,
        "bands": bands,
        "assumption": _ASSUMPTION,
        "caveat": GOLD_OBSERVATION_BOUNDS_CAVEAT,
        "scope": {
            "experimental_fit_allowed": False,
            "pure_phase_ledger_modified": False,
            "observation_used_read_only": True,
            "model_host_mass_from_failed_p2_phase_assemblage": True,
            "host_capacity_is_hypothetical": True,
            "thermodynamic_partition_modeled": False,
        },
    }
