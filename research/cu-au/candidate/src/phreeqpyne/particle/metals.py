"""P3 independent gold-reservoir ledger and observation helpers.

The pure-phase PHREEQC setup cannot host structural Au inside sulfides, so host
reservoirs remain unresolved and are never filled with discrete Au or zeros.
"""
from __future__ import annotations

import csv
from math import fsum, isfinite
from pathlib import Path

from phreeqpyne.icdr.linked import CHANNELS, STOICH

from .comparison import (
    STD_DEPTH_FRACTION_BOUNDARIES,
    checkpoint_regions,
    depth_interval_channel_moles,
    depth_interval_phase_moles,
)

GOLD_PHASE = "Au(element)"
GOLD_HOST_PHASES = ("Chalcopyrite(alpha)", "Bornite(alpha)")
HOST_GOLD_REASON = (
    "No Au solid-solution or host partitioning model/constants exist in the current "
    "Thermoddem pure-phase PHREEQC setup; host Au cannot be inferred from host mineral "
    "moles or from discrete Au(element)."
)


def _parse_interval(text: str | None, label: str) -> tuple[float, float] | None:
    if text is None or not text.strip():
        return None
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"invalid {label} interval: {text}")
    parts = [part.strip() for part in text[1:-1].split(",")]
    if len(parts) != 2:
        raise ValueError(f"invalid {label} interval: {text}")
    low, high = float(parts[0]), float(parts[1])
    if not isfinite(low) or not isfinite(high) or low < 0 or high < low:
        raise ValueError(f"invalid {label} interval: {text}")
    return low, high


def read_ccp_gold_observations(path: str | Path) -> list[dict]:
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"series", "day", "bounds", "mean", "kind", "plot_bounds", "text_upper"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"missing Ccp_Au columns in {path}")
        rows = []
        for raw in reader:
            series = raw["series"].strip()
            day = float(raw["day"])
            if series not in ("A", "B") or not isfinite(day) or day <= 0:
                raise ValueError(f"invalid Ccp Au observation key: {raw}")
            bounds = _parse_interval(raw["bounds"], "bounds")
            plot_bounds = _parse_interval(raw["plot_bounds"], "plot_bounds")
            mean_text = raw["mean"].strip()
            mean = float(mean_text) if mean_text else None
            if mean is not None and (not isfinite(mean) or mean < 0):
                raise ValueError(f"invalid Ccp Au mean: {raw}")
            text_upper_text = raw["text_upper"].strip()
            text_upper = float(text_upper_text) if text_upper_text else None
            if text_upper is not None and (not isfinite(text_upper) or text_upper < 0):
                raise ValueError(f"invalid Ccp Au text_upper: {raw}")
            kind = raw["kind"].strip()
            if not kind:
                raise ValueError(f"missing Ccp Au kind: {raw}")
            lower_kind = kind.lower()
            below_detection = "below_detection" in lower_kind or "non_detection" in lower_kind
            near_baseline = "near_baseline" in lower_kind
            if bounds is not None:
                ppm_lower, ppm_upper = bounds
                status = "near_baseline_plot_interval" if near_baseline else "reported_bounds_interval"
                interval_source = "bounds"
                if plot_bounds is not None and (plot_bounds[0] < bounds[0] or plot_bounds[1] > bounds[1]):
                    interval_source = "bounds_with_plot_envelope"
            elif plot_bounds is not None:
                ppm_lower, ppm_upper = plot_bounds
                status = "plot_bounds_interval"
                interval_source = "plot_bounds"
            else:
                ppm_lower, ppm_upper = None, None
                status = "left_censored_lod_unavailable" if below_detection else "bounds_unresolved"
                interval_source = None
            rows.append({
                "series": series, "day": day, "kind": kind,
                "unit": "ppm_au_in_host",
                "reported_ppm_lower": ppm_lower,
                "reported_ppm_upper": ppm_upper,
                "interval_source": interval_source,
                "mean_ppm": mean,
                "bounds_ppm": None if bounds is None else list(bounds),
                "plot_bounds_ppm": None if plot_bounds is None else list(plot_bounds),
                "text_upper_ppm": text_upper,
                "lod_ppm": None,
                "lod_status": "unavailable_LA_LOD_ppm_null_in_manuscript_config",
                "left_censored": bool(below_detection and bounds is None),
                "below_detection_semantics": below_detection,
                "near_baseline_plot_only": near_baseline,
                "zero_is_not_a_measurement": True,
                "status": status,
            })
    return rows


def host_gold_mass_g_bounds(host_mass_g: float, ppm_low: float,
                            ppm_high: float | None) -> tuple[float, float | None]:
    if (not isfinite(host_mass_g) or host_mass_g < 0
            or not isfinite(ppm_low) or ppm_low < 0):
        raise ValueError("host mass and lower ppm must be finite and nonnegative")
    if ppm_high is not None and (not isfinite(ppm_high) or ppm_high < ppm_low):
        raise ValueError("ppm_high must be finite and >= ppm_low when given")
    low_g = host_mass_g * ppm_low * 1e-6
    high_g = None if ppm_high is None else host_mass_g * ppm_high * 1e-6
    return low_g, high_g


def gold_reservoir_ledger(checkpoint: dict) -> dict:
    regions = checkpoint_regions(checkpoint)
    au_index = CHANNELS.index("Au")
    initial_inventory = checkpoint.get("initial_inventory")
    if not isinstance(initial_inventory, list) or len(initial_inventory) != len(CHANNELS):
        raise ValueError("checkpoint initial_inventory does not match CHANNELS")
    initial_au_mol = float(initial_inventory[au_index])
    if not isfinite(initial_au_mol) or initial_au_mol <= 0:
        raise ValueError("invalid initial Au inventory")
    au_bearing_phases = {
        phase: counts["Au"] for phase, counts in STOICH.items() if counts.get("Au", 0) > 0
    }
    if GOLD_PHASE not in au_bearing_phases:
        raise ValueError("Au(element) missing from phase stoichiometry")
    bulk_aqueous = fsum(region["channel_total"]["Au"] for region in regions
                        if region["region"] == "bulk")
    pore_aqueous = fsum(region["channel_total"]["Au"] for region in regions
                        if region["region"] == "particle_shell")
    bulk_discrete = fsum(region["phase_mol_total"][GOLD_PHASE] * au_bearing_phases[GOLD_PHASE]
                         for region in regions if region["region"] == "bulk")
    particle_discrete = fsum(region["phase_mol_total"][GOLD_PHASE] * au_bearing_phases[GOLD_PHASE]
                             for region in regions if region["region"] == "particle_shell")
    other_bulk = fsum(
        region["phase_mol_total"][phase] * coeff
        for region in regions if region["region"] == "bulk"
        for phase, coeff in au_bearing_phases.items() if phase != GOLD_PHASE)
    other_particle = fsum(
        region["phase_mol_total"][phase] * coeff
        for region in regions if region["region"] == "particle_shell"
        for phase, coeff in au_bearing_phases.items() if phase != GOLD_PHASE)
    total_aqueous = bulk_aqueous + pore_aqueous
    total_discrete = bulk_discrete + particle_discrete
    other_solid = other_bulk + other_particle
    total_modeled = total_aqueous + total_discrete + other_solid
    particle_associated = pore_aqueous + particle_discrete + other_particle
    bulk_associated = bulk_aqueous + bulk_discrete + other_bulk
    return {
        "series": checkpoint.get("geometry_signature", {}).get("series"),
        "time_s": float(checkpoint["time_s"]),
        "day": float(checkpoint["time_s"]) / 86400.0,
        "bulk_aqueous_Au_mol": bulk_aqueous,
        "pore_aqueous_Au_mol": pore_aqueous,
        "total_aqueous_Au_mol": total_aqueous,
        "bulk_discrete_Au_element_mol": bulk_discrete,
        "particle_discrete_Au_element_mol": particle_discrete,
        "total_discrete_Au_element_mol": total_discrete,
        "other_modeled_Au_bearing_solid_mol": other_solid,
        "other_unresolved_gold_mol": None,
        "chalcopyrite_host_Au_mol": None,
        "bornite_host_Au_mol": None,
        "particle_associated_Au_mol": particle_associated,
        "bulk_associated_Au_mol": bulk_associated,
        "total_modeled_Au_mol": total_modeled,
        "initial_inventory_Au_mol": initial_au_mol,
        "inventory_residual_mol": total_modeled - initial_au_mol,
        "closed_balance_residual_mol": total_modeled - (
            total_aqueous + total_discrete + other_solid),
        "particle_associated_fraction_of_initial_pct": 100.0 * particle_associated / initial_au_mol,
        "discrete_gold_fraction_of_initial_pct": 100.0 * total_discrete / initial_au_mol,
        "aqueous_gold_fraction_of_initial_pct": 100.0 * total_aqueous / initial_au_mol,
        "host_gold_status": "not_modeled_pure_phase_no_Au_solid_solution",
        "unresolved_reservoirs": {
            "chalcopyrite_host_Au": HOST_GOLD_REASON,
            "bornite_host_Au": HOST_GOLD_REASON,
            "other_unresolved_gold": (
                "No experimental representative host mass, LOD, or unmodeled reservoir "
                "assignment is available; cannot populate an 'other' experimental reservoir."),
        },
        "experimental_fit_allowed": False,
    }


def gold_depth_profile(checkpoint: dict,
                       boundaries: tuple[float, ...] = STD_DEPTH_FRACTION_BOUNDARIES) -> list[dict]:
    if (len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != 1.0
            or any(b <= a for a, b in zip(boundaries, boundaries[1:]))):
        raise ValueError("depth band boundaries must increase from 0 to 1")
    other_gold_phases = {p: c["Au"] for p, c in STOICH.items()
                         if c.get("Au", 0) > 0 and p != GOLD_PHASE}
    particle_total = fsum(
        region["channel_total"]["Au"] + region["phase_mol_total"][GOLD_PHASE]
        + fsum(region["phase_mol_total"][p] * coeff for p, coeff in other_gold_phases.items())
        for region in checkpoint_regions(checkpoint)
        if region["region"] == "particle_shell")
    rows = []
    for f0, f1 in zip(boundaries, boundaries[1:]):
        aqueous = depth_interval_channel_moles(checkpoint, "Au", f0, f1)
        discrete = depth_interval_phase_moles(checkpoint, GOLD_PHASE, f0, f1)
        other = fsum(depth_interval_phase_moles(checkpoint, phase, f0, f1) * coeff
                     for phase, coeff in other_gold_phases.items())
        total = aqueous + discrete + other
        rows.append({
            "depth_fraction_min": f0, "depth_fraction_max": f1,
            "aqueous_Au_mol": aqueous,
            "discrete_Au_element_mol": discrete,
            "other_modeled_Au_solid_mol": other,
            "total_particle_Au_mol": total,
            "discrete_fraction_of_band_Au_pct": (100.0 * discrete / total if total > 0 else None),
            "band_fraction_of_particle_Au_pct": (
                100.0 * total / particle_total if particle_total > 0 else None),
        })
    return rows


def _cumulative_au_transport(checkpoint: dict) -> dict:
    au_index = CHANNELS.index("Au")
    bulk_raw = checkpoint.get("cumulative_bulk_transport_mol")
    class_raw = checkpoint.get("cumulative_class_transport_mol")
    if not isinstance(bulk_raw, list) or len(bulk_raw) != len(CHANNELS):
        raise ValueError("invalid cumulative bulk transport shape")
    if not isinstance(class_raw, list) or not class_raw:
        raise ValueError("invalid cumulative class transport shape")
    class_values = []
    for row in class_raw:
        if not isinstance(row, list) or len(row) != len(CHANNELS):
            raise ValueError("invalid cumulative class transport row")
        class_values.append(float(row[au_index]))
    bulk_value = float(bulk_raw[au_index])
    class_sum = fsum(class_values)
    return {
        "bulk_cumulative_Au_mol": bulk_value,
        "sum_class_cumulative_Au_mol": class_sum,
        "bulk_to_particle_cumulative_Au_mol": class_sum,
        "transport_consistency_residual_mol": bulk_value + class_sum,
    }


def gold_flux_timeline(checkpoint_entries: list[tuple[float, dict]]) -> list[dict]:
    if not checkpoint_entries:
        raise ValueError("checkpoint entries are required")
    ordered = sorted(checkpoint_entries, key=lambda item: item[0])
    rows = []
    previous = None
    for time_s, checkpoint in ordered:
        if abs(float(checkpoint["time_s"]) - float(time_s)) > 1e-6 * max(1.0, abs(float(time_s))):
            raise ValueError("checkpoint time mismatch in gold flux timeline")
        ledger = gold_reservoir_ledger(checkpoint)
        transport = _cumulative_au_transport(checkpoint)
        row = {
            "time_s": float(time_s),
            "day": float(time_s) / 86400.0,
            "total_aqueous_Au_mol": ledger["total_aqueous_Au_mol"],
            "total_discrete_Au_element_mol": ledger["total_discrete_Au_element_mol"],
            "total_modeled_Au_mol": ledger["total_modeled_Au_mol"],
            "interval_start_s": None,
            "interval_duration_s": None,
            "interval_delta_aqueous_Au_mol": None,
            "interval_delta_discrete_Au_element_mol": None,
            "interval_delta_total_Au_mol": None,
            "interval_net_discrete_phase_growth_mol": None,
            "interval_bulk_to_particle_Au_transport_mol": None,
            **transport,
        }
        if previous is not None:
            row.update({
                "interval_start_s": previous["time_s"],
                "interval_duration_s": float(time_s) - previous["time_s"],
                "interval_delta_aqueous_Au_mol":
                    ledger["total_aqueous_Au_mol"] - previous["total_aqueous_Au_mol"],
                "interval_delta_discrete_Au_element_mol":
                    ledger["total_discrete_Au_element_mol"] - previous["total_discrete_Au_element_mol"],
                "interval_delta_total_Au_mol":
                    ledger["total_modeled_Au_mol"] - previous["total_modeled_Au_mol"],
                "interval_net_discrete_phase_growth_mol":
                    ledger["total_discrete_Au_element_mol"] - previous["total_discrete_Au_element_mol"],
                "interval_bulk_to_particle_Au_transport_mol":
                    transport["bulk_to_particle_cumulative_Au_mol"]
                    - previous["bulk_to_particle_cumulative_Au_mol"],
            })
        rows.append(row)
        previous = row
    return rows


def gold_mechanism_assessment(ledger_rows: list[dict]) -> dict:
    if len(ledger_rows) < 2:
        raise ValueError("at least two ledger rows are needed")
    ordered = sorted(ledger_rows, key=lambda row: row["time_s"])
    first, last = ordered[0], ordered[-1]
    net_discrete = last["total_discrete_Au_element_mol"] - first["total_discrete_Au_element_mol"]
    net_aqueous = last["total_aqueous_Au_mol"] - first["total_aqueous_Au_mol"]
    net_total = last["total_modeled_Au_mol"] - first["total_modeled_Au_mol"]
    return {
        "experimental_fit_allowed": False,
        "reservoir_support": {
            "aqueous": "modeled_bulk_and_pore",
            "discrete_Au_element": "modeled_pure_phase",
            "chalcopyrite_host_Au": "unresolved_not_modeled",
            "bornite_host_Au": "unresolved_not_modeled",
            "other_unresolved_gold": "unresolved_not_modeled",
        },
        "mechanisms": {
            "direct_fluid_precipitation_or_dissolution": {
                "status": "modeled_as_net_aqueous_to_discrete_phase_change_only",
                "modeled_net_discrete_phase_growth_mol": net_discrete,
                "modeled_net_aqueous_Au_change_mol": net_aqueous,
                "modeled_net_total_Au_change_mol": net_total,
                "caveat": (
                    "Net change between aqueous Au and pure Au(element) phase only; "
                    "gross forward/backward events, kinetic surface precipitation, and "
                    "host-mediated pathways are not resolved."),
            },
            "host_mineral_release": {
                "status": "not_modeled", "value_mol": None,
                "reason": HOST_GOLD_REASON,
            },
            "growth_dilution": {
                "status": "not_modeled", "value": None,
                "reason": (
                    "Requires host Au concentration in growing Chalcopyrite/Bornite, "
                    "which the pure-phase setup does not carry."),
            },
            "reprecipitation": {
                "status": "not_modeled", "value_mol": None,
                "reason": (
                    "No host release/solid-solution Au reservoir is available, so "
                    "reprecipitation cannot be distinguished from net Au(element) growth."),
            },
        },
        "particle_retention_summary": {
            "initial_particle_associated_Au_mol": first["particle_associated_Au_mol"],
            "final_particle_associated_Au_mol": last["particle_associated_Au_mol"],
            "initial_discrete_gold_mol": first["total_discrete_Au_element_mol"],
            "final_discrete_gold_mol": last["total_discrete_Au_element_mol"],
            "final_particle_associated_fraction_of_initial_pct":
                last["particle_associated_fraction_of_initial_pct"],
            "final_discrete_gold_fraction_of_initial_pct":
                last["discrete_gold_fraction_of_initial_pct"],
        },
    }
