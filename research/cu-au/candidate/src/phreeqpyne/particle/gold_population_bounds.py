"""Data-constrained conditional population bounds from frozen r2/r3 outputs.

All scenario parameters are synthetic and uncalibrated. Conditional geometry
is not measured grain size, particle count, LOD, or nucleation threshold.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from .model.gold_population import (
    GOLD_MOLAR_MASS_G_PER_MOL,
    SCHEMA_VERSION,
    PopulationScenario,
    SectionalGoldPopulation,
    run_mass_forcing,
)

TARGET_HOURS = (96.0, 216.0)
N1_CONDITIONAL_NOTE = (
    "d_N1=(6V/pi)^(1/3) is a conditional all-gold-in-one-sphere diameter, "
    "not measured grain size, LOD, or nucleation threshold"
)
SYNTHETIC_NOTE = (
    "synthetic sensitivity scenario; seed_radius_um=1e-3 and "
    "nucleation_fraction are numerical assumptions, not calibrated or "
    "measured values"
)
BROWNIAN_NOTE = (
    "free-suspension Brownian upper-limit estimate using conditional "
    "counts/diameters and outer-shell pore volume; particles may be "
    "immobilized/stabilized in solid and this is not a measured rate"
)
BROWNIAN_LIMITATIONS = (
    "Conditional geometry and assumed uniform free suspension; not measured "
    "particle size/count, not calibrated aggregation, and not evidence of "
    "observed aggregation or visible gold particles."
)
POPULATION_BOUNDS_LIMITATIONS = (
    "Synthetic, uncalibrated conditional population bounds. Scenario "
    "parameters are numerical assumptions; below-grid and above-grid mass "
    "and count are routed to explicit terminal boundary reservoirs. This "
    "analysis does not establish measured particle size, 3D particle count, "
    "LOD, nucleation threshold, observed aggregation, or observable local "
    "gold particles."
)

POPULATION_CASES = (
    "M0m4t3600B",
    "M3m4t3600B",
    "M1m4t3600A",
    "M1m4t3600B",
    "M2m4t3600B",
    "G2m4t3600B",
)
SCENARIO_SPECS = (
    ("growth_only_area", 0.0, "area_proportional", "none", None, 0.0),
    ("growth_only_mass", 0.0, "mass_proportional", "none", None, 0.0),
    ("nucleation_1pct_area", 0.01, "area_proportional", "none", None, 0.0),
    ("nucleation_10pct_area", 0.10, "area_proportional", "none", None, 0.0),
    ("nucleation_10pct_mass", 0.10, "mass_proportional", "none", None, 0.0),
    ("nucleation_1pct_after_day4_area", 0.0, "area_proportional", "none",
     (96.0, 0.01), 0.0),
    ("nucleation_10pct_after_day4_area", 0.0, "area_proportional", "none",
     (96.0, 0.10), 0.0),
    ("aggregation_constant_k1e-27", 0.0, "area_proportional", "constant",
     None, 1.0e-27),
    ("aggregation_constant_k5e-27", 0.0, "area_proportional", "constant",
     None, 5.0e-27),
)

_BROWNIAN_DEFAULTS = PopulationScenario(enabled=True)
BROWNIAN_TEMPERATURE_K = _BROWNIAN_DEFAULTS.temperature_K
BROWNIAN_VISCOSITY_PA_S = _BROWNIAN_DEFAULTS.viscosity_Pa_s
BROWNIAN_EFFECTIVE_VOLUME_M3 = _BROWNIAN_DEFAULTS.effective_volume_m3
BROWNIAN_WINDOW_S = 5.0 * 86400.0


def r2_constraints(states: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, group in states.groupby("case", sort=True):
        group = group.sort_values("step")
        by_hour = {}
        for target in TARGET_HOURS:
            hit = group[np.isclose(
                group["hour"].to_numpy(float), target,
                rtol=0.0, atol=1.0e-9)]
            if len(hit) != 1:
                raise RuntimeError(
                    f"r2 case={case} target={target} exact rows={len(hit)}")
            by_hour[target] = hit.iloc[0]
        r4, r9 = by_hour[96.0], by_hour[216.0]
        rim_ratio = float(r9["rim_Au_um3"]) / float(r4["rim_Au_um3"])
        ng_ratio = float(r9["rim_ng"]) / float(r4["rim_ng"])
        if abs(rim_ratio - ng_ratio) > 1.0e-12 * max(rim_ratio, 1.0):
            raise RuntimeError(f"mass/volume ratio mismatch for {case}")
        grain_ratio = (
            float(r9["grain_Au_um3"]) / float(r4["grain_Au_um3"]))
        rows.append({
            "case": case,
            "basis": str(r4["basis"]),
            "hour4": float(r4["hour"]),
            "hour9": float(r9["hour"]),
            "X_Hem_day4": float(r4["X_Hem"]),
            "X_Hem_day9": float(r9["X_Hem"]),
            "R_um_day4": float(r4["R_um"]),
            "R_um_day9": float(r9["R_um"]),
            "rim_ng_day4": float(r4["rim_ng"]),
            "rim_ng_day9": float(r9["rim_ng"]),
            "rim_Au_um3_day4": float(r4["rim_Au_um3"]),
            "rim_Au_um3_day9": float(r9["rim_Au_um3"]),
            "rim_Au_vol_pct_day4": float(r4["rim_Au_vol_pct"]),
            "rim_Au_vol_pct_day9": float(r9["rim_Au_vol_pct"]),
            "rim_volume_ratio_day4_to_day9": rim_ratio,
            "rim_ng_ratio_day4_to_day9": ng_ratio,
            "grain_volume_ratio_day4_to_day9": grain_ratio,
            "rim_volume_fraction_ratio_day4_to_day9": (
                float(r9["rim_Au_vol_pct"])
                / float(r4["rim_Au_vol_pct"])),
            "rim_solid_volume_ratio_day4_to_day9": (
                float(r9["rim_solid_um3"])
                / float(r4["rim_solid_um3"])),
            "d_rim_N1_um_day4": float(r4["rim_one_sphere_um"]),
            "d_rim_N1_um_day9": float(r9["rim_one_sphere_um"]),
            "N_ratio_max_if_mean_volume_nondecreasing": rim_ratio,
            "d_ratio_at_fixed_N": rim_ratio ** (1.0 / 3.0),
            "d_ratio_if_N_ratio_equals_volume_ratio": 1.0,
            "d_ratio_at_N_ratio_2x_volume_ratio": (1.0 / 2.0) ** (1.0 / 3.0),
        })
    return pd.DataFrame(rows)


def r3_v1e_constraints(endpoints: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for prefix in ("freshA", "freshB", "PKcomboA"):
        sub = endpoints[
            endpoints["label"].str.startswith(prefix + "_")].copy()
        by_hour = {}
        for target in TARGET_HOURS:
            hit = sub[np.isclose(
                sub["target_h"].to_numpy(float), target,
                rtol=0.0, atol=1.0e-9)]
            if len(hit) != 1:
                raise RuntimeError(
                    f"r3 prefix={prefix} target={target} rows={len(hit)}")
            by_hour[target] = hit.iloc[0]
        r4, r9 = by_hour[96.0], by_hour[216.0]
        rim_ratio = (
            float(r9["rim_Au_ng_pp"]) / float(r4["rim_Au_ng_pp"]))
        grain_ratio = (
            float(r9["grain_Au_ng_pp"]) / float(r4["grain_Au_ng_pp"]))
        fixed_ratio = (
            float(r9["fixed_Au_ng_pp"]) / float(r4["fixed_Au_ng_pp"]))
        d4 = float(r4["rim_one_sphere_diam_um_N1_assumed"])
        d9 = float(r9["rim_one_sphere_diam_um_N1_assumed"])
        if abs((d9 / d4) ** 3 - rim_ratio) > 1.0e-6 * rim_ratio:
            raise RuntimeError(
                f"r3 diameter/volume consistency failed for {prefix}")
        rows.append({
            "label": prefix,
            "series": str(r4["series"]),
            "X_Hem_day4": float(r4["X_Hem"]),
            "X_Hem_day9": float(r9["X_Hem"]),
            "rim_Au_ng_pp_day4": float(r4["rim_Au_ng_pp"]),
            "rim_Au_ng_pp_day9": float(r9["rim_Au_ng_pp"]),
            "grain_Au_ng_pp_day4": float(r4["grain_Au_ng_pp"]),
            "grain_Au_ng_pp_day9": float(r9["grain_Au_ng_pp"]),
            "fixed_Au_ng_pp_day4": float(r4["fixed_Au_ng_pp"]),
            "fixed_Au_ng_pp_day9": float(r9["fixed_Au_ng_pp"]),
            "rim_Au_vol_pct_day4": float(r4["rim_Au_vol_pct"]),
            "rim_Au_vol_pct_day9": float(r9["rim_Au_vol_pct"]),
            "rim_ng_ratio_day4_to_day9": rim_ratio,
            "grain_ng_ratio_day4_to_day9": grain_ratio,
            "fixed_ng_ratio_day4_to_day9": fixed_ratio,
            "d_rim_N1_um_day4": d4,
            "d_rim_N1_um_day9": d9,
            "N_ratio_max_if_mean_volume_nondecreasing": rim_ratio,
            "d_ratio_at_fixed_N": rim_ratio ** (1.0 / 3.0),
        })
    return pd.DataFrame(rows)


def conditional_bounds(r2: pd.DataFrame) -> pd.DataFrame:
    representative = r2[r2["basis"] == "representative"].copy()
    if len(representative) != 20:
        raise RuntimeError(
            f"expected 20 representative r2 cases, got {len(representative)}")
    ratio_min = float(
        representative["rim_volume_ratio_day4_to_day9"].min())
    ratio_max = float(
        representative["rim_volume_ratio_day4_to_day9"].max())
    q_values = [
        0.1, 0.5, 1.0, 1.5, 1.7233388548768427, 1.814742028568553,
        2.0, 5.0, 10.0, 100.0, 1.0e3, 1.0e6,
    ]
    rows = []
    for factor in q_values:
        d_lo = (ratio_min / factor) ** (1.0 / 3.0)
        d_hi = (ratio_max / factor) ** (1.0 / 3.0)
        if factor < ratio_min:
            classification = (
                "mean_volume_increases_for_entire_volume_ratio_range")
        elif factor > ratio_max:
            classification = (
                "mean_volume_decreases_for_entire_volume_ratio_range")
        else:
            classification = (
                "crosses_mean_volume_equal_at_boundary_or_within_range")
        rows.append({
            "N_ratio_day9_over_day4": factor,
            "d_ratio_low_bound": d_lo,
            "d_ratio_high_bound": d_hi,
            "classification": classification,
            "note": (
                "d9/d4=(V9/V4/q)^(1/3), equal-density/monodisperse "
                "conditional"),
        })
    out = pd.DataFrame(rows)
    out.attrs = {
        "m_min": ratio_min,
        "m_max": ratio_max,
        "d_N1_um_day4_min": float(
            representative["d_rim_N1_um_day4"].min()),
        "d_N1_um_day4_max": float(
            representative["d_rim_N1_um_day4"].max()),
        "d_N1_um_day9_min": float(
            representative["d_rim_N1_um_day9"].min()),
        "d_N1_um_day9_max": float(
            representative["d_rim_N1_um_day9"].max()),
        "fixed_N_d_ratio_min": ratio_min ** (1.0 / 3.0),
        "fixed_N_d_ratio_max": ratio_max ** (1.0 / 3.0),
    }
    return out


def find_step_at_hour(history: list[dict[str, Any]], hour: float) -> dict[str, Any]:
    target = hour * 3600.0
    for record in history:
        if abs(record["time_s"] - target) <= 1.0e-6 * max(target, 1.0):
            return record
    raise RuntimeError(f"no forced step at hour {hour}")


def run_post_day4_scenario(
        t_s: np.ndarray, mass_mol: np.ndarray,
        scenario: PopulationScenario, post_hour: float, post_nf: float,
        grid_max_mol: float) -> tuple[SectionalGoldPopulation, list[dict[str, Any]]]:
    if t_s[0] != 0.0 or mass_mol[0] != 0.0:
        raise RuntimeError(
            "post-day4 driver expects zero initial time/mass")
    if not (math.isfinite(post_nf) and 0.0 <= post_nf <= 1.0):
        raise ValueError("post_nf must be within [0, 1]")
    scenario.validate()
    population = SectionalGoldPopulation(
        scenario, grid_max_mol=grid_max_mol)
    history: list[dict[str, Any]] = []
    for index in range(1, len(t_s)):
        if t_s[index] > post_hour * 3600.0:
            population.scenario.nucleation_fraction = float(post_nf)
            population.scenario.validate()
        dt = float(t_s[index] - t_s[index - 1])
        delta = float(mass_mol[index] - mass_mol[index - 1])
        history.append(population.apply_mass_increment(delta, dt))
    return population, history


def _population_scenario(
        name: str, nucleation_fraction: float, growth_law: str,
        aggregation_kernel: str, aggregation_constant: float) -> PopulationScenario:
    return PopulationScenario(
        enabled=True,
        seed_radius_um=1.0e-3,
        nucleation_fraction=nucleation_fraction,
        growth_law=growth_law,
        dissolution_law="area_proportional",
        aggregation_kernel=aggregation_kernel,
        aggregation_constant_m3_per_s=aggregation_constant,
        bins_per_decade=8,
        label=name,
        note=SYNTHETIC_NOTE,
    )


def run_population_scenarios(states: pd.DataFrame) -> pd.DataFrame:
    mol_per_ng = 1.0e-9 / GOLD_MOLAR_MASS_G_PER_MOL
    summary_rows: list[dict[str, Any]] = []

    for case in POPULATION_CASES:
        group = states[states["case"] == case].sort_values("step")
        if len(group) == 0:
            raise RuntimeError(f"case missing from states: {case}")
        t_s = group["hour"].to_numpy(float) * 3600.0
        mass_mol = group["rim_ng"].to_numpy(float) * mol_per_ng
        if mass_mol[0] != 0.0:
            raise RuntimeError(
                f"case={case} initial rim gold is not zero")
        if np.any(np.diff(mass_mol) < -1.0e-18):
            raise RuntimeError(
                f"case={case} has negative rim gold increment")
        grid_max = float(mass_mol.max()) * 1.25
        for (name, nucleation_fraction, growth_law, kernel,
             post_schedule, aggregation_constant) in SCENARIO_SPECS:
            scenario = _population_scenario(
                name, nucleation_fraction, growth_law, kernel,
                aggregation_constant)
            start = time.time()
            if post_schedule is None:
                schedule_label = f"constant_{nucleation_fraction}"
                switch_hour = math.nan
                after_switch = math.nan
                population, history = run_mass_forcing(
                    t_s, mass_mol, scenario, grid_max_mol=grid_max)
            else:
                switch_hour, after_switch = post_schedule
                schedule_label = (
                    f"0_before_{switch_hour:g}h_then_{after_switch:g}_after")
                population, history = run_post_day4_scenario(
                    t_s, mass_mol, scenario, switch_hour, after_switch,
                    grid_max)
            wall = time.time() - start
            rec4 = find_step_at_hour(history, 96.0)
            rec9 = find_step_at_hour(history, 216.0)
            n4 = float(rec4["total_count_per_grain"])
            n9 = float(rec9["total_count_per_grain"])
            if n4 <= 0.0 or n9 <= 0.0:
                raise RuntimeError(f"zero count in {case}/{name}")
            d4 = float(rec4["d_equiv_um"])
            d9 = float(rec9["d_equiv_um"])
            expected_final = float(mass_mol[-1])
            relative_error = (
                abs(population.total_mass_mol - expected_final)
                / max(expected_final, 1.0e-30))
            boundary_mass = (
                population.subgrid_mass_mol + population.overflow_mass_mol)
            summary_rows.append({
                "case": case,
                "scenario": name,
                "schema_version": SCHEMA_VERSION,
                "synthetic_uncalibrated": True,
                "calibrated": False,
                "seed_radius_um_synthetic": scenario.seed_radius_um,
                "nucleation_fraction_synthetic": nucleation_fraction,
                "nucleation_schedule_synthetic": schedule_label,
                "nucleation_switch_hour_synthetic": switch_hour,
                "nucleation_after_switch_synthetic": after_switch,
                "growth_law": growth_law,
                "aggregation_kernel": kernel,
                "aggregation_constant_m3_per_s_synthetic":
                    aggregation_constant,
                "grid_nodes": int(len(population.m_nodes)),
                "grid_min_mol": float(population.grid_min_mol),
                "grid_max_mol": float(population.grid_max_mol),
                "steps": len(history),
                "wall_s": wall,
                "N4_per_grain": n4,
                "N9_per_grain": n9,
                "resolved_N4_per_grain":
                    float(rec4["resolved_count_per_grain"]),
                "resolved_N9_per_grain":
                    float(rec9["resolved_count_per_grain"]),
                "N_ratio_day9_over_day4": n9 / n4,
                "d_equiv_um_day4": d4,
                "d_equiv_um_day9": d9,
                "d_equiv_all_tracked_um_day4":
                    float(rec4["d_equiv_all_tracked_um"]),
                "d_equiv_all_tracked_um_day9":
                    float(rec9["d_equiv_all_tracked_um"]),
                "d_equiv_ratio_day9_over_day4": d9 / d4,
                "d_number_mean_um_day9":
                    float(rec9["d_number_mean_um"]),
                "d_number_relative_std_day9":
                    float(rec9["d_number_relative_std"]),
                "occupied_bins_day9": int(rec9["occupied_bins"]),
                "au_particle_volume_um3_per_grain_day9":
                    float(rec9["au_particle_volume_um3_per_grain"]),
                "subgrid_mass_mol_final":
                    float(population.subgrid_mass_mol),
                "subgrid_count_final":
                    float(population.subgrid_count),
                "overflow_mass_mol_final":
                    float(population.overflow_mass_mol),
                "overflow_count_final":
                    float(population.overflow_count),
                "boundary_mass_mol_final": float(boundary_mass),
                "boundary_mass_fraction_final": (
                    boundary_mass / max(population.total_mass_mol, 1.0e-30)),
                "relative_mass_error_final": relative_error,
                "mass_closure_error_max_mol":
                    float(population.mass_closure_error_max_mol),
                "final_mass_mol": float(population.total_mass_mol),
                "expected_final_mass_mol": expected_final,
            })
    return pd.DataFrame(summary_rows)


def brownian_equal_sphere_kernel(
        temperature_K: float = BROWNIAN_TEMPERATURE_K,
        viscosity_Pa_s: float = BROWNIAN_VISCOSITY_PA_S) -> float:
    if not (math.isfinite(temperature_K) and temperature_K > 0.0):
        raise ValueError("temperature_K must be positive finite")
    if not (math.isfinite(viscosity_Pa_s) and viscosity_Pa_s > 0.0):
        raise ValueError("viscosity_Pa_s must be positive finite")
    return 8.0 * 1.380649e-23 * temperature_K / (3.0 * viscosity_Pa_s)


def brownian_aggregation_table(
        scenarios: pd.DataFrame, *,
        temperature_K: float = BROWNIAN_TEMPERATURE_K,
        viscosity_Pa_s: float = BROWNIAN_VISCOSITY_PA_S,
        effective_volume_m3: float = BROWNIAN_EFFECTIVE_VOLUME_M3,
        window_s: float = BROWNIAN_WINDOW_S) -> pd.DataFrame:
    beta_ii = brownian_equal_sphere_kernel(
        temperature_K=temperature_K, viscosity_Pa_s=viscosity_Pa_s)
    rows = []
    for _, record in scenarios.iterrows():
        for day in (4, 9):
            count = float(record[f"N{day}_per_grain"])
            diameter_um = float(record[f"d_equiv_um_day{day}"])
            radius_m = 0.5 * diameter_um * 1.0e-6
            number_density = count / effective_volume_m3
            lam = beta_ii * number_density
            tau = 1.0 / lam if lam > 0.0 else math.inf
            rows.append({
                "case": record["case"],
                "scenario": record["scenario"],
                "day": day,
                "synthetic_uncalibrated": True,
                "calibrated": False,
                "N_per_grain": count,
                "d_equiv_um_conditional": diameter_um,
                "r_equiv_m_conditional": radius_m,
                "effective_volume_m3_assumed": effective_volume_m3,
                "N_number_density_m3_assumed_uniform": number_density,
                "brownian_kernel_equal_spheres_m3_per_s": beta_ii,
                "brownian_collision_timescale_s": tau,
                "brownian_Da_over_5days": (
                    window_s / tau if tau > 0.0 else math.inf),
                "sticking_efficiency_for_tau_5days": (
                    min(1.0, 1.0 / (lam * window_s))
                    if lam > 0.0 else math.nan),
                "sticking_efficiency_for_tau_1day": (
                    min(1.0, 1.0 / (lam * 86400.0))
                    if lam > 0.0 else math.nan),
                "note": BROWNIAN_NOTE,
            })
    return pd.DataFrame(rows)


def brownian_grouped_timescales(table: pd.DataFrame) -> pd.DataFrame:
    return table.groupby("scenario").agg(
        tau_min_s=("brownian_collision_timescale_s", "min"),
        tau_max_s=("brownian_collision_timescale_s", "max"),
        Da_min=("brownian_Da_over_5days", "min"),
        Da_max=("brownian_Da_over_5days", "max"),
        alpha_tau5d_min=("sticking_efficiency_for_tau_5days", "min"),
        alpha_tau5d_max=("sticking_efficiency_for_tau_5days", "max"),
    ).reset_index()
