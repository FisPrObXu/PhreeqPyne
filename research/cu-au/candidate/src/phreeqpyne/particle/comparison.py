"""P2 experiment comparison on a mass basis, spatial diagnostics, and trend checks."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path

from phreeqpyne.icdr.linked import CHANNELS, STOICH, phase_amounts
from .exploration import phase_deviation_pp

FIVE_PHASE_MAP = {
    "Hem": "Hematite",
    "Ccp": "Chalcopyrite(alpha)",
    "Bn": "Bornite(alpha)",
    "Py": "Pyrite",
    "Mag": "Magnetite",
}
TARGET_PHASE_NAMES = tuple(FIVE_PHASE_MAP.values())
STD_DEPTH_FRACTION_BOUNDARIES = tuple(i / 10.0 for i in range(11))


@dataclass(frozen=True)
class PhaseTargetRow:
    series: str
    day: float
    wt_pct: dict[str, float]
    reading_pp: float
    soft_band_pp: float
    zero_means: str


def load_phase_targets(path: str | Path) -> tuple[PhaseTargetRow, ...]:
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"series", "day", *(f"{code}_wt_pct" for code in FIVE_PHASE_MAP),
                    "sum_pct", "reading_pp", "soft_band_pp", "zero_means"}
        if reader.fieldnames is None or not expected.issubset(reader.fieldnames):
            raise ValueError(f"missing phase target columns in {path}")
        rows = []
        seen = set()
        for raw in reader:
            series = raw["series"].strip()
            day = float(raw["day"])
            key = (series, day)
            if series not in ("A", "B") or not isfinite(day) or day <= 0 or key in seen:
                raise ValueError(f"invalid phase target key: {raw}")
            seen.add(key)
            wt = {code: float(raw[f"{code}_wt_pct"]) for code in FIVE_PHASE_MAP}
            if any(not isfinite(v) or v < 0 or v > 100 for v in wt.values()):
                raise ValueError(f"invalid target wt%: {raw}")
            if abs(fsum(wt.values()) - 100.0) > 0.5:
                raise ValueError(f"target wt% sum out of tolerance: {raw}")
            reading = float(raw["reading_pp"])
            soft = float(raw["soft_band_pp"])
            if not isfinite(reading) or reading <= 0 or not isfinite(soft) or soft <= 0:
                raise ValueError(f"invalid target uncertainty: {raw}")
            zero_means = raw["zero_means"].strip()
            if not zero_means:
                raise ValueError(f"missing zero semantics: {raw}")
            rows.append(PhaseTargetRow(series, day, wt, reading, soft, zero_means))
    return tuple(rows)


def phase_target_map(rows: tuple[PhaseTargetRow, ...]) -> dict[tuple[str, float], PhaseTargetRow]:
    return {(row.series, row.day): row for row in rows}


def phase_molar_masses_g_mol(atomic_g_mol: dict[str, float]) -> dict[str, float]:
    masses = {}
    for phase, counts in STOICH.items():
        mass = 0.0
        for element, count in counts.items():
            if element not in atomic_g_mol:
                raise ValueError(f"missing atomic mass for {element}")
            value = float(atomic_g_mol[element])
            if not isfinite(value) or value <= 0:
                raise ValueError(f"invalid atomic mass for {element}")
            mass += count * value
        masses[phase] = mass
    return masses


def _checked_phase_moles(raw: str) -> dict[str, float]:
    for line in raw.splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] == "-component" and words[1] not in STOICH:
            raise ValueError(f"unrecognized solid phase in checkpoint: {words[1]}")
    parsed = phase_amounts(raw)
    out = {}
    for phase in STOICH:
        value = float(parsed.get(phase, 0.0))
        if not isfinite(value) or value < 0:
            raise ValueError(f"invalid phase moles for {phase}: {value}")
        out[phase] = value
    return out


def _unpack_state(state: dict, capacity_total: float) -> tuple[dict[str, float], dict[str, float]]:
    phase_mol_per_ref = _checked_phase_moles(state["raw"])
    amounts = [float(v) for v in state["amounts"]]
    if len(amounts) != len(CHANNELS):
        raise ValueError("checkpoint channel amount length does not match CHANNELS")
    if any(not isfinite(v) or v < 0 for v in amounts):
        raise ValueError("checkpoint channel amounts must be finite and nonnegative")
    channel_per_ref = dict(zip(CHANNELS, amounts))
    phase_total = {p: capacity_total * v for p, v in phase_mol_per_ref.items()}
    channel_total = {c: capacity_total * v for c, v in channel_per_ref.items()}
    return {"phase_mol_per_ref": phase_mol_per_ref, "channel_per_ref": channel_per_ref,
            "phase_mol_total": phase_total, "channel_total": channel_total}


def checkpoint_regions(checkpoint: dict) -> list[dict]:
    sig = checkpoint["geometry_signature"]
    bulk_capacity = float(sig["bulk_water_kg"])
    if not isfinite(bulk_capacity) or bulk_capacity <= 0:
        raise ValueError("invalid bulk reference capacity")
    if len(checkpoint["bulk"]["amounts"]) != len(CHANNELS):
        raise ValueError("bulk channel amount length mismatch")
    regions = []
    bulk = _unpack_state(checkpoint["bulk"], bulk_capacity)
    regions.append({
        "region": "bulk", "class_name": None, "shell_index": None, "particle_count": 1,
        "reference_capacity": bulk_capacity, "capacity_total": bulk_capacity,
        "particle_radius_m": None, "radius_inner_m": None, "radius_outer_m": None,
        "depth_min_m": None, "depth_max_m": None, "depth_fraction_min": None,
        "depth_fraction_max": None, "thickness_m": None, "shell_volume_fraction": None,
        "domain": checkpoint["bulk"].get("domain"),
        **bulk,
    })
    geometry_classes = sig["classes"]
    state_classes = checkpoint["classes"]
    if len(geometry_classes) != len(state_classes):
        raise ValueError("checkpoint class count mismatch")
    for gclass, sclass in zip(geometry_classes, state_classes):
        if gclass["name"] != sclass["name"]:
            raise ValueError("checkpoint class order mismatch")
        count = float(gclass["count"])
        if not isfinite(count) or count <= 0:
            raise ValueError("invalid class particle count")
        faces = [float(v) for v in gclass["faces"]]
        capacities = [float(v) for v in gclass["capacities"]]
        states = sclass["states"]
        if len(faces) != len(capacities) + 1 or len(states) != len(capacities):
            raise ValueError("checkpoint shell structure mismatch")
        if faces[0] != 0.0 or any(not isfinite(v) for v in faces):
            raise ValueError("invalid shell faces")
        if any(b <= a for a, b in zip(faces, faces[1:])):
            raise ValueError("shell faces must increase strictly")
        radius = faces[-1]
        particle_volume = radius ** 3
        if any(not isfinite(cap) or cap < 0 for cap in capacities):
            raise ValueError("invalid shell reference capacity")
        for index, (state, cap) in enumerate(zip(states, capacities)):
            r_in, r_out = faces[index], faces[index + 1]
            volume_fraction = (r_out ** 3 - r_in ** 3) / particle_volume
            capacity_total = cap * count
            unpacked = _unpack_state(state, capacity_total)
            regions.append({
                "region": "particle_shell", "class_name": gclass["name"],
                "shell_index": index, "particle_count": count,
                "reference_capacity": cap, "capacity_total": capacity_total,
                "particle_radius_m": radius, "radius_inner_m": r_in, "radius_outer_m": r_out,
                "depth_min_m": radius - r_out, "depth_max_m": radius - r_in,
                "depth_fraction_min": (radius - r_out) / radius,
                "depth_fraction_max": (radius - r_in) / radius,
                "thickness_m": r_out - r_in, "shell_volume_fraction": volume_fraction,
                "domain": state.get("domain"),
                **unpacked,
            })
    return regions


def phase_mole_totals(checkpoint: dict) -> dict[str, float]:
    regions = checkpoint_regions(checkpoint)
    return {p: fsum(region["phase_mol_total"][p] for region in regions) for p in STOICH}


def channel_mole_totals(checkpoint: dict) -> dict[str, float]:
    regions = checkpoint_regions(checkpoint)
    return {c: fsum(region["channel_total"][c] for region in regions) for c in CHANNELS}


def phase_mass_g_totals(checkpoint: dict, molar_mass_g_mol: dict[str, float]) -> dict[str, float]:
    for phase in STOICH:
        value = molar_mass_g_mol.get(phase)
        if value is None or not isfinite(value) or value <= 0:
            raise ValueError(f"missing or invalid molar mass for {phase}")
    moles = phase_mole_totals(checkpoint)
    return {phase: moles[phase] * molar_mass_g_mol[phase] for phase in STOICH}


def _interval_fraction_overlap(radius: float, r_in: float, r_out: float,
                               depth_fraction_min: float, depth_fraction_max: float) -> float:
    band_r_lo = radius * (1.0 - depth_fraction_max)
    band_r_hi = radius * (1.0 - depth_fraction_min)
    lo = max(r_in, band_r_lo)
    hi = min(r_out, band_r_hi)
    if hi <= lo:
        return 0.0
    return (hi ** 3 - lo ** 3) / (r_out ** 3 - r_in ** 3)


def _validated_depth_fraction(depth_fraction_min: float, depth_fraction_max: float) -> None:
    if (not isfinite(depth_fraction_min) or not isfinite(depth_fraction_max)
            or depth_fraction_min < 0 or depth_fraction_max > 1
            or depth_fraction_min >= depth_fraction_max):
        raise ValueError("invalid depth fraction interval")


def depth_interval_phase_moles(checkpoint: dict, phase: str, depth_fraction_min: float,
                               depth_fraction_max: float) -> float:
    _validated_depth_fraction(depth_fraction_min, depth_fraction_max)
    if phase not in STOICH:
        raise ValueError(f"unknown phase {phase}")
    total = []
    for region in checkpoint_regions(checkpoint):
        if region["region"] != "particle_shell":
            continue
        frac = _interval_fraction_overlap(
            region["particle_radius_m"], region["radius_inner_m"], region["radius_outer_m"],
            depth_fraction_min, depth_fraction_max)
        total.append(region["phase_mol_total"][phase] * frac)
    return fsum(total)


def depth_interval_channel_moles(checkpoint: dict, channel: str, depth_fraction_min: float,
                                 depth_fraction_max: float) -> float:
    _validated_depth_fraction(depth_fraction_min, depth_fraction_max)
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel}")
    total = []
    for region in checkpoint_regions(checkpoint):
        if region["region"] != "particle_shell":
            continue
        frac = _interval_fraction_overlap(
            region["particle_radius_m"], region["radius_inner_m"], region["radius_outer_m"],
            depth_fraction_min, depth_fraction_max)
        total.append(region["channel_total"][channel] * frac)
    return fsum(total)


def depth_interval_composition(checkpoint: dict, molar_mass_g_mol: dict[str, float],
                               depth_fraction_min: float, depth_fraction_max: float) -> dict:
    phase_mol = {
        phase: depth_interval_phase_moles(checkpoint, phase, depth_fraction_min, depth_fraction_max)
        for phase in STOICH
    }
    phase_mass = {phase: phase_mol[phase] * molar_mass_g_mol[phase] for phase in STOICH}
    five_mass = {code: phase_mass[phase] for code, phase in FIVE_PHASE_MAP.items()}
    five_total = fsum(five_mass.values())
    all_total = fsum(phase_mass.values())
    extra_mass = {p: m for p, m in phase_mass.items() if p not in TARGET_PHASE_NAMES}
    wt_five = ({code: 100.0 * mass / five_total for code, mass in five_mass.items()}
               if five_total > 0 else {code: None for code in FIVE_PHASE_MAP})
    return {
        "depth_fraction_min": depth_fraction_min,
        "depth_fraction_max": depth_fraction_max,
        "phase_mol": phase_mol,
        "phase_mass_g": phase_mass,
        "five_phase_mass_g": five_mass,
        "extra_phase_mass_g": extra_mass,
        "five_phase_total_mass_g": five_total,
        "all_solids_mass_g": all_total,
        "five_phase_wt_pct": wt_five,
        "five_phase_share_of_all_solids_pct": (
            100.0 * five_total / all_total if all_total > 0 else None),
    }


def depth_bands(checkpoint: dict, molar_mass_g_mol: dict[str, float],
                boundaries: tuple[float, ...] = STD_DEPTH_FRACTION_BOUNDARIES) -> list[dict]:
    if (len(boundaries) < 2 or boundaries[0] != 0.0 or boundaries[-1] != 1.0
            or any(b <= a for a, b in zip(boundaries, boundaries[1:]))):
        raise ValueError("depth band boundaries must increase from 0 to 1")
    return [depth_interval_composition(checkpoint, molar_mass_g_mol, a, b)
            for a, b in zip(boundaries, boundaries[1:])]


def depth_front_metrics(initial_checkpoint: dict, current_checkpoint: dict,
                        molar_mass_g_mol: dict[str, float], threshold: float = 0.5,
                        rim_fraction: float = 0.25) -> dict:
    if not isfinite(threshold) or threshold <= 0 or threshold > 1:
        raise ValueError("front threshold must be in (0, 1]")
    if not isfinite(rim_fraction) or rim_fraction <= 0 or rim_fraction >= 0.5:
        raise ValueError("rim fraction must be in (0, 0.5)")
    initial_total_hem = fsum(region["phase_mol_total"]["Hematite"]
                             for region in checkpoint_regions(initial_checkpoint)
                             if region["region"] == "particle_shell")
    current_total_hem = fsum(region["phase_mol_total"]["Hematite"]
                             for region in checkpoint_regions(current_checkpoint)
                             if region["region"] == "particle_shell")
    if initial_total_hem <= 0:
        raise ValueError("initial particle hematite is zero")
    hem_loss_total = 1.0 - current_total_hem / initial_total_hem
    step = 0.1
    band_metrics = []
    for i in range(10):
        f0, f1 = i * step, (i + 1) * step
        h0 = depth_interval_phase_moles(initial_checkpoint, "Hematite", f0, f1)
        h1 = depth_interval_phase_moles(current_checkpoint, "Hematite", f0, f1)
        loss = None if h0 <= 0 else 1.0 - h1 / h0
        band_metrics.append({"depth_fraction_min": f0, "depth_fraction_max": f1,
                             "initial_hematite_mol": h0, "current_hematite_mol": h1,
                             "hematite_loss_fraction": loss})
    front_depth = 0.0
    for band in band_metrics:
        loss = band["hematite_loss_fraction"]
        if loss is not None and loss >= threshold:
            front_depth = band["depth_fraction_max"]
        else:
            break
    outer = depth_interval_composition(current_checkpoint, molar_mass_g_mol, 0.0, step)
    inner = depth_interval_composition(current_checkpoint, molar_mass_g_mol, 1.0 - step, 1.0)
    outer_loss = band_metrics[0]["hematite_loss_fraction"]
    inner_loss = band_metrics[-1]["hematite_loss_fraction"]
    gradient = (None if outer_loss is None or inner_loss is None
                else outer_loss - inner_loss)
    rim = depth_interval_composition(current_checkpoint, molar_mass_g_mol, 0.0, rim_fraction)
    core = depth_interval_composition(current_checkpoint, molar_mass_g_mol,
                                      1.0 - rim_fraction, 1.0)
    rim_bn = rim["five_phase_wt_pct"]["Bn"]
    core_bn = core["five_phase_wt_pct"]["Bn"]
    rim_ccp = rim["five_phase_wt_pct"]["Ccp"]
    core_ccp = core["five_phase_wt_pct"]["Ccp"]
    bn_enrichment = (None if rim_bn is None or core_bn is None else rim_bn - core_bn)
    ccp_enrichment = (None if rim_ccp is None or core_ccp is None else rim_ccp - core_ccp)
    return {
        "depth_fraction_bins": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "band_metrics": band_metrics,
        "initial_hematite_mol": initial_total_hem,
        "current_hematite_mol": current_total_hem,
        "hematite_loss_fraction_total": hem_loss_total,
        "hematite_loss_fraction_outer_band": outer_loss,
        "hematite_loss_fraction_inner_band": inner_loss,
        "outer_minus_inner_loss_fraction": gradient,
        "inward_gradient_positive": None if gradient is None else gradient > 0.0,
        "front_threshold_loss_fraction": threshold,
        "front_depth_fraction": front_depth,
        "rim_depth_fraction": rim_fraction,
        "rim_phase_wt_pct_five": rim["five_phase_wt_pct"],
        "core_phase_wt_pct_five": core["five_phase_wt_pct"],
        "rim_phase_mass_g": rim["phase_mass_g"],
        "core_phase_mass_g": core["phase_mass_g"],
        "bn_rim_enrichment_pp": bn_enrichment,
        "ccp_rim_enrichment_pp": ccp_enrichment,
        "bn_present_in_rim": rim["phase_mol"]["Bornite(alpha)"] > 0,
        "bn_rim_enriched": bool(rim["phase_mol"]["Bornite(alpha)"] > 0
                                and bn_enrichment is not None and bn_enrichment > 0.0),
    }


def compare_phases(checkpoint: dict, molar_mass_g_mol: dict[str, float],
                   target_row: PhaseTargetRow) -> dict:
    series = checkpoint.get("geometry_signature", {}).get("series")
    if series is None or series != target_row.series:
        raise ValueError("checkpoint series does not match phase target row")
    masses = phase_mass_g_totals(checkpoint, molar_mass_g_mol)
    target_masses = {code: masses[phase] for code, phase in FIVE_PHASE_MAP.items()}
    five_total = fsum(target_masses.values())
    all_total = fsum(masses.values())
    extras = {phase: mass for phase, mass in masses.items() if phase not in TARGET_PHASE_NAMES}
    if five_total > 0:
        deviations = phase_deviation_pp(target_masses, target_row.wt_pct, target_row.soft_band_pp)
        deviation_doc = {
            code: {"raw_pp": raw, "excess_over_soft_band_pp": excess}
            for code, (raw, excess) in deviations.items()
        }
        model_wt = {code: 100.0 * mass / five_total for code, mass in target_masses.items()}
    else:
        deviation_doc = {code: None for code in FIVE_PHASE_MAP}
        model_wt = {code: None for code in FIVE_PHASE_MAP}
    sulfides = {
        phase: mass for phase, mass in masses.items()
        if STOICH[phase].get("S", 0) > 0
    }
    return {
        "series": target_row.series,
        "day": target_row.day,
        "time_s": float(checkpoint["time_s"]),
        "target_wt_pct": dict(target_row.wt_pct),
        "reading_pp": target_row.reading_pp,
        "soft_band_pp": target_row.soft_band_pp,
        "zero_means": target_row.zero_means,
        "model_five_phase_mass_g": target_masses,
        "model_five_phase_wt_pct": model_wt,
        "deviation_pp": deviation_doc,
        "model_all_solid_phase_mass_g": masses,
        "model_all_solids_mass_g": all_total,
        "model_five_phase_share_of_all_solids_pct": (
            100.0 * five_total / all_total if all_total > 0 else None),
        "model_extra_phase_mass_g": extras,
        "model_extra_phase_wt_pct_of_all_solids": {
            phase: (100.0 * mass / all_total if all_total > 0 else None)
            for phase, mass in extras.items()
        },
        "model_extra_phases_present": sorted(p for p, m in extras.items() if m > 0),
        "model_all_sulfide_phase_mass_g": sulfides,
        "phase_comparison_valid": bool(five_total > 0),
        "experimental_fit_allowed": False,
    }


def spatial_shell_rows(initial_checkpoint: dict, current_checkpoint: dict,
                       molar_mass_g_mol: dict[str, float]) -> list[dict]:
    def shell_map(checkpoint):
        return {(region["class_name"], region["shell_index"]): region
                for region in checkpoint_regions(checkpoint)
                if region["region"] == "particle_shell"}

    initial_regions = shell_map(initial_checkpoint)
    current_regions = shell_map(current_checkpoint)
    if initial_regions.keys() != current_regions.keys():
        raise ValueError("initial/current shell keys differ")
    rows = []
    for key in initial_regions:
        initial = initial_regions[key]
        current = current_regions[key]
        if (initial["particle_radius_m"] != current["particle_radius_m"]
                or initial["radius_inner_m"] != current["radius_inner_m"]
                or initial["radius_outer_m"] != current["radius_outer_m"]
                or initial["capacity_total"] != current["capacity_total"]):
            raise ValueError("initial/current shell geometry differs")
        hem0 = initial["phase_mol_total"]["Hematite"]
        hem1 = current["phase_mol_total"]["Hematite"]
        mass = {p: current["phase_mol_total"][p] * molar_mass_g_mol[p] for p in STOICH}
        five_mass = {code: mass[phase] for code, phase in FIVE_PHASE_MAP.items()}
        five_total = fsum(five_mass.values())
        rows.append({
            "class_name": current["class_name"],
            "shell_index": current["shell_index"],
            "radius_inner_m": current["radius_inner_m"],
            "radius_outer_m": current["radius_outer_m"],
            "depth_min_m": current["depth_min_m"],
            "depth_max_m": current["depth_max_m"],
            "depth_fraction_min": current["depth_fraction_min"],
            "depth_fraction_max": current["depth_fraction_max"],
            "thickness_m": current["thickness_m"],
            "shell_volume_fraction": current["shell_volume_fraction"],
            "particle_count": current["particle_count"],
            "phase_mol_total": {p: current["phase_mol_total"][p] for p in STOICH},
            "phase_mass_g": mass,
            "five_phase_mass_g": five_mass,
            "five_phase_total_mass_g": five_total,
            "five_phase_wt_pct": (
                {code: 100.0 * m / five_total for code, m in five_mass.items()}
                if five_total > 0 else {code: None for code in FIVE_PHASE_MAP}),
            "initial_hematite_mol": hem0,
            "current_hematite_mol": hem1,
            "hematite_loss_fraction": (None if hem0 <= 0 else 1.0 - hem1 / hem0),
        })
    return rows


def _wt(phase_row: dict | None, code: str, basis: str = "model_five_phase_wt_pct"):
    if phase_row is None:
        return None
    value = phase_row.get(basis, {}).get(code)
    return None if value is None else float(value)


def _target_wt(target_map: dict, series: str, day: float, code: str):
    row = target_map.get((series, float(day)))
    return None if row is None else row.wt_pct.get(code)


def assess_p2_trends(targets: tuple[PhaseTargetRow, ...],
                     phase_by_key: dict[tuple[str, float], dict | None],
                     spatial_by_key: dict[tuple[str, float], dict | None]) -> dict:
    target_map = phase_target_map(targets)
    target_days = sorted({row.day for row in targets})

    def m(series, day, code):
        return _wt(phase_by_key.get((series, float(day))), code)

    def t(series, day, code):
        return _target_wt(target_map, series, day, code)

    trends = []

    a4, b4 = m("A", 4, "Hem"), m("B", 4, "Hem")
    a9, b9 = m("A", 9, "Hem"), m("B", 9, "Hem")
    d4 = None if a4 is None or b4 is None else a4 - b4
    d9 = None if a9 is None or b9 is None else a9 - b9
    ta4, tb4 = t("A", 4, "Hem"), t("B", 4, "Hem")
    ta9, tb9 = t("A", 9, "Hem"), t("B", 9, "Hem")
    match = None if d4 is None or d9 is None else bool(d4 < 0 and d9 < 0)
    trends.append({
        "id": 1,
        "name": "A_early_hematite_residual_lower_than_B",
        "target_observation": "A group residual hematite wt% is lower than B at days 4 and 9",
        "target_metrics": {
            "A_day4_Hem_wt_pct": ta4, "B_day4_Hem_wt_pct": tb4,
            "A_minus_B_day4_wt_pct": None if ta4 is None or tb4 is None else ta4 - tb4,
            "A_day9_Hem_wt_pct": ta9, "B_day9_Hem_wt_pct": tb9,
            "A_minus_B_day9_wt_pct": None if ta9 is None or tb9 is None else ta9 - tb9,
        },
        "model_metrics": {
            "A_day4_Hem_wt_pct": a4, "B_day4_Hem_wt_pct": b4, "A_minus_B_day4_wt_pct": d4,
            "A_day9_Hem_wt_pct": a9, "B_day9_Hem_wt_pct": b9, "A_minus_B_day9_wt_pct": d9,
        },
        "direction_match": match,
        "criterion": "model A Hem five-phase wt% < model B Hem five-phase wt% at both days 4 and 9",
    })

    a_hem_drop = None if m("A", 9, "Hem") is None or m("A", 15, "Hem") is None else m("A", 9, "Hem") - m("A", 15, "Hem")
    b_hem_drop = None if m("B", 9, "Hem") is None or m("B", 15, "Hem") is None else m("B", 9, "Hem") - m("B", 15, "Hem")
    ta_drop = None if t("A", 9, "Hem") is None or t("A", 15, "Hem") is None else t("A", 9, "Hem") - t("A", 15, "Hem")
    tb_drop = None if t("B", 9, "Hem") is None or t("B", 15, "Hem") is None else t("B", 9, "Hem") - t("B", 15, "Hem")
    match = None if a_hem_drop is None or b_hem_drop is None else bool(b_hem_drop > a_hem_drop)
    trends.append({
        "id": 2,
        "name": "B_stronger_hematite_replacement_day9_to_15",
        "target_observation": "B group loses more hematite wt% between days 9 and 15 than A",
        "target_metrics": {
            "A_Hem_wt_pct_drop_9_to_15": ta_drop,
            "B_Hem_wt_pct_drop_9_to_15": tb_drop,
            "B_minus_A_drop_pp": None if ta_drop is None or tb_drop is None else tb_drop - ta_drop,
        },
        "model_metrics": {
            "A_Hem_wt_pct_drop_9_to_15": a_hem_drop,
            "B_Hem_wt_pct_drop_9_to_15": b_hem_drop,
            "B_minus_A_drop_pp": None if a_hem_drop is None or b_hem_drop is None else b_hem_drop - a_hem_drop,
        },
        "direction_match": match,
        "criterion": "model B Hem five-phase wt% drop from day 9 to 15 > model A drop",
    })

    a_dominance = {}
    target_dominance = {}
    for day in target_days:
        row = phase_by_key.get(("A", float(day)))
        if row is None:
            a_dominance[str(day)] = None
            target_dominance[str(day)] = None
            continue
        sulfides = row["model_all_sulfide_phase_mass_g"]
        ccp = sulfides.get("Chalcopyrite(alpha)")
        others = {p: mass for p, mass in sulfides.items() if p != "Chalcopyrite(alpha)"}
        a_dominance[str(day)] = bool(ccp is not None and ccp > 0
                                     and all(ccp > mass for mass in others.values()))
        tc = {code: t("A", day, code) for code in ("Ccp", "Bn", "Py")}
        target_dominance[str(day)] = (
            None if any(v is None for v in tc.values())
            else bool(tc["Ccp"] > tc["Bn"] and tc["Ccp"] > tc["Py"]))
    match = (None if any(v is None for v in a_dominance.values())
             else bool(all(a_dominance.values())))
    trends.append({
        "id": 3,
        "name": "A_chalcopyrite_dominant_sulfide",
        "target_observation": "Chalcopyrite is the dominant sulfide in A at all sampled days",
        "target_metrics": {"Ccp_dominant_by_day": target_dominance},
        "model_metrics": {"Ccp_strictly_largest_sulfide_mass_by_day": a_dominance},
        "direction_match": match,
        "criterion": "model A Chalcopyrite(alpha) mass strictly exceeds every other modeled sulfide phase at days 4, 9, 15, 20",
    })

    bn_b15, bn_b20 = m("B", 15, "Bn"), m("B", 20, "Bn")
    sp15 = spatial_by_key.get(("B", 15.0))
    sp20 = spatial_by_key.get(("B", 20.0))
    rim15 = None if sp15 is None else sp15.get("bn_rim_enriched")
    rim20 = None if sp20 is None else sp20.get("bn_rim_enriched")
    match = (None if any(v is None for v in (bn_b15, bn_b20, rim15, rim20))
             else bool(bn_b15 > 0 and bn_b20 > 0 and rim15 and rim20))
    trends.append({
        "id": 4,
        "name": "B_bornite_rim_zoning",
        "target_observation": "B shows abundant bornite at days 15 and 20 and significant bornite rim zoning (qualitative zoning)",
        "target_metrics": {
            "B_day15_Bn_wt_pct": t("B", 15, "Bn"), "B_day20_Bn_wt_pct": t("B", 20, "Bn"),
            "zoning_quantified_in_target_csv": False,
        },
        "model_metrics": {
            "B_day15_Bn_five_phase_wt_pct": bn_b15, "B_day20_Bn_five_phase_wt_pct": bn_b20,
            "B_day15_bn_rim_enrichment_pp": None if sp15 is None else sp15.get("bn_rim_enrichment_pp"),
            "B_day20_bn_rim_enrichment_pp": None if sp20 is None else sp20.get("bn_rim_enrichment_pp"),
            "B_day15_bn_present_in_rim": None if sp15 is None else sp15.get("bn_present_in_rim"),
            "B_day20_bn_present_in_rim": None if sp20 is None else sp20.get("bn_present_in_rim"),
            "outer_rim_definition": "normalized depth fraction 0-0.25 vs core 0.75-1.0",
        },
        "direction_match": match,
        "criterion": "model B Bornite present at days 15 and 20 and rim (0-25% depth) Bornite five-phase wt% > core (75-100%) at both days",
    })

    d_bn = None if m("B", 15, "Bn") is None or m("B", 20, "Bn") is None else m("B", 20, "Bn") - m("B", 15, "Bn")
    d_ccp = None if m("B", 15, "Ccp") is None or m("B", 20, "Ccp") is None else m("B", 20, "Ccp") - m("B", 15, "Ccp")
    td_bn = None if t("B", 15, "Bn") is None or t("B", 20, "Bn") is None else t("B", 20, "Bn") - t("B", 15, "Bn")
    td_ccp = None if t("B", 15, "Ccp") is None or t("B", 20, "Ccp") is None else t("B", 20, "Ccp") - t("B", 15, "Ccp")
    row15, row20 = phase_by_key.get(("B", 15.0)), phase_by_key.get(("B", 20.0))
    m_bn = (None if row15 is None or row20 is None
            else row20["model_five_phase_mass_g"]["Bn"] - row15["model_five_phase_mass_g"]["Bn"])
    m_ccp = (None if row15 is None or row20 is None
             else row20["model_five_phase_mass_g"]["Ccp"] - row15["model_five_phase_mass_g"]["Ccp"])
    match = None if d_bn is None or d_ccp is None else bool(d_bn < 0 and d_ccp > 0)
    trends.append({
        "id": 5,
        "name": "B_late_bornite_decrease_chalcopyrite_rebound",
        "target_observation": "B bornite wt% decreases and chalcopyrite wt% increases from day 15 to day 20",
        "target_metrics": {
            "B_Bn_wt_pct_change_15_to_20_pp": td_bn,
            "B_Ccp_wt_pct_change_15_to_20_pp": td_ccp,
        },
        "model_metrics": {
            "B_Bn_five_phase_wt_pct_change_15_to_20_pp": d_bn,
            "B_Ccp_five_phase_wt_pct_change_15_to_20_pp": d_ccp,
            "B_Bn_mass_change_g": m_bn, "B_Ccp_mass_change_g": m_ccp,
        },
        "direction_match": match,
        "criterion": "model B Bornite five-phase wt% decreases and Chalcopyrite five-phase wt% increases from day 15 to day 20",
    })

    sp_a20 = spatial_by_key.get(("A", 20.0))
    sp_b20 = spatial_by_key.get(("B", 20.0))
    def front_proxy(sp):
        if sp is None:
            return None
        return bool(sp.get("inward_gradient_positive") is True
                    and sp.get("front_depth_fraction", 0.0) > 0.0)
    fa, fb = front_proxy(sp_a20), front_proxy(sp_b20)
    match = None if fa is None or fb is None else bool(fa and fb)
    trends.append({
        "id": 6,
        "name": "inward_reaction_front_from_surface_to_core",
        "target_observation": "Reaction front advances from particle exterior toward interior (qualitative; apparent chords are not film thickness)",
        "target_metrics": {
            "target_quantified_in_phase_csv": False,
            "source_sections_note": "Fig.1a/1b/4c values are apparent chord widths, not calibrated front depths",
        },
        "model_metrics": {
            "A_day20_outer_minus_inner_hematite_loss_fraction": None if sp_a20 is None else sp_a20.get("outer_minus_inner_loss_fraction"),
            "A_day20_front_depth_fraction_at_50pct_loss": None if sp_a20 is None else sp_a20.get("front_depth_fraction"),
            "B_day20_outer_minus_inner_hematite_loss_fraction": None if sp_b20 is None else sp_b20.get("outer_minus_inner_loss_fraction"),
            "B_day20_front_depth_fraction_at_50pct_loss": None if sp_b20 is None else sp_b20.get("front_depth_fraction"),
            "outer_band": "normalized depth 0-0.1", "inner_band": "normalized depth 0.9-1.0",
        },
        "direction_match": match,
        "criterion": "both A and B at day 20 have positive outer-minus-inner hematite loss fraction and a positive contiguous 50%-loss front depth from the surface",
    })

    matched = sum(1 for row in trends if row["direction_match"] is True)
    failed = sum(1 for row in trends if row["direction_match"] is False)
    unresolved = sum(1 for row in trends if row["direction_match"] is None)
    return {
        "definition": "Direction match compares model observables to the manuscript trend signs on the same reported basis; it is a diagnostic, not calibration or validation.",
        "experimental_fit_allowed": False,
        "target_days": target_days,
        "missing_model_keys": sorted(f"{s}:{d:g}" for (s, d), v in phase_by_key.items() if v is None),
        "trends": trends,
        "summary": {"matched": matched, "failed": failed, "unresolved": unresolved},
    }
