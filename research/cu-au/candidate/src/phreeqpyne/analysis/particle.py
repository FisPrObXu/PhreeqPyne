"""Analyze accepted states in physical time and on the actual mineral inventory basis."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from ..particle.replacement_history import ATOMS, CODES, PHASES, crossings, frames, progress
from ..particle.verification import NAMES, check_close, require, table, verify
from .interfaces import exchange
from .rim import cumulative, progress_states
from .trials import history

TARGETS = (.01, .05, .10, .20, .30, .50, .70, .90, .99)
SOLIDS = dict(ATOMS, Au=(0, 0, 0, 0, 0, 0, 0, 1))


def ratio(num, den, floor):
    """Both amounts in mol per grain. No denominator replacement."""
    if num is None or den is None:
        return None, "missing"
    require(all(math.isfinite(v) and v >= 0 for v in (num, den, floor)), "invalid ratio operands")
    if den == 0:
        return None, "zero_denominator"
    if den <= floor:
        return None, "unresolved_denominator"
    return num / den, "defined"


def set_ratio(row, name, num, den, floor):
    row[name], row[name + "_status"] = ratio(num, den, floor)


def mineral_row(inv, volumes, floor):
    row = {}
    five = inv.wt_pct()
    row["M5_g"] = math.fsum(inv.grams[:5])
    row["total_solid_g"] = math.fsum(inv.grams)
    for j, code in enumerate(CODES):
        row[code + "_mol"] = inv.mol[j]
        row[code + "_g"] = inv.grams[j]
        row[code + "_m3"] = inv.mol[j] * volumes[j]
        row[code + "_all_wt_pct"] = (100 * inv.grams[j] / row["total_solid_g"]
                                     if row["total_solid_g"] else None)
        if j < 5:
            row[code + "_wt_pct"] = five[j]
    row["delta_Ccp_Bn_pp"] = five[1] - five[2] if row["M5_g"] else None
    for e, stoich in SOLIDS.items():
        total = 0.
        for code, n, factor in zip(CODES, inv.mol, stoich):
            if factor:
                row[f"{e}_in_{code}_mol"] = n * factor
                total += n * factor
        row[e + "_solid_mol"] = total
    set_ratio(row, "Cu_Fe_ratio_solid", row["Cu_solid_mol"], row["Fe_solid_mol"], floor)
    for code in ("Ccp", "Bn", "Cc", "Cu"):
        set_ratio(row, "F_Cu_" + code, row[f"Cu_in_{code}_mol"], row["Cu_solid_mol"], floor)
    return row


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timepoint(i, t):
    return dict(step=i, t_s=t, t_h=t / 3600., t_d=t / 86400.)


def event_rows(grains, shells, count, floor, phi_min):
    """Only observations in accepted states, without interpolation."""
    events = []

    def first(label, condition):
        index = next((i for i, flag in enumerate(condition) if flag), None)
        events.append(dict(event=label, status=("not_reached" if index is None else
                      "initial" if not index else "bracketed"),
                      lower_s=grains[max(0, index-1) if index is not None else -1]["t_s"],
                      upper_s=grains[index]["t_s"] if index is not None else None))

    first("Hem_1pct", (g["X_Hem"] >= .01 for g in grains))
    first("outgrowth", (g["R_um"] > grains[0]["R_um"] * (1+1e-12) for g in grains))
    for phase in CODES[1:]:
        n = [g[phase + "_mol"] for g in grains]
        first(phase + "_positive", (x > 0 for x in n))
        first(phase + "_resolved", (x > floor for x in n))
        first(phase + "_net_loss", [False] + [a-b > floor for a, b in zip(n, n[1:])])
    last = None
    crosses = []
    for g in grains:
        delta = g["delta_Ccp_Bn_pp"]
        sign = None if delta is None or abs(delta) <= 1e-12 else delta > 0
        crosses.append(sign is not None and last is not None and sign != last)
        if sign is not None:
            last = sign
    first("Ccp_Bn_reversal", crosses)
    peak = max(grains, key=lambda x: x["Bn_mol"])
    events.append(dict(event="Bn_sample_max_mol",
                       status=("unresolved" if peak["Bn_mol"] <= floor else
                               "boundary_maximum" if peak in (grains[0], grains[-1]) else "sample_maximum"),
                       lower_s=peak["t_s"] if peak["Bn_mol"] > floor else None,
                       upper_s=peak["t_s"] if peak["Bn_mol"] > floor else None))
    for k in range(count):
        subset = shells[k::count]
        first(f"shell{k}_Hem_zero", (row["Hem_mol"] == 0 for row in subset))
        first(f"shell{k}_porosity_limit", (row["phi"] <= phi_min+1e-12 for row in subset))
    events.append(dict(event="steady_state", status="no_validated_criterion", lower_s=None, upper_s=None))
    return events


def analyze(folder: Path):
    audit = verify(folder)
    doc = json.loads((folder / "summary.json").read_bytes())
    m = audit["shells"]
    params = doc["model_parameters"]
    count = float(doc["geometry"]["count"])
    volumes = tuple(doc["molar_volume_meta"]["molar_volumes_m3_per_mol"][p] for p in NAMES)
    # Numerical reporting floor only. It is not a local error estimate or a detection limit.
    floor = 1e-16 / count
    timeline = list(table(folder, "particle_timeline"))
    trajectory = list(table(folder, "particle_trajectory"))
    states = list(frames(trajectory, timeline, m))
    fluid = list(table(folder, "fluid_state"))
    bulk = list(table(folder, "bulk_trajectory"))
    release = list(table(folder, "release_ledger"))
    closure = list(table(folder, "closure_per_particle"))
    require(len(fluid) == (m+1)*len(states) and len(release) == len(bulk) == len(states),
            "incomplete fluid or reservoir history")
    rate = (json.loads((folder / "rate_control_log.json").read_bytes())
            if doc["rate_control"]["enabled"] else [])
    faces, face_checks = exchange(folder, states, trajectory, count, bulk, release)
    trials = history(folder)
    require(len(trials) == audit["steps"] + audit["rejected"], "trial count")
    if face_checks["end_to_end_status"] == "NUMERICAL_FAIL":
        audit["verification_status"] = "NUMERICAL_FAIL"
    grains, shells, bins = [], [], []
    for i, (state, record, bath, reservoir) in enumerate(zip(states, timeline, bulk, release)):
        t = state.time_s
        clock = timepoint(i, t)
        uncertainty = {e: floor for e in SOLIDS}
        if i:
            balance = closure[i-1]
            require(float(balance["time_s"]) == t, "misaligned closure")
            for e in SOLIDS:
                uncertainty[e] = max(floor, abs(float(balance[f"step_{e}_per_particle"])),
                                     abs(float(balance[f"morph_{e}_per_particle"])))
        require(float(bath["time_s"]) == t == float(reservoir["time_s"]) and bath["basis"] == "per_vessel"
                and float(record["population_count"]) == count, "reservoir alignment")
        grain = state.grain
        bulk_fluid = fluid[i*(m+1)]
        require(bulk_fluid["scope"] == "bulk" and float(bulk_fluid["time_s"]) == t, "bulk diagnostics")
        g = dict(**clock, **mineral_row(grain, volumes, floor),
                 X_Hem=progress(states[0].grain, grain), R_um=state.faces_um[-1],
                 envelope_m3=float(record["envelope_volume_cm3_per_particle"])*1e-6,
                 porosity=float(record["mean_porosity"]), bulk_pH=float(bulk_fluid["pH"]),
                 bulk_pe=float(bulk_fluid["pe"]), bulk_water_kg=float(bath["water_kg"]),
                 reference_bulk_water_kg=float(record["bulk_water_kg"]),
                 pore_water_kg=float(record["pore_water_kg_per_particle"]),
                 cumulative_S_release_mol_vessel=float(reservoir["taa_total_released_mol"]),
                 S_external_mol_vessel=float(reservoir["taa_remaining_mol"]),
                 kernel_D_m2_s=float(record["kernel_diffusion_m2_s"]),
                 dt_s=t-states[i-1].time_s if i else None)
        for e in SOLIDS:
            pore = math.fsum(float(trajectory[i*m+k][f"aq_{e}_mol"]) for k in range(m))
            aq = float(bath[f"aq_{e}_mol"])
            check_close(pore, float(record[f"pore_aq_{e}_mol"]), "pore " + e)
            check_close(aq, float(record[f"bulk_aq_{e}_mol"]), "bulk " + e)
            total = aq + float(bath[f"solid_{e}_mol"]) + count*(pore + g[e+"_solid_mol"])
            if e == "S":
                total += g["S_external_mol_vessel"]
            g[e + "_pore_mol"] = pore
            g[e + "_bulk_mol_vessel"] = aq
            g[e + "_vessel_mol"] = total
            g[e + "_drift_mol_vessel"] = total - grains[0][e + "_vessel_mol"] if i else 0.
            set_ratio(g, e + "_fixed_fraction", count*g[e+"_solid_mol"], total, floor*count)
        grains.append(g)
        for k, inv in enumerate(state.shells):
            sh, local = trajectory[i*m+k], fluid[i*(m+1)+k+1]
            lo, hi = state.faces_um[k:k+2]
            require(local["scope"] == "shell" and int(local["shell_index"]) == k
                    and float(local["time_s"]) == t, "misaligned chemistry")
            r = dict(**clock, **mineral_row(inv, volumes, floor), shell=k,
                     X_Hem=progress(states[0].shells[k], inv),
                     initial_inner_um=states[0].faces_um[k], initial_outer_um=states[0].faces_um[k+1],
                     inner_um=lo, outer_um=hi, r_R_low=lo/g["R_um"], r_R_high=hi/g["R_um"],
                     depth_near_um=g["R_um"]-hi, depth_far_um=g["R_um"]-lo,
                     phi=float(sh["porosity_live"]), capacity_kg=float(sh["reference_water_kg"]),
                     water_kg=float(sh["water_kg"]), pH=float(local["pH"]), pe=float(local["pe"]),
                     kernel_D_m2_s=g["kernel_D_m2_s"], kernel_phi=float(sh["kernel_porosity_effective"]))
            for code, phase in zip(CODES, PHASES):
                si = local["SI_" + phase]
                r["SI_" + code] = float(si) if si else None
            for e in SOLIDS:
                check_close(r[e + "_solid_mol"], float(sh[f"solid_{e}_mol"]), "solid " + e, atol=1e-23)
                r[e + "_aq_mol"] = float(sh[f"aq_{e}_mol"])
                for j, face in enumerate(("inner", "outer")):
                    r[f"{e}_inward_{face}_mol_interval"] = (
                        faces[(i-1)*(m+1)+k+j][e+"_inward_mol"] if i else None)
            for e in ("Fe", "S"):
                r[f"{e}_ratio_floor_mol"] = uncertainty[e]
                set_ratio(r, "Cu_" + e + "_ratio_aqueous", r["Cu_aq_mol"], r[e + "_aq_mol"], uncertainty[e])
            law = rate[i]["shells"][k] if i < len(rate) else None
            r["next_area_proxy_m2"] = law["area_now_m2_per_kgw"] * r["capacity_kg"] if law else None
            r["next_permitted_Hem_mol"] = law["permitted_mol_per_kgw"] * r["capacity_kg"] if law else None
            r["area_status"] = "step_start" if law else ("no_next_step" if rate else "uncapped")
            shells.append(r)
        view = state.rebin()
        for k, inv in enumerate(view.shells):
            bins.append(dict(**clock, **mineral_row(inv, volumes, floor), r_R_low=k/4, r_R_high=(k+1)/4))
    marks = []
    times = {g["t_s"]: g for g in grains}
    for band in crossings(((s.time_s, s.grain) for s in states), TARGETS):
        item = dict(band, status="not_reached" if band["right_censored"] else "bracketed")
        for side in ("lower", "upper"):
            g = times.get(band[side+"_s"])
            for key in ("step", "X_Hem", "cumulative_S_release_mol_vessel", "bulk_pH", "bulk_pe",
                        "Ccp_mol", "Bn_mol", "Hem_mol", "delta_Ccp_Bn_pp"):
                item[side+"_"+key] = g[key] if g else None
        marks.append(item)
    events = event_rows(grains, shells, m, floor, doc["moving_boundary"]["porosity_min"])
    from .fronts import profiles
    fronts, shell_crossings = profiles(grains, shells, m, floor, TARGETS)
    rim, peak = cumulative(folder, grains, shells, bins, m)
    edge_states = progress_states(marks, rim)
    face_checks["peak_rim_cumulative_identity_mol"] = peak
    metadata = dict(verification=audit, interface_checks=face_checks, series=doc["series"], parameters=params,
                    source_manifest_sha256=sha256((folder/"SHA256SUMS").read_bytes()).hexdigest(),
                    database_sha256=doc["engine"]["database_sha256"], solver_version=doc["solver_version"],
                    template_sha256=doc["template_sha256"], ratio_floor_mol=floor,
                    ratio_basis="absolute vessel gate divided by initial particle count; reporting convention only",
                    aqueous_ratio_floor="max(1e-16 mol/count, absolute step and morph closure residual of denominator per particle); numerical screen, not local uncertainty",
                    radius_bins="uniform concentration per source shell envelope, conservative volume overlap",
                    basis="per particle unless labelled vessel. Numeric zeros retained. Null is unavailable.",
                    phase_basis="five-phase wt_pct for experiment, all_wt_pct uses every active solid",
                    gold="Au(element) bookkeeping, no host inference", first_Hem_event="1 percent depletion",
                    chemistry="SI, pH and pe at accepted states may include post-morph aqueous respeciation",
                    termination="end of observed history", calibration="QUANTITATIVE_NOT_CALIBRATED")
    metadata["fronts"] = ("Material-shell averages. Contiguous exterior thickness only. Midpoints show "
                          "grid spacing, not bounds on a subcell surface. Cu is uniform per shell volume.")
    tables = dict(grain=grains, shell=shells, radial=bins, progress=marks, events=events,
                  fronts=fronts, shell_crossings=shell_crossings,
                  interfaces=faces, trials=trials, rim=rim)
    if edge_states:
        tables["progress_rim"] = edge_states
    return metadata, tables


def export(folder, destination):
    info, tables = analyze(folder)
    destination.mkdir(parents=True, exist_ok=False)
    info["table_sha256"] = {}
    for name, records in tables.items():
        file = destination / f"{name}.csv"
        write_table(file, records)
        info["table_sha256"][file.name] = sha256(file.read_bytes()).hexdigest()
    with (destination / "metadata.json").open("x", encoding="utf8") as stream:
        json.dump(info, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return info
