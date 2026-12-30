"""Read v7 raw ledgers, immutable releases and committed prefixes without replay."""
from __future__ import annotations

import csv
import io
import json
import math
from hashlib import sha256
from itertools import islice
from pathlib import Path

from ..particle.replacement_history import CODES, frames
from ..particle.runtime import sha
from ..particle.verification import ELEMENTS, require, table, verify
from .cu_au import gold, species_check, step_balance, trace
from .face_residual import CHANNELS
from .partition import BINS, same
from .vessel_balance import charge_check, number, region_gate, release

D9 = 777600
PHASES = tuple(code+"_mol" for code in CODES)
LOCAL = ("shell", "inner_um", "outer_um", "pH", "pe", "SI_Au", "phi", *PHASES,
         "Cu_aq_mol", "Fe_aq_mol", "S_aq_mol", "Au_aq_mol")


def document(path):
    return json.loads(path.read_bytes())


def subset(row, keys):
    return {k: number(row, k) for k in keys}


def optional(row, key):
    return None if row[key] == "" else number(row, key)


def rows_at(stream, n, step, t, series):
    group = list(islice(stream, n))
    require(len(group) == n and all(int(x["step_index"]) == step and x["series"] == series
            and number(x, "time_s") == t for x in group), f"misaligned step {step}")
    return group


def observe(index, folder, name):
    # Pin ONE generation for all tables. The next save may advance during a read.
    entry = index["tables"][name+".csv"]
    with (folder/(name+".csv")).open("rb") as src:
        chunk = src.read(entry["bytes"])
    require(len(chunk) == entry["bytes"] and sha256(chunk).hexdigest() == entry["sha256"],
            f"uncommitted or damaged {name}")
    return csv.DictReader(io.TextIOWrapper(io.BytesIO(chunk), encoding="utf-8-sig", newline=""))


def physical(run, trial, end, record, species):
    folder = run/"out"/trial["series"]
    series, m = trial["series"], trial["shells"]
    committed = document(run/"output_commit.json")
    complete = end == trial["hours"]*3600
    if complete:
        v = verify(folder)
        summary = document(folder/"summary.json")
        require(v["verification_status"] == "NUMERICAL_PASS" and v["final_time_s"] == end
                and summary["all_original_controls_passed"] and summary["template_sha256"]
                == trial["template_sha256"] and summary["engine"]["database_sha256"]
                == trial["runtime"]["PHREEQC_ThermoddemV1.10_15Dec2020.dat"], "full verification")
        rec = summary["initial_equilibrium"]
        record.update(audit=v, raw_manifest_sha256=sha(folder/"SHA256SUMS"),
                      pre_equilibration_mol_vessel=rec["inventory_before"][7],
                      post_equilibration_mol_vessel=rec["inventory_after"][7],
                      charge_positive_initial_eq=rec["inventory_after"][10],
                      charge_negative_initial_eq=rec["inventory_after"][11])
    else:
        record["prefix"] = committed
    names = ("particle_trajectory", "particle_timeline", "bulk_trajectory", "fluid_state",
             "step_log", "step_conservation_v6", "step_conservation_regions_v6",
             "morph_ledger", "face_fluxes", "closure_per_particle", "release_ledger", "rejections")
    sources = {}
    for name in names:
        if complete and name == "rejections" and not (folder/"rejections.csv").exists():
            # The writer creates this optional table on the first rejection.
            require(v["rejected"] == summary["rejections_count"] == 0 and
                    "rejections.csv" not in committed["tables"], "missing rejection history")
            sources[name] = iter(())
        else:
            sources[name] = table(folder, name) if complete else observe(committed, folder, name)
    count = record["population"]
    peak_ratio = peak_closure = peak_charge = peak_global = 0.
    previous, last = None, None
    for i, timeline in enumerate(sources["particle_timeline"]):
        t = number(timeline, "time_s")
        require(t <= end and number(timeline, "population_count") == count
                and timeline["series"] == series and int(timeline["step_index"]) == i, "time horizon")

        def take(n, size=1):
            return rows_at(sources[n], size, i, t, series)

        part, fluid = take("particle_trajectory", m), take("fluid_state", m+1)
        bath, source = take("bulk_trajectory")[0], take("release_ledger")[0]
        require(bath["basis"] == "per_vessel" and bath["scope"] == "bulk" and
                number(bath, "population_count") == count and number(bath, "solid_Au_mol") == 0,
                "unmatched bath or independent precipitation")
        release(source, i)
        entry, shell_error = {}, [None]*m
        for k, (q, f) in enumerate(zip([bath]+part, fluid, strict=True), -1):
            require(int(f["shell_index"]) == k and q["scope"] == f["scope"] and
                    number(q, "population_count") == count, "local fluid alignment")
            species.append(dict(case=run.name, step=i, t_s=t, shell=k,
                                basis="vessel" if k == -1 else "grain",
                                **{key: optional(f, key) for key in ("pH", "pe", "log_a_Cl_minus1",
                                    "log_a_S_minus2", "m_H2S", "m_HS_minus", "SI_Au_element")},
                                **species_check(f, number(q, "water_kg"), number(q, "aq_Au_mol"))))
            if k < 0:
                continue
            require(int(q["shell_index"]) == k and q["basis"] == "per_particle", "shell index")
            same(q["solid_Au_mol"], q["phase_Au_element_mol"], "gold formula")
            same(float(q["aq_Au_mol"])+float(q["solid_Au_mol"]), q["total_Au_mol"], "gold total")
        # frames() streams and checks the true formula inventories, mass and geometry.
        # Frame zero is required by that reader, so accumulate the physical rows in order.
        if i:
            log, closure = take("step_log")[0], take("closure_per_particle")[0]
            require(all(log[x] == "True" for x in ("accepted", "audit_passed", "h_o_passed",
                    "release_closure_passed", "morph_closure_passed", "step_closure_passed",
                    "step_conservation_v6_passed")) and
                    # Same roundoff check as analysis.trials.history for reconstructed starts.
                    abs(number(log, "t_start_s")-last) <= 4*math.ulp(max(last,number(log,"dt_s"))),
                    "failed step")
            peak_charge = max(peak_charge, *charge_check(closure, "step"), *charge_check(closure, "morph"))
            close = number(closure, "max_element_mol_per_particle")
            require(close <= number(closure, "limit_per_particle") == 1e-12, "particle closure")
            peak_closure = max(peak_closure, close)
            peak_global = max(peak_global, number(log, "global_relative_drift"))
            morph = take("morph_ledger", m)
            require([int(x["shell_index"]) for x in morph] == list(range(m)), "morph alignment")
            out = [number(x, "transfer_Au_mol_per_particle") for x in morph]
            faces = []
            for j in range(m+1):
                block = take("face_fluxes", len(CHANNELS))
                require(all(int(x["face_index"]) == j and x["channel"] == ch and x["sign_convention"]
                            == "inward_positive_toward_particle_centre"
                            for x, ch in zip(block, CHANNELS)), "face identity")
                faces.append(number(block[CHANNELS.index("Au")], "inward_mol_per_particle_interval"))
            for elt, gate in zip(ELEMENTS, take("step_conservation_v6", len(ELEMENTS))):
                group = take("step_conservation_regions_v6", m+1)
                require(gate["element"] == elt, "element order")
                limit_ratio, _ = region_gate(gate, group, [1.]+[count]*m)
                peak_ratio = max(peak_ratio, limit_ratio)
                if elt == "Au":
                    require([int(q["shell_index"]) for q in group[1:]] == list(range(m)), "gate shell")
                    shell_error = [number(q, "residual_mol") for q in group[1:]]
                    entry = step_balance([number(q, "total_Au_mol") for q in previous],
                                         [number(q, "total_Au_mol") for q in part], out,
                                         [number(q, "baseline_mol") for q in group[1:]],
                                         shell_error, faces)
                    entry.update(charge_residual_eq_grain=number(closure, "charge_net_eq_per_particle"),
                                 step_gate_ratio_Au=limit_ratio,
                                 Au_vessel_residual_mol=number(gate, "residual_mol_vessel"))
            dt = number(log, "dt_s")
        else:
            dt = None
        grain = dict(step=i, t_s=t, dt_s=dt, R_um=number(timeline, "current_boundary_R_um"),
                     porosity=number(timeline, "mean_porosity"), bulk_pH=number(fluid[0], "pH"),
                     bulk_pe=number(fluid[0], "pe"), bath=number(bath, "aq_Au_mol"),
                     precipitate=number(bath, "solid_Au_mol"),
                     cumulative_S_release_mol_vessel=number(source, "taa_total_released_mol"))
        yield grain, part, timeline, fluid[1:], entry, shell_error
        previous, last = part, t
        if t == end:
            break
    require(last == end, "missing exact accepted time")
    rejected = [q for q in sources["rejections"] if number(q, "time_s_before_s") < end]
    require(all(x["checkpoint_rollback_equal"] == "True" for x in rejected), "rejected state rollback")
    record.update(rejected=len(rejected), max_step_ratio=peak_ratio, peak_charge_eq=peak_charge,
                  peak_closure_mol=peak_closure, peak_global_relative_drift=peak_global)
    if complete:
        require(len(rejected) == v["rejected"] and all(next(stream, None) is None
                for stream in sources.values()), "unmatched full-run records")


def snapshots(run, trial, end, record, species):
    history = list(physical(run, trial, end, record, species))
    states = frames((q for _, part, *_ in history for q in part),
                    (item[2] for item in history), trial["shells"])
    for state, (g, part, _, fluids, entry, errors) in zip(states, history, strict=True):
        inv = state.grain
        g.update(zip(PHASES, inv.mol))
        _, ccp, bn, *_ = inv.wt_pct()
        g.update(Ccp_wt_pct=ccp, Bn_wt_pct=bn, delta_Ccp_Bn_pp=ccp-bn)
        shells = []
        for k, (q, f, solid) in enumerate(zip(part, fluids, state.shells, strict=True)):
            row = dict(shell=k, inner_um=state.faces_um[k], outer_um=state.faces_um[k+1],
                       **subset(f, ("pH", "pe")), SI_Au=optional(f, "SI_Au_element"),
                       phi=number(q, "porosity_live"), regional_error_mol=errors[k],
                       **dict(zip(PHASES, solid.mol)))
            row.update({e+"_aq_mol": number(q, "aq_"+e+"_mol") for e in ("Cu","Fe","S","Au")})
            shells.append(row)
        yield g, shells, entry


def verified_release(folder, name, record, design):
    """Use signed inventory histories when the raw engines have been archived."""
    base = folder/name
    entries = dict(line.split("  ", 1)[::-1] for line in
                   (folder/"SHA256SUMS").read_text(encoding="utf-8-sig").splitlines())
    for filename in ("metadata.json", "grain.csv", "shell.csv", "trials.csv", "interfaces.csv"):
        sha(base/filename, entries[name+"/"+filename])
    meta = document(base/"metadata.json")
    v = meta["verification"]
    require(v["verification_status"] == meta["interface_checks"]["end_to_end_status"] == "NUMERICAL_PASS"
            and not meta["parameters"]["bulk_phases"] and meta["database_sha256"] == design["database_sha256"]
            and v["max_step_ratio"] <= 1 and v["peak_closure_mol"] <= 1e-12, "archived run failed")
    record.update(audit=v, population=1e-16/meta["ratio_floor_mol"],
                  raw_manifest_sha256=meta["source_manifest_sha256"],
                  template_sha256=meta["template_sha256"], manifest=sha(folder/"SHA256SUMS"),
                  rejected=v["rejected"], max_step_ratio=v["max_step_ratio"],
                  peak_closure_mol=v["peak_closure_mol"], peak_charge_eq=v["peak_charge_eq"],
                  peak_global_relative_drift=v["global_relative_drift"])
    return meta


def archived(base, record):
    m = record["audit"]["shells"]
    shells, faces = table(base, "shell"), table(base, "interfaces")
    trials = list(table(base, "trials"))
    accept = iter(x for x in trials if x["accepted"] == "True")
    require(len(trials) == record["audit"]["steps"]+record["rejected"], "trial length")
    previous = None
    fields = ("R_um", "porosity", "cumulative_S_release_mol_vessel", "bulk_pH", "bulk_pe",
              "Ccp_wt_pct", "Bn_wt_pct", "delta_Ccp_Bn_pp", *PHASES)
    for i, q in enumerate(table(base, "grain")):
        t = number(q, "t_s")
        require(int(q["step"]) == i, "grain alignment")
        local = []
        for k, cell in enumerate(islice(shells, m)):
            require(int(cell["shell"]) == k and int(cell["step"]) == i and
                    number(cell, "t_s") == t, "material shell alignment")
            local.append({key: int(cell[key]) if key == "shell" else optional(cell, key) for key in LOCAL})
            same(cell["Au_mol"], cell["Au_solid_mol"], "Au(element)")
        require(len(local) == m, "incomplete shell")
        load = number(q, "Au_solid_mol")+number(q, "Au_pore_mol")
        same(number(q, "Au_bulk_mol_vessel")+record["population"]*load,
             q["Au_vessel_mol"], "archive vessel")
        entry, dt = {}, None
        if i:
            attempt = next(accept)
            block = list(islice(faces, m+1))
            dt = number(attempt, "dt_s")
            require(len(block) == m+1 and int(attempt["step"]) == i and
                    all(int(u["face"]) == j and int(u["step"]) == i and
                        number(u, "t_s") == t for j, u in enumerate(block)), "archive faces")
            face = number(block[-1], "Au_inward_mol")
            # This is an algebraic reconstruction. The independent morph ledger
            # and regional closure terms are absent from this export.
            entry = dict(face_mol_grain=face, expected_face_mol_grain=None,
                         outward_displaced_mol_grain=math.fsum((face, previous, -load)),
                         regional_residual_mol_grain=None, net_entry_mol_grain=None,
                         balance_source="implied_displacement_only")
        yield (dict(step=i, t_s=t, dt_s=dt, bath=number(q, "Au_bulk_mol_vessel"),
                    precipitate=0., **subset(q, fields)), local, entry)
        previous = load
    require(all(next(it, None) is None for it in (shells, faces, accept)), "trailing records")


def reference_stocks(science, verification):
    """Repeat the four official joins, including rows outside the plotted contrasts."""
    lookup = {}
    for name in ("reservoirs", "reservoirs_m8", "one_M0_stocks", "one_M1_stocks"):
        folder = science/name
        meta = document(folder/"verification.json")
        require(meta["verification_status"] == "PASSED" and meta["exit_code"] == 0, "partition verification")
        for file, digest in meta["files"].items():
            sha(folder/file, digest)
        states = list(table(folder, "states"))
        by_key = {(row["case"], int(row["step"])): row for row in states}
        require(len(states) == len(by_key), "duplicate reference state")
        for row in table(folder, "elements"):
            if row["element"] != "Au":
                continue
            key = row["case"], int(row["step"])
            q = by_key.pop(key)
            require(key not in lookup, "duplicate gold entry")
            bins = [number(row, f"solid_{a}_{b}_mol_grain") for a,b in BINS]
            budget = gold(*(number(row, k) for k in ("population", "bulk_aq_mol_vessel",
                           "bulk_solid_mol_vessel", "pore_mol_grain")), bins)
            same(q["Au_mol"], budget["solid_mol_grain"], "grain vs elemental")
            for field in ("solid_mol_grain", "total_mol_vessel"):
                same(budget[field], row[field], field)
            for label, field in (("solid", "solid_fraction_vessel"), ("rim", "outer_quarter_fraction_solid")):
                require(budget[label+"_status"] == row[field+"_status"], "ratio status")
                if budget[label+"_pct"] is None:
                    require(row[field] == "", "expected empty denominator")
                else:
                    same(budget[label+"_pct"], 100*number(row, field), field)
            lookup[key] = dict(case=key[0], step=key[1], **subset(q, ("t_d","t_s","delta_Ccp_Bn_pp","X_Hem")),
                               **budget)
        require(not by_key, "unmatched state")
        verification[name] = dict(sha256=sha(folder/"verification.json"), rows=len(states))
    return lookup
