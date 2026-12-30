"""Accepted-state element projections for a representative particle and finite vessel."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

from ..particle.replacement_history import CODES
from ..particle.verification import require, table
from .particle import SOLIDS, analyze, set_ratio, write_table

BINS = ((0, 25), (25, 50), (50, 75), (75, 100))
TIMES = (0, 3600, *(86400*d for d in range(1, 10)))


def amount(value):
    x = float(value)
    require(math.isfinite(x) and x >= 0, "invalid element inventory")
    return x


def same(x, y, label):
    require(math.isclose(amount(x), amount(y), rel_tol=1e-12, abs_tol=0), label)


def weights(shells, radius):
    """Fractions of each material shell's envelope volume in four radial intervals."""
    require(shells and 0 < radius < math.inf, "unknown radius")
    matrix = []
    inner = 0.
    for k, shell in enumerate(shells):
        outer = shell["outer_um"]
        require(shell["shell"] == k and shell["inner_um"] == inner and inner < outer <= radius,
                "disconnected shell geometry")
        fractions = []
        for lo, hi in BINS:
            a = max(inner, (lo/100)*radius)
            b = min(outer, (hi/100)*radius)
            fractions.append(max(b**3 - a**3, 0.) / (outer**3 - inner**3))
        same(math.fsum(fractions), 1, "incomplete overlap")
        matrix.append(fractions)
        inner = outer
    require(inner == radius, "incomplete grain")
    return tuple(zip(*matrix))


def project(inventories, matrix):
    result = [math.fsum(w*amount(n) for w, n in zip(row, inventories, strict=True)) for row in matrix]
    same(math.fsum(result), math.fsum(inventories), "nonconservative projection")
    return result


def reconstruct(element, shells, bins, matrix, grain, bulk, count, initial):
    """All particle quantities are already moles. The bath is already per vessel."""
    require(0 < count < math.inf, "invalid population")
    solid, pore = [], []
    for shell in shells:
        n = math.fsum(amount(shell[p+"_mol"])*coef for p, coef in zip(CODES, SOLIDS[element], strict=True))
        same(n, shell[element+"_solid_mol"], "phase stoichiometry")
        solid.append(n)
        pore.append(amount(shell[element+"_aq_mol"]))
    solid_bins = project(solid, matrix)
    pore_bins = project(pore, matrix)
    s, p = math.fsum(solid_bins), math.fsum(pore_bins)
    same(s, grain[element+"_solid_mol"], "grain solid")
    same(p, grain[element+"_pore_mol"], "grain pore")
    bath = amount(bulk["aq_"+element+"_mol"])
    precipitate = amount(bulk["solid_"+element+"_mol"])
    same(bath, grain[element+"_bulk_mol_vessel"], "bath inventory")
    remaining = amount(grain["S_external_mol_vessel"]) if element == "S" else None
    total = math.fsum((s*count, p*count, bath, precipitate, remaining or 0.))
    same(total, grain[element+"_vessel_mol"], "vessel inventory")
    before = initial.setdefault(element, total)
    drift = total-before
    require(abs(drift-grain[element+"_drift_mol_vessel"]) <= 32*math.ulp(max(before, total)),
            "vessel drift inconsistent")
    row = dict(element=element, population=count, bulk_aq_mol_vessel=bath,
               bulk_solid_mol_vessel=precipitate, precursor_mol_element_vessel=remaining,
               solid_mol_grain=s, pore_mol_grain=p, total_mol_vessel=total,
               initial_mol_vessel=before, drift_mol_vessel=drift)
    for (lo, hi), view, ns, np in zip(BINS, bins, solid_bins, pore_bins, strict=True):
        require((view["r_R_low"], view["r_R_high"]) == (lo/100, hi/100), "wrong radial interval")
        same(ns, view[element+"_solid_mol"], "radial solid inventory")
        row[f"solid_{lo}_{hi}_mol_grain"] = ns
        row[f"pore_{lo}_{hi}_mol_grain"] = np
    set_ratio(row, "solid_fraction_vessel", count*s, total, 1e-16)
    set_ratio(row, "outer_quarter_fraction_solid", solid_bins[-1], s, 1e-16/count)
    return row


def select(grains, progress, every_step):
    by_time = {g["t_s"]: i for i, g in enumerate(grains)}
    require(len(by_time) == len(grains), "duplicate sample")
    indices = set(range(len(grains))) if every_step else {len(grains)-1}
    marks = []
    for t in TIMES:
        i = by_time.get(t)
        if i is not None:
            indices.add(i)
        marks.append(dict(axis="seconds", target=t, status="missing" if i is None else "observed",
                          lower_step=i, upper_step=i, recrossed=None))
    for mark in progress:
        lo, hi = mark["lower_step"], mark["upper_step"]
        if mark["status"] == "bracketed":
            require(hi == lo+1 and grains[lo]["X_Hem"] < mark["fraction"] <= grains[hi]["X_Hem"],
                    "unmatched progress neighbors")
            indices.update((lo, hi))
        else:
            require(mark["status"] == "not_reached" and hi is None and lo == len(grains)-1,
                    "unverified progress")
        marks.append(dict(axis="X_Hem", target=mark["fraction"], status=mark["status"],
                          lower_step=lo, upper_step=hi, recrossed=mark["recrossed"]))
    return indices, marks


def collect(folder, label, every_step):
    manifest = folder/"SHA256SUMS"
    listed = {row.split("  ", 1)[1] for row in manifest.read_text(encoding="utf-8-sig").splitlines()}
    require({"bulk_trajectory.csv", "release_ledger.csv", "fluid_state.csv"} <= listed,
            "missing reservoir inputs in manifest")
    meta, data = analyze(folder)
    check = meta["verification"]
    require(check["verification_status"] == "NUMERICAL_PASS", "numerical audit failed")
    summary = json.loads((folder/"summary.json").read_bytes())
    count = float(summary["geometry"]["count"])
    m, grains = check["shells"], data["grain"]
    indices, marks = select(grains, data["progress"], every_step)
    peak = {e: 0. for e in SOLIDS}
    initial, states, elements = {}, [], []
    for i, (grain, bulk) in enumerate(zip(grains, table(folder, "bulk_trajectory"), strict=True)):
        shells = data["shell"][m*i:m*(i+1)]
        bins = data["radial"][4*i:4*(i+1)]
        require(int(bulk["step_index"]) == grain["step"] == i and bulk["series"] == meta["series"]
                and float(bulk["time_s"]) == grain["t_s"] and float(bulk["population_count"]) == count
                and bulk["basis"] == "per_vessel" and bulk["scope"] == "bulk"
                and len(shells) == m and all(x["step"] == i for x in shells+bins), "state alignment")
        matrix = weights(shells, grain["R_um"])
        for e in SOLIDS:
            row = reconstruct(e, shells, bins, matrix, grain, bulk, count, initial)
            peak[e] = max(peak[e], abs(row["drift_mol_vessel"]))
            if i in indices:
                elements.append(dict(case=label, step=i, **row))
        if i in indices:
            keys = ("step", "t_s", "t_h", "t_d", "X_Hem", "cumulative_S_release_mol_vessel",
                    "bulk_pH", "bulk_pe", "R_um", "porosity", "delta_Ccp_Bn_pp")
            out = dict(case=label, series=meta["series"], shells=m, **{k: grain[k] for k in keys})
            out.update({"rim_"+k: shells[-1][k] for k in ("inner_um", "outer_um", "pH", "pe")})
            out.update({k+"_mol": grain[k+"_mol"] for k in CODES})
            states.append(out)
    require(len(states) == len(indices), "missing accepted state")
    record = dict(input=str(folder.resolve()), manifest_sha256=meta["source_manifest_sha256"],
                  template_sha256=meta["template_sha256"], engine=summary["engine"],
                  verification=check, peak_absolute_drift_mol_vessel=peak, selected=len(indices))
    return record, states, elements, [dict(case=label, **row) for row in marks]


def export(folders, destination, every_step=False):
    def stamp():
        return datetime.now(timezone.utc).isoformat()

    start, before = stamp(), time.perf_counter()
    records = {}
    tables = {"states.csv": [], "elements.csv": [], "landmarks.csv": []}
    for path in folders:
        folder = path.resolve()
        name = folder.parent.parent.name if folder.parent.name == "out" else folder.name
        require(name and name not in records, "nonunique case name "+name)
        records[name], *parts = collect(folder, name, every_step)
        for target, rows in zip(tables.values(), parts, strict=True):
            target.extend(rows)
    require(records, "no inputs")
    destination.mkdir(parents=True, exist_ok=False)
    for filename, rows in tables.items():
        write_table(destination/filename, rows)
    report = dict(start_time=start, end_time=stamp(), runtime_s=time.perf_counter()-before,
                  command=[sys.executable, *sys.argv], working_directory=str(Path.cwd()), python=sys.version,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), results=records,
                  every_step=every_step, expected="all states pass original gates and compartment reconstruction",
                  scope="Uniform within each current shell volume. Metal inventories imply no lattice hosts.",
                  files={k: sha256((destination/k).read_bytes()).hexdigest() for k in tables},
                  verification_status="PASSED", exit_code=0)
    with (destination/"verification.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return report
