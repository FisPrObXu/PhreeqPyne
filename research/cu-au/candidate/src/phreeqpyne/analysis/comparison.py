"""Compare verified hematite histories without shifting time or identifying unlike shells."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

from ..particle.verification import require
from . import resolution as res
from .particle import TARGETS, write_table

ELEMENTS = ("Cu", "Fe", "S", "Au")
PER_GRAIN = (*(k for k in res.GRAIN if not k.endswith("_vessel")), "Au_pore_mol",
             "pore_water_kg", "envelope_m3", "M5_g", "total_solid_g", "Cu_mol", "Au_mol")
PER_VESSEL = ("cumulative_S_release_mol_vessel", "S_external_mol_vessel", "bulk_water_kg",
              *(k+"_bulk_mol_vessel" for k in ELEMENTS), *(k+"_vessel_mol" for k in ELEMENTS))


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def history(folder, tables=()):
    """Accept a standalone analysis or a case covered by a release experiment manifest."""
    folder = folder.resolve(strict=True)
    meta = json.loads((folder/"metadata.json").read_bytes())
    gate = meta["verification"]
    require(gate["verification_status"] == "NUMERICAL_PASS" and 0 <= gate["max_step_ratio"] <= 1
            and 0 <= gate["peak_closure_mol"] <= 1e-12, "failed numerical controls")
    files = ("metadata.json", "grain.csv", *tables)
    hashes = {key: digest(folder/key) for key in files}
    manifest = folder.parent/"SHA256SUMS"
    refs = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            checksum, key = line.split(maxsplit=1)
            require(key not in refs, "duplicate release record")
            refs[key] = checksum
    prefix = folder.name+"/"
    if "table_sha256" not in meta or prefix+"metadata.json" in refs:
        for name, checksum in hashes.items():
            require(refs.get(prefix+name) == checksum, "missing or changed release table "+name)
    if "table_sha256" in meta:
        for name in files[1:]:
            require(meta["table_sha256"].get(name) == hashes[name], "missing or changed table "+name)
    data = {}
    last = -1.
    for step, row in enumerate(rows(folder/"grain.csv")):
        t = float(row["t_s"])
        require(int(row["step"]) == step and isfinite(t) and (t > last if step else t == 0),
                "invalid time sequence")
        data[t] = row
        last = t
    require(len(data) == gate["steps"]+1 and last == gate["final_time_s"], "incomplete history")
    return meta, data, hashes


def requested_times(left, right, hours):
    if hours is not None:
        times = [3600.*h for h in hours]
        require(times and all(isfinite(t) and t >= 0 for t in times), "hours must be nonnegative and finite")
        return sorted(set(times))
    end = min(max(left), max(right))
    times = {0., end, *(86400.*i for i in range(1, int(end//86400)+1))}
    if end >= 3600.:
        times.add(3600.)
    return sorted(times)


def presence(data, t):
    return "accepted" if t in data else "not_reached" if t > max(data) else "not_sampled"


def compare_window(first, second):
    return dict(left_status=first["status"], right_status=second["status"],
                left_lo_s=first["lower_s"], left_hi_s=first["upper_s"],
                right_lo_s=second["lower_s"], right_hi_s=second["upper_s"],
                window=res.event_window(first, second))


def differences(a, b, keys, labels):
    for row in res.compare_rows(a, b, keys, labels):
        delta = row["difference"]
        yield dict(**labels, variable=row["variable"], left_value=row["coarse"], right_value=row["refined"],
                   right_minus_left=delta, absolute_difference=abs(delta) if delta is not None else None,
                   status=row["status"])


def landmarks(folder, data):
    events, marks = {}, {}
    for row in rows(folder/"events.csv"):
        key = row["event"]
        if key.startswith("shell"):
            continue  # A material-shell number is not a common radial observation region.
        require(key not in events, "duplicate event")
        events[key] = row
    for row in rows(folder/"progress.csv"):
        key = float(row["fraction"])
        require(key not in marks and row["status"] in ("not_reached", "bracketed"), "progress key")
        lo = data[float(row["lower_s"])]
        if row["status"] == "not_reached":
            require(not row["upper_s"] and float(row["lower_s"]) == max(data), "invalid censoring")
        else:
            hi = data[float(row["upper_s"])]
            require(int(hi["step"]) == int(lo["step"])+1 and float(lo["X_Hem"]) < key <= float(hi["X_Hem"]),
                    "invalid progress bracket")
        marks[key] = row
    require(sorted(marks) == list(TARGETS), "missing progress target")
    return events, marks


def compare(left, right, destination, hours=None):
    clock, start = perf_counter(), datetime.now(timezone.utc)
    folders = [p.resolve(strict=True) for p in (left, right)]
    meta, grain, inputs = zip(*(history(p, ("radial.csv", "progress.csv", "events.csv")) for p in folders))
    for key in ("database_sha256", "solver_version", "basis", "phase_basis", "radius_bins"):
        require(meta[0][key] == meta[1][key], "incompatible "+key)
    times = requested_times(*grain, hours)
    stops, deltas = [], []
    common = [t for t in times if all(t in g for g in grain)]
    regions = [res.radial_at(rows(p/"radial.csv"), {t: g[t] for t in common})
               for p, g in zip(folders, grain)]
    for t in times:
        sampled = [presence(data, t) for data in grain]
        order = [res.dominance(g[t], m["ratio_floor_mol"]) if t in g else ""
                 for g, m in zip(grain, meta)]
        comparable = all(k in ("Ccp", "Bn", "equal") for k in order)
        stops.append(dict(t_s=t, t_h=t/3600., t_d=t/86400., left=sampled[0], right=sampled[1],
                          left_dominant=order[0], right_dominant=order[1],
                          reversal=set(order) == {"Ccp", "Bn"} if comparable else None))
        if t not in common:
            continue
        a, b = (g[t] for g in grain)
        for basis, keys in (("grain", PER_GRAIN), ("vessel", PER_VESSEL)):
            deltas.extend(differences(a, b, keys, dict(t_s=t, region=basis)))
        for band in res.BINS:
            x, y = (r[t][band] for r in regions)
            deltas.extend(differences(x, y, res.SOLID, dict(t_s=t, region=f"{band[0]:.2f}-{band[1]:.2f}R")))
    (ea, ma), (eb, mb) = (landmarks(p, g) for p, g in zip(folders, grain))
    require(ea and ea.keys() == eb.keys(), "different event sets")
    events = [dict(event=k, **compare_window(ea[k], eb[k])) for k in ea]
    progress = []
    for f in TARGETS:
        mark = dict(X_target=f, **compare_window(ma[f], mb[f]))
        for label, values in (("left", ma[f]), ("right", mb[f])):
            mark.update({label+"_"+k: v for k, v in values.items()
                         if k not in ("fraction", "lower_s", "upper_s", "status")})
        progress.append(mark)
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, table in (("times", stops), ("differences", deltas), ("events", events), ("progress", progress)):
        if table:
            path = destination/(key+".csv")
            write_table(path, table)
            files[path.name] = digest(path)
    identity = ("series", "source_manifest_sha256", "template_sha256", "database_sha256", "solver_version",
                "parameters", "verification", "ratio_floor_mol", "basis", "phase_basis", "radius_bins")
    info = dict(command=[sys.executable, *sys.argv], working_directory=str(Path.cwd()),
                start_time=start.isoformat(), end_time=datetime.now(timezone.utc).isoformat(),
                runtime_s=perf_counter()-clock, python=sys.version, source_sha256=digest(Path(__file__)),
                inputs=[dict(path=str(p), files=h, **{k: m[k] for k in identity})
                        for p, h, m in zip(folders, inputs, meta)],
                expected="verified histories, exact common times and bounded events", files=files,
                requested_s=times, common_s=common, missing_s=[t for t in times if t not in common],
                coverage="COMPLETE" if times == common else "PARTIAL" if common else "NO_COMMON_TIMES",
                verification_status="PASSED", exit_code=0,
                scope="Descriptive only. Grain and radius bins use per-grain quantities. Vessel amounts "
                      "use the respective whole vessel, without rescaling. No interpolation, calibration, "
                      "single-factor or convergence inference. A missing time has no numerical differences.")
    with (destination/"verification.json").open("x", encoding="utf8") as f:
        json.dump(info, f, allow_nan=False, indent=2, ensure_ascii=False)
    return info
