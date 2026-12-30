"""Read-only, independent checks of serialized single-class v7 accepted states."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from .replacement_history import PHASES, frames

ELEMENTS = ("Na", "Cl", "K", "P", "Cu", "Fe", "S", "Au", "N", "Acetate", "H", "O")
NAMES = ("Hematite", "Chalcopyrite(alpha)", "Bornite(alpha)", "Pyrite", "Magnetite",
         "Chalcocite(alpha)", "Cu(element)", "Au(element)")


def table(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_manifest(folder):
    files = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8-sig").splitlines():
        checksum, key = line.split("  ", 1)
        p = (folder / key).resolve(strict=True)
        require(p.is_relative_to(folder.resolve()) and p.is_file() and key not in files, key)
        digest = sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == checksum, f"changed data {key}")
        files[key] = checksum
    require({"summary.json", "particle_trajectory.csv", "particle_timeline.csv",
             "step_conservation_v6.csv", "morph_ledger.csv", "step_log.csv",
             "closure_per_particle.csv", "face_fluxes.csv"} <= files.keys(), "manifest incomplete")
    return files


def check_close(x, y, name, *, atol=1e-26, rtol=1e-10):
    require(math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=rtol, abs_tol=atol),
            f"{name}: {x} vs {y}")


def verify(folder: Path):
    """Check the controlled quantities separately from discretization adequacy."""
    csv.field_size_limit(1 << 28)
    files = verify_manifest(folder)
    doc = json.loads((folder / "summary.json").read_bytes())
    steps, rejected = doc["accepted_steps"], doc["rejections_count"]
    require(doc["all_original_controls_passed"] and doc["step_conservation_v6"]["all_steps_passed"]
            and steps > 0, "solver controls")
    params = doc["model_parameters"]
    m = int(params["n_shells"])
    count = float(doc["geometry"]["count"])
    vm = tuple(doc["molar_volume_meta"]["molar_volumes_m3_per_mol"][p] for p in NAMES)
    mb = doc["moving_boundary"]
    require(mb["closure_tol_per_particle"] == 1e-12, "wrong particle gate")
    summary = dict(steps=steps, rejected=rejected, shells=m, manifest_entries=len(files),
                   global_relative_drift=doc["max_global_relative_drift"],
                   face_bulk_difference_mol=doc["max_face_outer_vs_bulk_max_abs_mol"],
                   face_audit_difference_mol=doc["max_face_outer_vs_audit_max_abs_mol"])
    max_ratio = 0.
    audited = set()
    for row in table(folder, "step_conservation_v6"):
        k = int(row["step_index"]), row["element"]
        base, error = float(row["baseline_mol_vessel"]), abs(float(row["residual_mol_vessel"]))
        limit = 1e-6 * base + 1e-16
        require(k not in audited and row["passed"] == "True" and base >= 0 and math.isfinite(base)
                and float(row["rtol"]) == 1e-6 and float(row["atol_mol"]) == 1e-16
                and error <= limit, f"failed element gate {k}")
        audited.add(k)
        max_ratio = max(max_ratio, error / limit)
    require(audited == {(i, e) for i in range(1, steps + 1) for e in ELEMENTS}, "element set")
    summary.update(max_step_ratio=max_ratio, element_rows=len(audited))
    closure = list(table(folder, "closure_per_particle"))
    require(len(closure) == steps and all(r[k] == "True" for r in closure for k in
            ("step_closure_passed", "morph_closure_passed", "release_closure_passed")), "closure rows")
    peak = max(abs(float(row[k])) for row in closure for k in
               ("max_element_mol_per_particle", "morph_max_element_mol_per_particle",
                "max_extra_element_mol_per_particle", "morph_max_extra_element_mol_per_particle"))
    require(peak <= 1e-12, "particle closure")
    summary.update(peak_closure_mol=peak, peak_water_kg=max(abs(float(row["water_kg_per_particle"]))
                   for row in closure), peak_charge_eq=max(abs(float(row["charge_net_eq_per_particle"]))
                   for row in closure))
    rejects = list(table(folder, "rejections")) if rejected else []
    require(len(rejects) == rejected and all(row["checkpoint_rollback_equal"] == "True"
            for row in rejects), "physical rollback")
    centre = 0
    for row in table(folder, "face_fluxes"):
        if int(row["face_index"]) == 0:
            require(float(row["inward_mol_per_particle_interval"]) == 0., "centre flux")
            centre += 1
    require(centre == steps * 15, "missing central fluxes")
    summary["zero_flux_rows"] = centre
    timeline = list(table(folder, "particle_timeline"))
    trajectory = list(table(folder, "particle_trajectory"))
    states = list(frames(trajectory, timeline, m))
    require(len(states) == steps + 1, "state count")
    initial = doc["geometry"]["shell_volume_m3"]
    ledger = list(table(folder, "morph_ledger"))
    require(len(ledger) == steps * m, "missing morphology")
    max_transfer, max_noise = 0., 0.
    for i, frame in enumerate(states[1:], 1):
        transfer = []
        for k, inv in enumerate(frame.shells):
            row = ledger[(i - 1)*m+k]
            require((int(row["step_index"]), int(row["shell_index"])) == (i, k), "morph order")
            stored = trajectory[i*m+k]
            solid = math.fsum(v*n for v, n in zip(vm, inv.mol))
            expected = max(initial[k], solid / (1 - mb["porosity_min"]))
            low, high = frame.faces_um[k:k+2]
            shell = 4 * math.pi / 3 * (high**3 - low**3) * 1e-18
            check_close(solid, float(row["solid_volume_m3"]), "mineral volumes")
            check_close(expected, shell, "shell volume")
            check_close(float(row["pore_volume_m3"]), expected-solid, "pore volume")
            check_close(float(stored["porosity_live"]), 1-solid/expected, "porosity", atol=1e-13)
            cap = float(row["caps_after_kg"])
            check_close(cap, float(stored["reference_water_kg"]), "water capacity")
            physical = (expected-solid) * params["water_density_kg_m3"] * params["water_scale"]
            rel = abs(cap-physical) / max(physical, cap)
            require(rel <= mb["cap_noise_rtol"] + 1e-12, f"water capacity noise {rel}")
            max_noise = max(rel, max_noise)
            transfer.append(float(row["caps_before_kg"]) - cap)
        # Transfer of reference water between pore capacities and bulk. Reaction water
        # is separately recorded in the closure table.
        net = math.fsum(transfer) * count
        delta = float(row["bulk_water_kg_after"]) - float(row["bulk_water_kg_before"])
        check_close(net, delta, "bulk capacity exchange", atol=1e-17)
        max_transfer = max(max_transfer, abs(net-delta))
    summary.update(max_capacity_transfer_residual_kg=max_transfer, max_capacity_noise=max_noise)
    if doc["rate_control"]["enabled"]:
        log = json.loads((folder / "rate_control_log.json").read_bytes())
        require(len(log) == steps, "rate count")
        schema = doc["rate_control"]["template_block"]["schema_version"]
        require(schema in ("stage10_hem_v2_rate_control_v2", "stage10_hem_v2_rate_control_v3"),
                "unrecognized rate inventory semantics")
        legacy = schema == "stage10_hem_v2_rate_control_v2"
        summary["inventory_source"] = "v2 recovered using pre-step capacities" if legacy else "v3 log"
        for i, record in enumerate(log):
            require(record["schema_version"] == schema and len(record["shells"]) == m
                    and record["time_s"] == states[i].time_s, "rate time")
            for k, row in enumerate(record["shells"]):
                n = states[i].shells[k].mol[0]
                capacity = float(trajectory[i*m+k]["reference_water_kg"])
                require(row["shell_index"] == k, "rate order")
                check_close(row["stored_mol_per_kgw"] * capacity, n, "pre-reaction inventory")
                initial_n = row["n0_mol_per_kgw"] * row["cap0_kg_water_per_particle"]
                check_close(initial_n, states[0].shells[k].mol[0], "initial inventory")
                if not legacy:
                    check_close(capacity, row["cap_kg_water_per_particle"], "pre-step capacity")
                    check_close(row["M_mol_per_particle"], n, "inventory log")
                    check_close(row["M0_mol_per_particle"], initial_n, "initial inventory log")
                allowed = row["permitted_mol_per_kgw"] * capacity
                require(0 <= allowed <= n + 1e-24, "permitted dissolution exceeds inventory")
                if "area_proxy_m2" in row:
                    check_close(row["area_proxy_m2"], capacity * row["area_now_m2_per_kgw"], "area units")
                    check_close(row["permitted_mol_per_particle"], allowed, "cap units")
        summary["rate_rows"] = steps * m
    summary.update(final_time_s=states[-1].time_s, verification_status="NUMERICAL_PASS",
                   scope="serialized gates and balances; no mesh or time convergence claim")
    return summary
