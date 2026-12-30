"""Resolve the pinned examples in a source tree, standard installation or --target site."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import site
import sysconfig

from .runtime import DATABASE, MANIFEST_SHA256, sha
from .study import materialize, write

DESIGN = "df09f08429e3a8ad85c381a03127b11af82f6eb0b45241e885ec3c67f2f96ba0"
SINGLE = "eb163655bd21da27c2890fa5527912a9859014a232f950bbd421761486895bbb"
TRAJECTORY_DESIGN = "0f6a066ed6dd2fce8cb132d289a92df478067cfe1cd2b286960bdea1befbefc2"
WINDOW_DESIGN = "dccca816f7fa4a07a2ef8f18b3cc7b99237dae417b61ab6ce2f903d6f4def0b6"
TRAJECTORIES = {
    "M0": "030967e35f34d364e0bb766a09460be3a999e4269570f82bed8c9500ebbb6a07",
    "M1": "0b13f57d8e5b1dfbf4b624d52af2b315d79cb650883cf41490136a2983f0277f",
    "Half": "0db57af9edee3bf7ecf11a5c80097fa2b19b977188327118bc5ad442b2638407",
    "Quarter": "c9769aed19fe747e4e0e60e0b614834f0d833ed2409f2030743a0a08ee2f65e0",
    "C1": "3279882f3b0c6e73378d7b50f60d4893a082615c686fe73e9eb9ef5f7383845e",
    "Local": "5930be6a0fe4e189853a716abdebb5e54ac6bc92fa4fe5247f5faac89ce3655d",
}


def example_design(single=False):
    here = Path(__file__).resolve().parents[2]
    locations = [here/"share/pyneral", Path(sysconfig.get_path("data"))/"share/pyneral"]
    if site.USER_BASE:
        locations.append(Path(site.USER_BASE)/"share/pyneral")
    if here.name == "src" and (here.parent/"pyproject.toml").is_file():
        locations.insert(0, here.parent)
    for root in locations:
        path = root/"experiments/pyneral_v7"/("single_grain.json" if single else "design.json")
        if path.is_file():
            sha(path, SINGLE if single else DESIGN)
            return path
    raise FileNotFoundError("Missing installed Pyneral case data under share/pyneral")


def explicit_mixtures(args):
    protocol = example_design(single=True)
    plan = json.loads(protocol.read_bytes())
    src = protocol.parent/plan["source"]
    sha(src, plan["sha256"])
    sha(args.runtime/"manifest.json", MANIFEST_SHA256)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for name, changes in plan["cases"].items():
        cfg = json.loads(src.read_bytes())
        for key, value in changes.items():
            if key == "initial_radius_um":
                cfg["single_grain"][key] = value
            elif key == "CuCl_fraction":
                cfg["single_grain"]["feed_mol"]["CuCl"] *= value
            elif key in ("temperature_C", "pressure_bar"):
                cfg["chemistry"][key] = value
            else:
                raise ValueError("unknown one-grain contrast")
        if changes:
            cfg["single_grain"]["source"] += f" One independent synthetic change {changes}."
        path = args.output/(name+".json")
        write(path, cfg)
        if not changes:
            sha(path, plan["sha256"])
        control = plan["controls"]
        jobs.append(dict(id=name, series=control["series"], config=path.name,
                         hours=control["hours"], interval_s=control["interval_s"], audit="legacy"))
    write(args.output/"batch.json", jobs)
    write(args.output/"design_identity.json", dict(
        protocol=sha(protocol), baseline=sha(src),
        inputs={p.name: sha(p) for p in sorted(args.output.glob("*.json"))}))
    print(args.output/"batch.json")
    return 0


def trajectories(args):
    """Materialize selected registered inputs without starting any long jobs."""
    labels = args.trajectory
    if len(set(labels)) != len(labels) or not labels or not set(labels) <= TRAJECTORIES.keys():
        raise ValueError("select each registered single-grain trajectory once")
    directory = example_design(single=True).parent
    timing = directory/"one_numerics.json"
    sha(timing, TRAJECTORY_DESIGN)
    plan = json.loads(timing.read_bytes())
    sha(directory/"rejection_memory.json", plan["controller_sha256"])
    local = directory/"one_local.json"
    sha(local, WINDOW_DESIGN)
    base = directory/plan["baseline_configuration"]
    sha(base, plan["baseline_sha256"])
    design = json.loads(base.read_bytes())
    source = directory.parents[1]/design["baseline_configuration"]
    sha(source, design["baseline_sha256"])
    sha(args.runtime/"manifest.json", MANIFEST_SHA256)
    sha(args.runtime/DATABASE, design["database_sha256"])
    args.output.mkdir(parents=True, exist_ok=False)
    jobs, hashes = [], {}
    for label in labels:
        name = "one"+label+"B"
        cfg = json.loads(source.read_bytes())
        spec = plan["numerical_configuration"].get(name, {})
        if spec.get("base", label) == "M0" or label == "Local":
            cfg["rate_control"] = {"enabled": False}
        cfg["numerics"]["overrides"].update(spec.get("overrides", {}))
        if label == "Local":
            cfg["numerics"].update(json.loads(local.read_bytes())["numerical_configuration"])
        if label == "C1":
            cfg["numerics"]["controller"] = "rejection_memory_r1"
        dest = args.output/(name+".json")
        write(dest, cfg)
        hashes[dest.name] = sha(dest, TRAJECTORIES[label])
        jobs.append(dict(id=name, config=dest.name, series="B", hours=216, interval_s=86400, audit="legacy"))
    write(args.output/"batch.json", jobs)
    write(args.output/"design_identity.json", dict(protocol=sha(base), time_controls=sha(timing),
                                                   local_stops=sha(local),
                                                   baseline=sha(source), inputs=hashes,
                                                   batch=sha(args.output/"batch.json")))
    print(args.output/"batch.json")
    return 0


def materialize_example(args):
    if getattr(args, "trajectory", None):
        return trajectories(args)
    if args.single_grain:
        return explicit_mixtures(args)
    return materialize(argparse.Namespace(config=example_design(), output=args.output, runtime=args.runtime,
                                          cases=["M0"], series=["A", "B"], shells=[4], dt_max=[3600],
                                          hours=2, interval_s=3600))
