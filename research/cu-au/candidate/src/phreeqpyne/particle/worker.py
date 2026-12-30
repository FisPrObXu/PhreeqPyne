"""Private single-process Pyneral v7 driver for a single finite vessel."""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import psutil

from .runtime import DATABASE, RESOURCES, runtime_dir, sha, verify_runtime


def identity(args, targets, template, files):
    base = Path(__file__).resolve().parent
    modules = [*base.glob("model/*.py"), *base.glob("checkpoint/*.py"),
               *(base / f"{name}.py" for name in (
                   "worker", "runtime", "configuration", "instrumentation", "efficiency", "incremental_csv",
                   "output_rows", "history", "output_commit", "timing", "progress",
                   "iteration_workspace", "newton_workspace", "phase_trials", "nonlinear",
                   "coupled_vessel", "vessel", "step_audit", "transport_residual", "geometry",
                   "exploration", "loading", "single_grain")),
               *(base.parent / "icdr" / f"{name}.py" for name in (
                   "linked", "native", "performance", "targeted_coupling"))]
    return dict(software="Pyneral v7.1.0.dev0", solver="v6_stepcons", audit=args.audit,
                rollback=template.get("execution", {}).get("rollback", "legacy"),
                nonlinear=template.get("execution", {}).get("nonlinear", "legacy"),
                hours=args.hours, targets_s=targets, series=args.series, interval_s=args.interval_s,
                shells=template["particle"]["n_shells"], template_sha256=sha(args.config),
                python=sys.version, numpy=np.__version__, runtime=files,
                resources={p.relative_to(RESOURCES).as_posix(): sha(p)
                           for p in sorted(RESOURCES.rglob("*")) if p.is_file()},
                sources={p.relative_to(base.parent).as_posix(): sha(p) for p in sorted(modules)})


def check_controller(template):
    """Keep one time intervention per experiment and reject mislabelled controls."""
    config = template["numerics"]
    controller = config.get("controller", "legacy")
    overrides = {k: v for k, v in config.get("overrides", {}).items() if k != "solver_dt_max_s"}
    if ("windows_s" in config) != (controller == "local_stops_v1"):
        raise ValueError("windows_s requires the local_stops_v1 controller")
    if controller == "legacy" and not overrides:
        return
    if controller == "local_stops_v1" and not overrides and template.get("execution", {}) == {
            "rollback": "rm_cells_v1", "nonlinear": "legacy"}:
        return
    if (controller == "rejection_memory_r1"
            and {k: v for k, v in template.get("execution", {}).items() if k != "history_storage"}
            == {"rollback": "rm_cells_v1", "nonlinear": "legacy"}
            and overrides == {"solver_dt_reject_ceiling_factor": 0.5,
                              "solver_dt_reject_cooldown_steps": 8}):
        return
    raise ValueError("unverified controller or solver overrides")


def local_targets(targets, windows, horizon_s, cap_s):
    """Add hard time stops in seconds. Leave the adaptive controller and tolerances intact."""
    if not isinstance(windows, list) or not windows:
        raise ValueError("windows_s must be a nonempty list")
    previous = 0
    stops = set(targets)
    for item in windows:
        if (not isinstance(item, dict) or set(item) != {"start_s", "end_s", "spacing_s"}
                or any(type(v) is not int for v in item.values())):
            raise ValueError("each local window requires integer start_s, end_s, spacing_s")
        start, end, spacing = item["start_s"], item["end_s"], item["spacing_s"]
        if not (previous <= start < end <= horizon_s and 0 < spacing <= cap_s):
            raise ValueError("invalid, overlapping or unordered local window, or spacing exceeds cap")
        # A shortened validation or pilot run may end before some of the windows.
        stop = min(end, int(targets[-1]))
        if start < stop:
            stops.update(range(start or spacing, stop, spacing))
            stops.add(stop)
        previous = end
    return sorted(map(float, stops))


def prepare(args, runner, files):
    from .configuration import read_config, validate
    template = read_config(args.config)
    numbers = validate(template, args, runner)
    template["_path"] = str(args.config)
    schedule = template["schedule"]
    if args.series not in ("A", "B") or not 1 <= args.hours <= 24 * schedule["end_day"]:
        raise ValueError("invalid series or duration outside schedule")
    if args.interval_s < 1:
        raise ValueError("checkpoint interval must be positive in seconds")
    if numbers["_provenance"]["profile"] != "v6_stepcons":
        raise ValueError("v7 requires v6_stepcons")
    check_controller(template)
    if (numbers["step_conservation_rtol"] != 1e-6 or numbers["step_conservation_atol_mol"] != 1e-16
            or numbers["closure_tol_per_particle"] != 1e-12
            or not 0 < numbers["solver_dt_max_s"] <= 3600
            or runner.s10n.solver_block(numbers, template["solver"])["max_iter"] != 100):
        raise ValueError("unverified solver or conservation controls")
    stop = args.hours * 3600
    targets = [t for t in runner.build_times(schedule) if t < stop] + [float(stop)]
    if template["numerics"].get("controller") == "local_stops_v1":
        targets = local_targets(targets, template["numerics"]["windows_s"],
                                schedule["end_day"]*86400, numbers["solver_dt_max_s"])
    for key in ("landmark_days", "checkpoint_days"):
        schedule[key] = [d for d in schedule[key] if d * 86400 <= stop]
    inputs = identity(args, targets, template, files)
    from .model import pilot_chc
    inputs["pilot_bulk_chc"] = {"enabled": pilot_chc.enabled(), "rate_mol_s": pilot_chc.rate(),
        "scope": "bulk only; synthetic finite cap, not calibrated; no t0 precipitation"}
    if "controller" in template["numerics"]:
        inputs["controller"] = template["numerics"]["controller"]
    if "history_storage" in template.get("execution", {}):
        inputs["history_storage"] = template["execution"]["history_storage"]
    return template, inputs


def dump(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False, ensure_ascii=False)


def run(args):
    files = verify_runtime()
    base = runtime_dir()
    os.environ["PHREEQPYNE_ICDR_LIBRARY"] = str(base / "icdr.dll")
    from .model import trajectory as runner  # installs 15 channels before vessel imports
    from .checkpoint.rolling import Rolling
    from .checkpoint.cells import require
    from . import efficiency, iteration_workspace, newton_workspace
    from .instrumentation import Meter, observe
    from .output_rows import Rows
    from .timing import Clock, measure

    template, inputs = prepare(args, runner, files)
    if args.action == "validate":
        print(json.dumps(inputs, indent=2))
        return
    case = Path.cwd().resolve()
    require(not any(case.iterdir()), "worker needs a fresh case directory")
    dump(case / "trial.json", inputs)
    rolling = Rolling(args, inputs)
    from .checkpoint.transaction import AcceptedChemistry
    guard = AcceptedChemistry(rolling) if inputs["rollback"] == "rm_cells_v1" else None
    meters = (Meter(), Meter())
    pending = None
    stats, record = {}, {}
    start, cpu = perf_counter(), process_time()
    clock = Clock()

    def flush():
        nonlocal pending
        fingerprints = [m.split() for m in meters]
        if pending is not None:
            trace.write(json.dumps([*pending, *fingerprints], allow_nan=False) + "\n")
            trace.flush()
            pending = None

    def boundary(state):
        nonlocal pending
        flush()
        rolling.boundary(runner, state)
        if guard is not None:
            guard.capture(state["model"])
        pending = (float(state["model"].time_s), float(state["dt"]),
                   state["step_index"], len(state["rejection_rows"]))

    def row_factory(name):
        rows = Rows(case / "work", chunk=12 if name == "step_log" else 128)
        resources.callback(rows.close)
        return rows

    try:
        with (ExitStack() as resources,
              efficiency.install(runner, base / "selected_output_bridge.dll", stats,
                                 case / "output_commit.json",
                                 spill_history=inputs.get("history_storage") == "spill_v1"),
              (case / "trials.jsonl").open("x", encoding="ascii") as trace,
              rolling.watch(), observe(runner, meters, record, mode=inputs["nonlinear"], case=case),
              iteration_workspace.install(runner, record, check=False),
              newton_workspace.install(record, reference=False, workers=1),
              measure(runner, rolling, clock)):
            result = runner.run_series(
                args.series, template, case / "out", case / "work", overwrite=False,
                chemistry_backend="rm", rm_dll=str(base / "PhreeqcRM.dll"), rm_mode="persistent",
                rm_threads=1, targets=inputs["targets_s"],
                on_begin=lambda state: rolling.begin(runner, state), on_boundary=boundary,
                row_factory=row_factory, rollback=guard)
            flush()
    finally:
        os.chdir(case)
    stats.update(timing=clock.report(), wall_s=perf_counter()-start, cpu_s=process_time()-cpu,
                 accepted=result["accepted_steps"], rejected=result["rejections_count"],
                 controls=result["all_original_controls_passed"])
    stats["chemistry_commands"] = record["counts"]["commands"]
    stats["solves"] = len(record["solves"])
    presolves = [s for s in record["solves"] if s["presolve"]]
    stats["presolve"] = dict(
        attempts=len(presolves), reused=sum(s["cached"] and not s["evaluations"] for s in record["solves"]),
        success_wall_s=sum(s["wall_s"] for s in presolves if s["success"]),
        failure_wall_s=sum(s["wall_s"] for s in presolves if not s["success"]))
    stats["nonlinear_failed_wall_s"] = sum(
        item["wall_s"] for item in record["solves"] if not item["success"])
    stats["restore_s"] = rolling.restore_seconds
    stats["segment_accepted"] = stats["accepted"] - rolling.initial_step
    stats["segment_rejected"] = stats["rejected"] - rolling.initial_rejected
    if guard is not None:
        require(stats["segment_rejected"] == guard.count, "missing chemistry rollback")
        stats.update(verified_rm_rollbacks=guard.count, rm_recovery_commands=guard.local_calls)
    stats["rejection_wall_s"] = 0.0
    if stats["segment_rejected"]:
        with (case / "out" / args.series / "rejections.csv").open(
                encoding="utf-8-sig", newline="") as stream:
            csv.field_size_limit(256 * 1024 * 1024)
            stats["rejection_wall_s"] = sum(float(row["wall_s"]) for i, row in
                                            enumerate(csv.DictReader(stream))
                                            if i >= rolling.initial_rejected)
    process = psutil.Process()
    memory = process.memory_info()
    stats["peak_rss_bytes"] = getattr(memory, "peak_wset", memory.rss)
    stats["written_bytes"] = process.io_counters().write_bytes
    dump(case / "performance.json", stats)
    dump(case / "iterations.json", record)
    require(stats["controls"] and result["step_conservation_v6"]["all_steps_passed"]
            and result["engine"]["database_sha256"] == files[DATABASE],
            "baseline controls or database identity failed")
    require(record["newton"]["command_count"] == record["counts"]["commands"]
            and record["newton"]["ordered_sha256"] == record["command_sha256"],
            "serial chemistry command order mismatch")
    require(not rolling.first and rolling.stop is None, "requested boundary not reached")
    rolling.emit("complete", time_s=rolling.end, generation=len(rolling.journal.blocks))


if __name__ == "__main__":
    options = argparse.Namespace(**json.loads(sys.argv[1]))
    options.config = Path(options.config)
    if options.resume_dir:
        options.resume_dir = Path(options.resume_dir)
    run(options)
