"""Particle-specific analysis entry points. No chemical engine is loaded."""
from __future__ import annotations

import json
from pathlib import Path

from .particle import export, write_table
from .trends import evaluate


def analyze_case(args):
    info = export(args.input, args.output)
    print(json.dumps({k: info[k] for k in ("verification", "interface_checks")}, indent=2))
    return int(info["verification"]["verification_status"] != "NUMERICAL_PASS")


def partition(args):
    from .partition import export as project
    info = project(args.input, args.output, args.every_step)
    for case, record in info["results"].items():
        print(case, record["verification"]["steps"], record["selected"], record["peak_absolute_drift_mol_vessel"])
    return 0


def trends(args):
    from .comparison import history
    data = {}
    for group, path in [("A", args.a), ("B", args.b)]:
        meta, grain, _ = history(path)
        if meta["series"] != group:
            raise ValueError("invalid data series")
        if data and any(meta[key] != baseline[key] for key in
                        ("template_sha256", "database_sha256", "solver_version")):
            raise ValueError("incompatible group controls")
        baseline = meta
        data[group] = list(grain.values())
    points, deltas = evaluate(data)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "endpoints.csv", points)
    write_table(args.output / "contrasts.csv", deltas)
    return 0


def status(args):
    from .status import worker_status
    print(json.dumps([worker_status(p) for p in args.input], indent=2, allow_nan=False))
    return 0


def compare_cases(args):
    from .comparison import compare
    info = compare(args.left, args.right, args.output, args.hours)
    print(json.dumps({k: info[k] for k in ("coverage", "common_s", "missing_s", "scope")}, indent=2))
    return 0


def plot_case(args):
    from ..visualization.particle import publish
    report = publish(args.input, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def register(sub):
    parser = sub.add_parser("status", help="read the last committed state of one or more worker directories")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.set_defaults(func=status)
    parser = sub.add_parser("analyze", help="verify accepted CSV states and derive mineral and element histories")
    parser.add_argument("--input", type=Path, required=True, help="series directory containing SHA256SUMS")
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(func=analyze_case)
    parser = sub.add_parser("partition", help="check vessel stocks and project solid and pore elements by radius")
    parser.add_argument("--input", nargs="+", type=Path, required=True, help="verified series directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every-step", action="store_true", help="write every accepted state, including initial")
    parser.set_defaults(func=partition)
    parser = sub.add_parser("plot", help="draw a verified particle trajectory and explore its accepted states")
    parser.add_argument("--input", type=Path, required=True, help="analysis folder containing metadata.json")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the figure and data")
    parser.set_defaults(func=plot_case)
    parser = sub.add_parser("compare", help="compare two checked analyses by time, radius and Hem progress")
    for flag in ("left", "right", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--hours", type=float, nargs="+",
                        help="exact accepted times in h, default initial, 1 h, days and shorter endpoint")
    parser.set_defaults(func=compare_cases)
    parser = sub.add_parser("trends", help="evaluate matched A and B analysis directories at days 4 and 9")
    for flag in ("a", "b", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.set_defaults(func=trends)
