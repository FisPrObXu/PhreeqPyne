"""Stable particle subcommands. Each job owns a fresh directory and Python process."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from .runtime import runtime_dir

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def register(commands):
    particle = commands.add_parser("particle", help="Pyneral v7 mineral replacement")
    sub = particle.add_subparsers(dest="action", required=True)
    from .scheduler import submit
    from .study import register as register_design
    register_design(sub)
    from ..analysis.cli import register as register_analysis
    register_analysis(sub)
    from .example import TRAJECTORIES, materialize_example
    example = sub.add_parser("example", help="create packaged two-hour inputs or a selected nine-day study")
    mode = example.add_mutually_exclusive_group()
    mode.add_argument("--single-grain", action="store_true",
                      help="one physical hematite sphere with an explicit finite liquid and four controls")
    mode.add_argument("--trajectory", nargs="+", choices=tuple(TRAJECTORIES),
                      help="one grain, 216 h, daily checkpoints. Half/Quarter/Local refine M0, C1 is experimental")
    example.add_argument("--output", type=Path, required=True)
    example.add_argument("--runtime", type=Path, default=runtime_dir())
    example.set_defaults(func=materialize_example)
    batch = sub.add_parser("batch", help="schedule independent serial jobs from a JSON array")
    batch.add_argument("--config", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--runtime", type=Path, default=runtime_dir())
    batch.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
    batch.add_argument("--order", choices=("fifo", "long"), default="fifo")
    batch.set_defaults(func=submit)
    for action in ("validate", "run", "resume"):
        parser = sub.add_parser(action)
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--series", choices=("A", "B"), required=True)
        parser.add_argument("--hours", type=int, default=480)
        parser.add_argument("--interval-s", type=int, default=86400)
        parser.add_argument("--audit", choices=("legacy", "shadow", "gross"), default="legacy",
                            help="gross is an independent experimental trajectory")
        parser.add_argument("--runtime", type=Path, default=runtime_dir())
        if action != "validate":
            parser.add_argument("--output", type=Path, required=True)
            parser.add_argument("--interrupt-at", type=int, metavar="SECONDS",
                                help="test only: exit worker with code 75 after a safe checkpoint")
        if action == "resume":
            parser.add_argument("--resume-dir", type=Path, required=True)
            parser.add_argument("--import-v70", action="store_true",
                                help="allow only authenticated v7.0 archive slots")
        parser.set_defaults(func=launch)


def launch(args, *, empty_directory=False):
    env = os.environ.copy()
    env.update({key: "1" for key in THREADS})
    env.update(PYNERAL_RUNTIME=str(args.runtime.resolve(strict=True)),
               PYTHONPATH=str(Path(__file__).resolve().parents[2]),
               PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1",
               PHREEQPYNE_AUDIT_SCALE_MODE=args.audit)
    env.pop("PHREEQPYNE_AUDIT_V7_LOG", None)
    cwd = Path.cwd()
    source = getattr(args, "resume_dir", None)
    options = dict(config=str(args.config.resolve(strict=True)), series=args.series,
                   hours=args.hours, interval_s=args.interval_s, audit=args.audit,
                   resume_dir=str(source.resolve(strict=True)) if source else None,
                   import_v70=getattr(args, "import_v70", False),
                   interrupt_at=getattr(args, "interrupt_at", None), action=args.action)
    if args.action != "validate":
        cwd = args.output.resolve()
        cwd.mkdir(parents=True, exist_ok=empty_directory)
        if any(cwd.iterdir()):
            raise ValueError(f"job directory must be empty: {cwd}")
        if args.audit != "legacy":
            env["PHREEQPYNE_AUDIT_V7_LOG"] = str(cwd / "transport_audit.jsonl")
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "phreeqpyne.particle.worker",
           json.dumps(options, ensure_ascii=True)]
    return subprocess.run(cmd, cwd=cwd, env=env, check=False).returncode
