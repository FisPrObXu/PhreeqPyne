"""Admit independent single-thread jobs. The historical long-first order is opt-in."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

from .cli import launch


def order(jobs, policy):
    if policy == "fifo":
        return jobs
    if policy != "long":
        raise ValueError(policy)
    # Historical two-hour pilot wall seconds. Used only to schedule A/B controls.
    costs = {"A": 18.0404, "B": 10.6071}
    return sorted(jobs, key=lambda item: -costs[item[1]])


def batch(label, cap, workers, *, jobs=None, output=None, runtime=None, policy="fifo"):
    if not label.isalnum() or cap not in range(1, 9) or workers != 1:
        raise ValueError("unsafe schedule")
    if not jobs or any(j.get("series") not in ("A", "B") for j in jobs):
        raise ValueError("expected a nonempty A/B case list")
    if len({j["id"] for j in jobs}) != len(jobs) or any(not j["id"].isalnum() for j in jobs):
        raise ValueError("job IDs must be unique and alphanumeric")
    queue = order([(i, j["series"]) for i, j in enumerate(jobs)], policy)
    output.mkdir(parents=True, exist_ok=False)

    def execute(item):
        index, group = item
        job = jobs[index]
        start = perf_counter()
        options = SimpleNamespace(config=Path(job["config"]), series=group, action="run",
                                  hours=job["hours"], audit=job.get("audit", "legacy"),
                                  interval_s=job.get("interval_s", 86400), runtime=runtime,
                                  output=output / job["id"])
        code = launch(options)
        return dict(id=job["id"], exit_code=code, wall_s=perf_counter()-start,
                    hours=job["hours"] if code == 0 else 0)

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=cap) as pool:
        results = list(pool.map(execute, queue))
    wall = perf_counter() - start
    done = sum(x["exit_code"] == 0 for x in results)
    report = dict(jobs=results, cap=cap, threads=workers, wall_s=wall,
                  completed=done, job_throughput_h=3600 * done / wall,
                  simulated_h_per_wall_h=3600 * sum(x["hours"] for x in results) / wall)
    (output / "batch.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return int(done != len(results))


def submit(args):
    jobs = json.loads(args.config.read_bytes())
    for job in jobs:
        job["config"] = (args.config.parent / job["config"]).resolve(strict=True)
    return batch("v7", args.jobs, 1, jobs=jobs, runtime=args.runtime,
                 output=args.output.resolve(), policy=args.order)
