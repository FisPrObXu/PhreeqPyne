"""Read a committed particle timeline without loading the chemistry or the history into memory."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from ..particle.verification import require


def _lines(path, meta):
    remaining = meta["bytes"]
    require(type(remaining) is int and remaining > 0, "invalid committed size")
    digest = sha256()
    with path.open("rb") as stream:
        first = True
        while remaining:
            line = stream.readline(remaining)
            require(line.endswith(b"\n"), "truncated timeline record")
            remaining -= len(line)
            digest.update(line)
            yield line.decode("utf-8-sig" if first else "utf8")
            first = False
    require(digest.hexdigest() == meta["sha256"], "unverified timeline")


def committed(root, series):
    require(series in ("A", "B"), "unknown series")
    index = json.loads((root/"output_commit.json").read_bytes())
    tables = index["tables"]
    require(all(type(q[k]) is int and q[k] >= 0 for q in tables.values() for k in ("rows", "bytes")),
            "invalid table offset")
    name = "particle_timeline.csv"
    meta = tables[name]
    previous = -1.
    latest = None
    rows = csv.DictReader(_lines(root/"out"/series/name, meta))
    for i, row in enumerate(rows):
        time = float(row["time_s"])
        latest = float(row["segment_dt_s"]) if i else None
        require(int(row["step_index"]) == i and row["series"] == series and isfinite(time)
                and ((i == 0 and time == 0) or (i and time > previous and isfinite(latest) and latest > 0)),
                "inconsistent timeline")
        previous = time
    accepted = tables.get("step_log.csv", {}).get("rows", 0)
    rejected = tables.get("rejections.csv", {}).get("rows", 0)
    require(previous >= 0 and accepted == i == meta["rows"]-1, "inconsistent accepted count")
    return dict(accepted=accepted, rejected=rejected, generation=index["generation"],
                simulated_s=previous, last_accepted_dt_s=latest,
                csv_bytes=sum(q["bytes"] for q in tables.values()), timeline_sha256=meta["sha256"])


def worker_status(root: Path):
    trial = json.loads((root/"trial.json").read_bytes())
    group = trial["series"]
    target = trial["hours"]*3600
    require(group in ("A", "B") and type(target) is int and target > 0, "invalid job metadata")
    info = dict(case=str(root), series=group, target_s=target, shells=trial["shells"],
                solver=trial["solver"], audit=trial["audit"], rollback=trial["rollback"],
                nonlinear=trial["nonlinear"], controller=trial.get("controller", "default"),
                status="awaiting_commit", checkpoint_recorded_s=None, complete=False)
    # Read the log first, so a newer commit cannot turn an earlier observation into a false success.
    events = root/"rolling.jsonl"
    if events.exists():
        with events.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                entry = json.loads(line)
                if entry["action"] == "save":
                    info["checkpoint_recorded_s"] = entry["time_s"]
                if entry["action"] == "restore":
                    info["restored_s"] = entry["time_s"]
                if entry["action"] == "complete":
                    require(entry["time_s"] == target, "different endpoint")
                    info["complete"] = True
                info["last_event_elapsed_s"] = entry["elapsed_s"]
    if not (root/"output_commit.json").exists():
        require(not info["complete"], "missing final commit")
        return info
    info.update(committed(root, group))
    t = info["simulated_s"]
    require(t <= target and (not info["complete"] or t == target), "timeline endpoint mismatch")
    info.update(status="complete" if info["complete"] else "committed", t_h=t/3600, t_d=t/86400)
    return info
