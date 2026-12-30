"""Audit chronological trial and rejection histories without retaining solver workspaces."""
from __future__ import annotations

import csv
import math
from ..particle.verification import require, table


def history(folder):
    """Rejections precede the accepted step at the same starting physical time."""
    previous = csv.field_size_limit(1 << 28)
    try:
        return _history(folder)
    finally:
        csv.field_size_limit(previous)


def _history(folder):
    seq = []
    rejected = iter(table(folder, "rejections")) if (folder / "rejections.csv").is_file() else iter(())
    item = next(rejected, None)
    time = 0.

    def trial(start, duration, wall, *, accepted, error="", strategy="", iterations=None, drift=None):
        require(math.isfinite(duration) and duration > 0 and math.isfinite(wall) and wall >= 0,
                "invalid trial time")
        require(abs(start-time) <= 4*math.ulp(max(time, duration)), "trial time discontinuity")
        seq.append(dict(trial=len(seq)+1, step=index if accepted else None,
                        start_s=start, dt_s=duration, accepted=accepted, wall_s=wall,
                        iterations=iterations, global_relative_drift=drift, strategy=strategy,
                        rejection_reason=error))

    for index, row in enumerate(table(folder, "step_log"), 1):
        start, end = float(row["t_start_s"]), float(row["time_s"])
        require(row["accepted"] == row["audit_passed"] == row["h_o_passed"] == "True"
                and int(row["step_index"]) == index, "unverified step")
        while item and float(item["time_s_before_s"]) == time:
            require(item["checkpoint_rollback_equal"] == "True", "rollback mismatch")
            trial(time, float(item["attempted_dt_s"]), float(item["wall_s"]), accepted=False,
                  error=item["error"] or item["error_type"])
            item = next(rejected, None)
        dt = float(row["dt_s"])
        require(abs((end-start)-dt) <= 4*math.ulp(end), "inconsistent accepted dt")
        trial(start, dt, float(row["wall_s"]), accepted=True, strategy=row["strategy"],
              iterations=int(row["coupled_iterations"]), drift=float(row["global_relative_drift"]))
        time = end
    require(item is None, "unmatched rejection")
    return seq
