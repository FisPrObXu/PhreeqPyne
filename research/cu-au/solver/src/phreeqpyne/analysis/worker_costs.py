"""Cross-check completed worker clocks and read-only OS samples without fitting a leak model."""
from __future__ import annotations

from collections import Counter
import math

from ..particle.verification import require

CLOCKS = ("transport", "chemistry", "nonlinear_iteration", "newton_fallback", "conservation",
          "rollback", "morphology", "checkpoint", "logging", "serialization", "scheduler", "other")


def summarize_worker(stats, iterations, commit, hours, trials):
    """One complete trace only. All values in seconds, bytes or counts unless otherwise named."""
    accepted, rejected = stats["accepted"], stats["rejected"]
    require(stats["controls"] and accepted == stats["segment_accepted"] > 0
            and stats["segment_rejected"] == rejected == stats["verified_rm_rollbacks"]
            and stats["restore_s"] == 0, "require complete worker with verified rollbacks")
    attempts = accepted + rejected
    require(len(trials) == attempts and all(type(x["accepted"]) is bool for x in trials) and
            sum(x["accepted"] for x in trials) == accepted,
            "different trial counts")
    wall = stats["wall_s"]
    split = stats["timing"]["exclusive_s"]
    require(wall > 0 and set(split) == set(CLOCKS) and all(v >= 0 for v in split.values()) and
            math.isclose(math.fsum(split.values()), stats["timing"]["covered_s"], rel_tol=1e-10)
            and 0 <= stats["timing"]["covered_s"] <= wall, "missing or overlapping timed component")
    solves, counts = iterations["solves"], iterations["counts"]
    commands = stats["chemistry_commands"]
    require(len(solves) == stats["solves"] and counts["commands"] == commands
            and sum(x["commands"] for x in solves) <= commands
            and all(sum(x[k] for x in solves) == counts[k] for k in ("evaluations", "jacobians")),
            "missing solver calls")
    queue = Counter()
    for s in solves:
        key = s["t"], s["dt"]
        if s["cached"]:
            require(queue[key] > 0 and not s["presolve"] and s["commands"] == s["evaluations"] == 0
                    and s["success"], "invalid solve reuse")
            queue[key] -= 1
        if s["presolve"] and s["success"]:
            queue[key] += 1
    require(not any(queue.values()), "unconsumed presolve")
    unsuccessful = [s for s in solves if not s["success"]]
    expensive = [s for s in unsuccessful if s["jacobians"] >= 90]
    require(stats["schema_rewrites"] == 0 and commit["generation"] == stats["commits"]
            and stats["csv_bytes"] == sum(x["bytes"] for x in commit["tables"].values()), "CSV write meter")
    cache = stats["phase_fragments"]
    require(0 <= cache["currsize"] <= cache["maxsize"], "phase cache")
    return dict(accepted=accepted, rejected=rejected, rejection_rate=rejected/attempts,
                wall_s=wall, cpu_s=stats["cpu_s"], s_per_accept=wall/accepted,
                simulated_h_per_wall_h=hours*3600/wall, cpu_s_per_simulated_h=stats["cpu_s"]/hours,
                rejection_wall_s=stats["rejection_wall_s"],
                rejection_cost_fraction=stats["rejection_wall_s"]/wall,
                accepted_iterations=sum(s["iterations"] for s in trials if s["accepted"]),
                chemistry_commands=commands, commands_per_accepted_step=commands/accepted,
                commands_outside_solve=commands-sum(s["commands"] for s in solves),
                evaluations=counts["evaluations"], jacobians=counts["jacobians"],
                presolve_reused=stats["presolve"]["reused"], presolve_success_s=stats["presolve"]["success_wall_s"],
                failed_solves=len(unsuccessful), failed_solve_s=math.fsum(s["wall_s"] for s in unsuccessful),
                expensive_failed_solves=len(expensive), expensive_failed_commands=sum(s["commands"] for s in expensive),
                expensive_failed_s=math.fsum(s["wall_s"] for s in expensive),
                expensive_first_t_s=min((s["t"] for s in expensive), default=None),
                expensive_last_t_s=max((s["t"] for s in expensive), default=None),
                peak_rss_bytes=stats["peak_rss_bytes"], written_bytes=stats["written_bytes"],
                csv_bytes=stats["csv_bytes"], commits=stats["commits"], cache_occupancy=cache["currsize"],
                cache_slots=cache["maxsize"], outside_clock_s=wall-stats["timing"]["covered_s"],
                **{key+"_s": split[key] for key in CLOCKS})


def summarize_samples(rows, identity):
    require(len(rows) >= 2, "insufficient samples")
    first, last = rows[0], rows[-1]
    fields = ("timestamp_s", "cpu_s", "read_bytes", "write_bytes", "accepted", "rejected",
              "generation", "simulated_s", "csv_bytes")
    private = all(r["private_bytes"] for r in rows)
    for i, row in enumerate(rows):
        require(int(row["pid"]) == identity["pid"] and float(row["timestamp_s"]) >= identity["created"],
                "different process")
        require(all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in fields+("rss_bytes",)),
                "invalid counter")
        if i:
            prev = rows[i-1]
            require(float(row["timestamp_s"]) > float(prev["timestamp_s"])
                    and all(float(row[k]) >= float(prev[k]) for k in fields), "non-monotone sample")
            if row["accepted"] == prev["accepted"]:
                require(row["timeline_sha256"] == prev["timeline_sha256"], "history changed")
    elapsed = float(last["timestamp_s"])-float(first["timestamp_s"])
    delta = {k: float(last[k])-float(first[k]) for k in fields[1:]}
    return dict(pid=identity["pid"], series=identity["series"], shells=identity["shells"],
                samples=len(rows), elapsed_s=elapsed, cpu_fraction_single_core=delta["cpu_s"]/elapsed,
                rss_change_bytes=int(last["rss_bytes"])-int(first["rss_bytes"]),
                max_observed_rss_bytes=max(int(r["rss_bytes"]) for r in rows),
                private_change_bytes=int(last["private_bytes"])-int(first["private_bytes"]) if private else None,
                first_sim_s=float(first["simulated_s"]), last_sim_s=float(last["simulated_s"]),
                **{"delta_"+k: v for k, v in delta.items()})
