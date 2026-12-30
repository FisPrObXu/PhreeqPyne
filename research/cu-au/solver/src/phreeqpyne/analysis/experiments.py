"""Read-only consistency checks of trial histories and independent transport traces."""
from __future__ import annotations

from collections import Counter
import math

from ..particle.verification import require


def replay_controller(trials, records, cap, *, cooldown=8, ceiling=0.5):
    """Independent replay for the v6_stepcons proportional controller, 100-iteration limit."""
    left, last, time, counts, capped = 0, None, 0., Counter(), 0
    schedule = iter(z for z in records if z["event"] == "accept")
    for trial in trials:
        accepted = trial["accepted"]
        require(accepted in ("True", "False"), "malformed trial")
        counts[accepted] += 1
        dt = float(trial["dt_s"])
        require(0 < dt <= cap, "attempted dt outside cap")
        if accepted == "False":
            require(float(trial["start_s"]) == time, "rejected time")
            last, left = dt, cooldown
            continue
        item = next(schedule, None)
        time += dt
        it = int(trial["iterations"])
        require(item and item["time_s"] == time and item["dt_s"] == dt and item["iterations"] == it
                and 0 <= it <= 100, "inconsistent accepted step")
        require(item["last_rejected_dt_s"] == last and item["reject_cooldown_remaining_before"] == left,
                "rejection memory")
        growth = 1. + (1. - it/100.)
        proposal = min(cap, dt*growth)
        limit = max(dt, last*ceiling) if left else cap
        require(item["growth_factor_applied"] == growth and item["next_dt_s"] == min(limit, proposal)
                and item["reject_ceiling_applied"] == (proposal > limit), "controller proposal")
        capped += int(proposal > limit)
        left = max(0, left-1)
    require(counts["True"] and next(schedule, None) is None, "controller coverage")
    return dict(accepted=counts["True"], rejected=counts["False"], capped=capped, end_s=time)


def check_audit(record, mode):
    """Validate denominator and reported decisions, keeping the cell gate mandatory."""
    require(mode in ("shadow", "gross") and record["mode"] == mode and record["rows"],
            "wrong audit identity")
    names = [row["element"] for row in record["rows"]]
    require(len(set(names)) == len(names), "duplicate audit channel")
    require(math.isfinite(record["tolerance"]) and record["tolerance"] > 0, "invalid tolerance")
    decisions = {}
    for basis in ("legacy", "gross"):
        decisions[basis] = record["row_passed"] and all(
            row[basis+"_"+side+"_passed"] for row in record["rows"] for side in ("global", "interface"))
        require(decisions[basis] == record[basis+"_passed"], "inconsistent transport decision")
    require(record["passed"] == decisions["gross" if mode == "gross" else "legacy"],
            "wrong active gate")
    require(record["rescued_by_gross"] == (not decisions["legacy"] and decisions["gross"])
            and record["regressed_by_gross"] == (decisions["legacy"] and not decisions["gross"]),
            "inconsistent reclassification")
    for row in record["rows"]:
        factors = [row["gross_"+key+"_scale_mol"] for key in ("storage", "source", "flux")]
        require(all(math.isfinite(q) and q >= 0 for q in factors)
                and row["gross_scale_mol"] == max(1e-30, *factors), "wrong gross scale")
        for side in ("global", "interface"):
            error = abs(row[side+"_residual_mol"])
            require(math.isfinite(error), "nonfinite residual")
            for basis in ("legacy", "gross"):
                scale = row["gross_scale_mol"] if basis == "gross" else row["legacy_"+side+"_scale_mol"]
                require(math.isfinite(scale) and scale > 0 and
                        error/scale == row[basis+"_"+side+"_scaled_residual"], "wrong relative residual")
    for side in ("global", "interface"):
        peak = max(abs(row[side+"_residual_mol"]) for row in record["rows"])
        require(peak == record["gross_"+side+"_max_absolute_mol"], "wrong absolute maximum")
    return decisions


def time_path(trials):
    return [(float(x["start_s"]), float(x["dt_s"]), x["accepted"] == "True") for x in trials]


def common_prefix(left, right):
    for i, (x, y) in enumerate(zip(left, right)):
        if x != y:
            return i
    return min(len(left), len(right))
