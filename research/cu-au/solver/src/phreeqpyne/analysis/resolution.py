"""Resolution sensitivity at common *accepted* times, with no field interpolation."""
from __future__ import annotations

from math import fsum, isfinite
from statistics import median

from ..particle.verification import require

SOLID = ("Hem_mol", "Ccp_mol", "Bn_mol", "Py_mol", "Mag_mol", "Cc_mol",
         "Cu_solid_mol", "Fe_solid_mol", "S_solid_mol", "Au_solid_mol",
         "Cu_in_Bn_mol", "Cu_in_Ccp_mol", "Cu_in_Cc_mol", "Cu_in_Cu_mol")
GRAIN = (*SOLID, "X_Hem", "R_um", "porosity", "Hem_wt_pct", "Ccp_wt_pct", "Bn_wt_pct",
         "Py_wt_pct", "Mag_wt_pct", "delta_Ccp_Bn_pp", "cumulative_S_release_mol_vessel",
         "Cu_pore_mol", "Fe_pore_mol", "S_pore_mol", "bulk_pH", "bulk_pe")
BINS = [(i/4, (i+1)/4) for i in range(4)]


def common_times(left, right, targets):
    """Require archived scheduling stops, never a nearest-neighbour substitute."""
    times = sorted(set(map(float, targets)))
    require(times and all(isfinite(t) and t > 0 for t in times), "invalid time")
    missing = [t for t in times if t not in left or t not in right]
    require(not missing, f"missing accepted times in seconds {missing}")
    return times


def dominance(row, floor):
    """Numerical presence screen only. A nonzero difference is not evidence of robustness."""
    if not row["delta_Ccp_Bn_pp"]:
        return "undefined"
    if max(float(row[p]) for p in ("Ccp_mol", "Bn_mol")) <= floor:
        return "unresolved"
    x = float(row["delta_Ccp_Bn_pp"])
    return "Ccp" if x > 0 else "Bn" if x < 0 else "equal"


def dt_statistics(grain, cap, trials=None):
    seq = [float(row["t_s"]) for row in grain]
    require(len(seq) >= 2 and seq[0] == 0, "missing initial or final point")
    actual = [r for r in trials if r["accepted"] == "True"] if trials is not None else None
    require(actual is None or len(actual) == len(seq)-1, "step count mismatch")
    steps = []
    for row, a, b in zip(grain[1:], seq[:-1], seq[1:], strict=True):
        # The grain table stores b-a. Even when b == a+cap, b-a can round above cap.
        require(a < b <= a+cap and float(row["dt_s"]) == b-a, "invalid accepted step")
        if actual is not None:
            trial = actual[len(steps)]
            dt = float(trial["dt_s"])
            require(0 < dt <= cap and float(trial["start_s"]) == b-dt and a+dt == b,
                    "accepted trial mismatch")
        else:
            dt = b-a
        steps.append(dt)
    return dict(dt_min_s=min(steps), dt_median_s=median(steps), dt_mean_s=fsum(steps)/len(steps),
                dt_max_s=max(steps), at_cap=sum(t == cap for t in steps) if actual is not None else None,
                dt_source="accepted_trials" if actual is not None else "time_difference")


def radial_at(rows, grain):
    by_time = {}
    for row in rows:
        t = float(row["t_s"])
        if t not in grain:
            continue
        bins = by_time.setdefault(t, {})
        band = (float(row["r_R_low"]), float(row["r_R_high"]))
        require(band in BINS and band not in bins, "invalid or duplicate radial bin")
        bins[band] = row
    for t, total in grain.items():
        require(t in by_time and sorted(by_time[t]) == BINS, "incomplete radial coverage")
        for field in SOLID:
            summed = fsum(float(x[field]) for x in by_time[t].values())
            actual = float(total[field])
            # Rebinning must preserve quantities independently of the reaction tolerances.
            require(isfinite(summed) and isfinite(actual)
                    and abs(summed-actual) <= 1e-12 * abs(actual), f"bin closure {t} {field}")
    return by_time


def compare_rows(base, fine, fields, identifiers):
    for name in fields:
        a, b = base[name], fine[name]
        if a == "" or b == "":
            yield dict(**identifiers, variable=name, coarse=a, refined=b, difference=None,
                       status="undefined")
            continue
        x, y = float(a), float(b)
        require(isfinite(x) and isfinite(y), "nonfinite field")
        yield dict(**identifiers, variable=name, coarse=x, refined=y,
                   difference=y-x, status="both_zero" if x == y == 0 else "computed")


def event_window(first, second):
    """Ordering of observed time windows, without inferring substep event times."""
    eligible = {"bracketed", "sample_maximum"}
    if first["status"] not in eligible or second["status"] not in eligible:
        return "not_comparable"
    if first["status"] != second["status"]:
        return "not_comparable"
    a, b = (float(first[k]) for k in ("lower_s", "upper_s"))
    c, d = (float(second[k]) for k in ("lower_s", "upper_s"))
    require(0 <= a <= b and 0 <= c <= d, "invalid event window")
    return "later" if c > b else "earlier" if d < a else "overlap"
