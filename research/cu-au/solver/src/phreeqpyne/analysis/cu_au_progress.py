"""Post hoc first-passage comparison using only accepted endpoint observations."""
from itertools import product
from math import isfinite

from .cu_au import CONTROLS, REF, sensitivity
from ..particle.verification import require


GRIDS = (REF, *(name for _, name in CONTROLS))
CASES = tuple(model + grid + "B" for grid in GRIDS for model in ("M1", "M2"))


def endpoints(values):
    """Evaluate the r1 rule on every consistent endpoint choice for eight histories.

    Each case supplies two observations at a first passage. One observation per
    case is shared across all comparisons within each choice. Counts describe
    sensitivity to the choice of endpoint, never independent samples.
    """
    require(set(values) == set(CASES), "expected four B pairs")
    for name in CASES:
        pair = values[name]
        require(len(pair) in (0, 2), "need both neighbors or a censored event")
        require(all(x is None or isfinite(x) for x in pair), "non-finite observation")
    if not all(values[n] for n in CASES):
        return dict(status="missing_event", choices=0)
    if any(None in values[n] for n in CASES):
        return dict(status="missing_measure", choices=0)
    records = [sensitivity(dict(zip(CASES, row, strict=True)))
               for row in product(*(values[n] for n in CASES))]
    count = len(records)
    result = {"choices": count}
    for key in ("time_status", "space_status", "status"):
        n = sum(q[key] == "exceeds_tested_changes" for q in records)
        require(n + sum(q[key] == "unresolved" for q in records) == count, "missing comparison")
        result[key] = ("exceeds_tested_changes" if n == count else
                       "unresolved" if n == 0 else "endpoint_dependent")
        result[key + "_exceeds_count"] = n
    for key in ("M2_minus_M1", *(label + "_M2_minus_M1" for _, label in CONTROLS),
                "time_max_abs", "space_max_abs"):
        all_values = [q[key] for q in records]
        result[key + "_min"] = min(all_values)
        result[key + "_max"] = max(all_values)
    return result
