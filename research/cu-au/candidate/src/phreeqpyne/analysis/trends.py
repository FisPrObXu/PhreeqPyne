"""Prespecified day-4/9 contrasts; never tune from later endpoints."""
from __future__ import annotations

import csv
import math

from ..particle.runtime import RESOURCES
from .particle import CODES

CONTRASTS = (
    ("A4", "A9", "Hem"), ("A4", "A9", "Ccp"), ("B4", "B9", "Hem"),
    ("B4", "B9", "Ccp"), ("B4", "B9", "Bn"),
    ("B4", "A4", "Hem"), ("B4", "A4", "Ccp"), ("B9", "A9", "Hem"),
    ("B9", "A9", "Ccp"), ("B9", "A9", "Bn"),
)


def classify(obs, model, uncertainty=6., tiny=.1):
    if model is None:
        return "INSUFFICIENT_OBSERVATIONS"
    if not (math.isfinite(obs) and math.isfinite(model)):
        raise ValueError("nonfinite contrast")
    if obs * model > 0:
        if abs(obs) <= uncertainty or abs(model) < tiny:
            return "TREND_PARTIALLY_SUPPORTED"
        return "TREND_SUPPORTED"
    return "MECHANISM_UNRESOLVED" if abs(obs) <= uncertainty else "TREND_CONTRADICTED"


def evaluate(data):
    """data maps A and B to ordered grain records. Use exact accepted endpoints."""
    with (RESOURCES / "phases.csv").open(encoding="utf-8-sig", newline="") as stream:
        obs = {r["series"]+r["day"]: r for r in csv.DictReader(stream) if r["day"] in ("4", "9")}
    visits = {}
    for group, rows in data.items():
        for row in rows:
            day = float(row["t_s"]) / 86400
            if day in (4., 9.):
                key = group + str(int(day))
                if key in visits:
                    raise ValueError("duplicate endpoint")
                visits[key] = row
    points = []
    lookup = {}
    for label, observed in obs.items():
        for phase in CODES[:5]:
            key = phase + "_wt_pct"
            target = float(observed[key])
            model = visits.get(label, {}).get(key)
            model = None if model in (None, "") else float(model)
            lookup[label, phase] = model, target
            points.append(dict(endpoint=label, phase=phase, observed_pct=target, model_pct=model,
                               observed_status="unresolved_in_plot" if target == 0 else "read",
                               model_status="unavailable" if model is None else "zero" if model == 0 else "reported",
                               reading_pp=float(observed["reading_pp"]),
                               absolute_error_pp=None if model is None else abs(model-target)))
    trend = []
    for left, right, phase in CONTRASTS:
        a, u = lookup[left, phase]
        b, v = lookup[right, phase]
        diff = v - u
        estimate = b - a if a is not None and b is not None else None
        error = estimate - diff if estimate is not None else None
        band = sum(float(obs[item]["reading_pp"]) for item in (left, right))
        trend.append(dict(axis="time" if left[0] == right[0] else "group", phase=phase,
                          comparison=right+"-"+left, delta_obs_pp=diff, delta_model_pp=estimate,
                          delta_error_pp=error, absolute_error_pp=abs(error) if error is not None else None,
                          difference_uncertainty_pp=band, obs_direction_uncertain=abs(diff) <= band,
                          tiny_model_change=None if estimate is None else abs(estimate) < .1,
                          same_direction=None if estimate is None else estimate*diff > 0,
                          status=classify(diff, estimate, band)))
    return points, trend
