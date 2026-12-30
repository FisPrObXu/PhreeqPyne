"""Copper ranking and gold inventories in an accepted particle history (v7).

All exchanges are mol per grain per accepted interval, positive inward except
pore displacement, which is positive towards the bath. Never differentiate a
moving radial bin to locate precipitation.
"""
from __future__ import annotations

import math
from statistics import median

from ..particle.verification import require
from .face_residual import Balance, resolve_face_step
from .particle import ratio
from .partition import BINS, amount, project, same, weights


def gold(population, bath, precipitate, pore, bins):
    require(len(bins) == 4 and 0 < population < math.inf, "invalid grain basis")
    solid = math.fsum(map(amount, bins))
    total = math.fsum((amount(bath), amount(precipitate), population*amount(pore),
                       population*solid))
    a, sa = ratio(population*solid, total, 1e-16)
    b, sb = ratio(bins[-1], solid, 1e-16/population)
    return dict(population=population, bulk_aq_mol_vessel=bath, bulk_solid_mol_vessel=precipitate,
                pore_mol_grain=pore, solid_mol_grain=solid, total_mol_vessel=total,
                solid_pct=None if a is None else 100*a, solid_status=sa,
                rim_pct=None if b is None else 100*b, rim_status=sb,
                **{f"solid_{lo}_{hi}_mol_grain": x for (lo, hi), x in zip(BINS, bins)})


def step_balance(initial, final, sent, baseline, residual, inward):
    face = resolve_face_step(initial, final, sent, baseline, residual, inward)[-1]
    check = Balance()
    check.add(*face)
    displaced = math.fsum(sent)
    return dict(face_mol_grain=face[0], expected_face_mol_grain=face[1],
                regional_residual_mol_grain=face[2], abs_residual_mol_grain=face[3],
                arithmetic_mol_grain=face[4], outward_displaced_mol_grain=displaced,
                net_entry_mol_grain=face[1]-displaced, balance_source="regional_gate")


# Thermoddem V1.10 plus the two project acetate complexes. One Au per species.
GROUPS = {
    "chloride": ("m_AuCl", "m_AuCl2_minus", "m_AuCl3_2minus", "m_AuCl4_minus"),
    "sulfide": ("m_AuHS", "m_Au_HS_2minus"),
    "other": ("m_Au_plus", "m_Au_3plus", "m_AuOH", "m_Au_OH_2minus",
              "m_AuAcetate", "m_Au(Acetate)2-"),
}


def species_check(fluid, water, dissolved):
    require(0 < water < math.inf, "invalid kg of water")
    keys = [k for group in GROUPS.values() for k in group]
    known = {k: amount(fluid[k])*water for k in keys if fluid.get(k) not in (None, "")}
    missing = [k for k in keys if k not in known]
    total = math.fsum(known.values())
    closed = math.isclose(amount(dissolved), total, rel_tol=1e-12, abs_tol=0.)
    result = dict(water_kg=water, dissolved_mol=dissolved, sum_exported_mol=total,
                  unassigned_mol=dissolved-total, complete_species=not missing,
                  missing="|".join(missing),
                  speciation_status="incomplete" if missing else "closed" if closed else "mismatch")
    # A matching total alone cannot establish that missing species were zero.
    for label, group in GROUPS.items():
        result[label+"_mol"] = math.fsum(known[k] for k in group) if not missing and closed else None
    return result


def change(value, floor):
    require(math.isfinite(value) and 0 <= floor < math.inf, "invalid change")
    return ("zero" if value == 0 else "sub_floor" if abs(value) <= floor else
            "gain" if value > 0 else "loss")


def event_intervals(times, flags):
    require(len(times) == len(flags) and times and times[0] == 0
            and all(a < b for a, b in zip(times, times[1:])), "event time axis")
    k = next((i for i, x in enumerate(flags) if x), None)
    j = len(times)-1 if k is None else max(0, k-1)
    return j, k, times[j], None if k is None else times[k]


def classify(contrast, magnitudes, pairs, required):
    if contrast is None:
        return "missing_reference"
    if not contrast or any(abs(contrast) <= d for d in magnitudes) or any(
            v*contrast <= 0 for v in pairs):
        return "unresolved"
    if len(pairs) < required:
        return "incomplete"
    return "exceeds_tested_changes"


def summarize_steps(states, cap):
    dt = [g["dt_s"] for g in states[1:]]
    require(dt and min(dt) > 0 and max(dt) <= cap+math.ulp(states[-1]["t_s"]), "invalid step")
    return dict(accepted=len(dt), cap_s=cap, min_s=min(dt), median_s=median(dt),
                max_s=max(dt), at_cap=sum(x == cap for x in dt),
                final_s=states[-1]["t_s"])


def trace(name, frames, feed, population, cap):
    """Convert aligned material and fluid snapshots into keyed physical balances."""
    states, spatial = [], []
    floor = 1e-16/population
    previous = None
    cumulative, expelled, residuals = [], [], []
    for step, (grain, shells, balance) in enumerate(frames):
        require(grain["step"] == step and (step or grain["t_s"] == 0), "nonconsecutive step")
        m = len(shells)
        table = weights(shells, grain["R_um"])
        solid = [s["Au_mol"] for s in shells]
        pore = [s["Au_aq_mol"] for s in shells]
        bins, aq = project(solid, table), project(pore, table)
        budget = gold(population, grain["bath"], grain["precipitate"], math.fsum(pore), bins)
        for (lo, hi), x in zip(BINS, aq):
            budget[f"pore_{lo}_{hi}_mol_grain"] = x
        same(budget["solid_mol_grain"], grain["Au_mol"], "grain gold")
        same(math.fsum(s["Hem_mol"] for s in shells), grain["Hem_mol"], "grain hematite")
        for code in ("Cc", "Ccp", "Bn"):
            same(math.fsum(s[code+"_mol"] for s in shells), grain[code+"_mol"], "grain "+code)
        if not step:
            hem = grain["Hem_mol"]
            initial = budget["total_mol_vessel"]
            initial_particle = math.fsum(solid+pore)
        total = budget["total_mol_vessel"]
        fields = ("step", "t_s", "dt_s", "R_um", "porosity", "cumulative_S_release_mol_vessel",
                  "bulk_pH", "bulk_pe", "Hem_mol", "Ccp_mol", "Bn_mol", "Cc_mol", "Py_mol",
                  "Ccp_wt_pct", "Bn_wt_pct", "delta_Ccp_Bn_pp")
        state = dict(case=name, series=name[-1], basis="single" if name.startswith("one") else "representative",
                     shells=m, cap_s=cap, **{k: grain[k] for k in fields},
                     X_Hem=1-grain["Hem_mol"]/hem, feed_mol_vessel=feed,
                     initial_mol_vessel=initial, initialization_delta_mol_vessel=initial-feed,
                     drift_mol_vessel=total-initial, deviation_from_feed_mol_vessel=total-feed,
                     **budget)
        if step:
            before = states[-1]
            dt = grain["t_s"]-before["t_s"]
            require(dt > 0 and abs(dt-grain["dt_s"]) <= 4*math.ulp(grain["t_s"]), "dt alignment")
            ds = math.fsum(solid)-math.fsum(s["Au_mol"] for s in previous)
            dp = math.fsum(pore)-before["pore_mol_grain"]
            bath_delta = math.fsum((grain["bath"], grain["precipitate"],
                                    -before["bulk_aq_mol_vessel"], -before["bulk_solid_mol_vessel"]))
            state.update(solid_change_mol_grain=ds, pore_change_mol_grain=dp,
                         particle_change_mol_grain=math.fsum((ds, dp)),
                         bath_loss_mol_grain=-bath_delta/population, **balance)
            cumulative.append(balance["face_mol_grain"])
            expelled.append(balance["outward_displaced_mol_grain"])
            residuals.append(balance["regional_residual_mol_grain"])
            if balance["net_entry_mol_grain"] is not None:
                state["entry_screen_mol_grain"] = max(floor, balance["abs_residual_mol_grain"]
                                                       + balance["arithmetic_mol_grain"])
                state["net_entry_mol_s_grain"] = balance["net_entry_mol_grain"]/dt
            error = math.fsum((ds, dp, expelled[-1], -cumulative[-1]))
            scale = max(math.fsum(solid+pore), before["solid_mol_grain"]+before["pore_mol_grain"],
                        abs(expelled[-1]), abs(cumulative[-1]))
            require(abs(error) <= 256*math.ulp(scale), "inconsistent particle budget")
        state.update(cumulative_face_mol_grain=math.fsum(cumulative),
                     cumulative_displaced_mol_grain=math.fsum(expelled),
                     cumulative_inventory_change_mol_grain=math.fsum(solid+pore)-initial_particle,
                     cumulative_entry_mol_grain=(None if None in residuals else
                         math.fsum(cumulative)-math.fsum(expelled)-math.fsum(residuals)))
        for k, shell in enumerate(shells):
            delta = shell["Au_mol"]-previous[k]["Au_mol"] if step else None
            row = dict(case=name, step=step, t_s=grain["t_s"], X_Hem=state["X_Hem"],
                       cumulative_S_release_mol_vessel=state["cumulative_S_release_mol_vessel"],
                       **shell, delta_Au_mol=delta, sign=change(delta, floor) if step else "initial")
            spatial.append(row)
        previous = shells
        states.append(state)
    return states, spatial, summarize_steps(states, cap)


def landmarks(name, states, spatial, targets):
    times = [g["t_s"] for g in states]
    m, floor = states[0]["shells"], 1e-16/states[0]["population"]
    marks = []

    def event(label, flags, k=None, available=True, recross=False):
        lo, hi, start, end = event_intervals(times, flags)
        status = "not_reached" if hi is None else "bracketed" if hi else "initial"
        if not available:
            status, lo, hi, start, end = "unavailable", None, None, None, None
        row = dict(case=name, event=label, shell=k, status=status, lower_step=lo, upper_step=hi,
                   lower_s=start, upper_s=end,
                   recrossed=(not all(flags[hi:])) if recross and hi is not None else None)
        for side, i in (("lower", lo), ("upper", hi)):
            for field in ("X_Hem", "cumulative_S_release_mol_vessel", "delta_Ccp_Bn_pp",
                          "Ccp_mol", "Bn_mol", "solid_pct", "rim_pct", "solid_mol_grain",
                          "pore_mol_grain", "bulk_pH", "bulk_pe"):
                row[side+"_"+field] = states[i][field] if i is not None else None
        marks.append(row)

    for x in targets:
        event(f"Hem_{x:g}", [s["X_Hem"] >= x for s in states], recross=True)
    for key in ("particle_change_mol_grain","net_entry_mol_grain","solid_change_mol_grain"):
        for direction, sign in (("gain", 1), ("loss", -1)):
            amounts = [g.get(key) for g in states]
            flags = [v is not None and sign*v > (g["entry_screen_mol_grain"]
                     if key == "net_entry_mol_grain" else floor) for v,g in zip(amounts, states)]
            event(key+"_"+direction, flags, available=all(v is not None for v in amounts[1:]))
    for k in [None, *range(m)]:
        region = states if k is None else spatial[k::m]
        for code in ("Cc","Ccp","Bn"):
            event(code, [s[code+"_mol"] > floor for s in region], k)
        for sign in ("gain","loss"):
            if k is None:
                flags = [any(s["sign"] == sign for s in spatial[j:j+m]) for j in range(0,len(spatial),m)]
            else:
                flags = [s["sign"] == sign for s in region]
            event("material_Au_"+sign, flags, k)
    # The same 1e-12 pp zero guard as the particle event reader.
    previous, flags = None, []
    for g in states:
        d = g["delta_Ccp_Bn_pp"]
        sign = None if d is None or abs(d) <= 1e-12 else d > 0
        flags.append(sign is not None and previous is not None and sign != previous)
        if sign is not None:
            previous = sign
    event("Ccp_Bn_reversal", flags)
    return marks


CONTROLS = (("space", "m8t3600"), ("time", "m4t1800"), ("time", "m4t900"))
REF = "m4t3600"


def difference(x, y):
    return x-y if x is not None and y is not None else None


def sensitivity(values):
    ref = [values.get(model+REF+"B") for model in ("M1","M2")]
    contrast = difference(ref[1],ref[0])
    result = dict(reference_M1=ref[0], reference_M2=ref[1], M2_minus_M1=contrast)
    changes, pairs = {"space":[], "time":[]}, {"space":[], "time":[]}
    for axis, suffix in CONTROLS:
        pair = [values.get(model+suffix+"B") for model in ("M1","M2")]
        gap = difference(pair[1],pair[0])
        result[suffix+"_M2_minus_M1"] = gap
        if gap is not None:
            pairs[axis].append(gap)
        for i, (v, r) in enumerate(zip(pair,ref),1):
            d = difference(v,r)
            result[f"M{i}_"+suffix+"_minus_ref"] = d
            if d is not None:
                changes[axis].append(abs(d))
    for axis, n in (("space",1), ("time",2)):
        result[axis+"_max_abs"] = max(changes[axis], default=None)
        result[axis+"_status"] = classify(contrast, changes[axis], pairs[axis], n)
        result[axis+"_complete"] = len(pairs[axis]) == n and contrast is not None
    result["status"] = classify(contrast, changes["time"]+changes["space"], pairs["time"]+pairs["space"], 3)
    return result


def contrasts(states, events, metrics):
    comparisons = []
    for t in (3600, 345600, 777600):
        for key in metrics:
            values = {g["case"]:g[key] for g in states if g["t_s"] == t}
            comparisons.append(dict(t_s=t, metric=key, **sensitivity(values)))
    for name in dict.fromkeys(q["event"] for q in events if q["shell"] is None):
        rows = {q["case"]:q for q in events if q["event"] == name and q["shell"] is None and
                q["status"] in ("bracketed", "initial")}
        a, b = (rows.get(x+REF+"B") for x in ("M1","M2"))
        for side in ("lower_s","upper_s"):
            values = {case:v[side] for case,v in rows.items()}
            overlap = (max(a["lower_s"], b["lower_s"]) <= min(a["upper_s"], b["upper_s"])
                       if a and b else None)
            d = sensitivity(values)
            if overlap:
                d["status"] = "unresolved"
            comparisons.append(dict(t_s=None, metric=name+"_"+side, reference_overlap=overlap, **d))
    return comparisons
