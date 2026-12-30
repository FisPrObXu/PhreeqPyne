"""Compare physical shell inventories in exact, truncated observation windows."""
from __future__ import annotations

from copy import deepcopy
from math import isclose, fsum

from ..particle.verification import require
from . import resolution as res
from .particle import CODES, event_rows


def shared_identity(base, candidate, *, retry_plan=None):
    """Compare physics and code, leaving duration, mesh, cadence and config to each protocol."""
    varied = {"hours", "targets_s", "interval_s", "shells", "template_sha256", "sources"}
    for key in (base.keys() | candidate.keys()) - varied:
        require(key in base and key in candidate and base[key] == candidate[key], f"mismatch in {key}")
    require(base["solver"] == "v6_stepcons" and base["audit"] == base["nonlinear"] == "legacy"
            and base["rollback"] == "rm_cells_v1", "unexpected control branch")
    a, b = base["sources"], candidate["sources"]
    require(a.keys() == b.keys(), "source set changed")
    changed = [k for k in sorted(a) if a[k] != b[k]]
    allowed = {"particle/checkpoint/chemistry.py"}
    if retry_plan is not None:
        key = "particle/checkpoint/transaction.py"
        require(retry_plan["case"] in ("M5m4t3600B", "M3m4t3600B") and retry_plan["source"] == key
                and candidate["template_sha256"] == retry_plan["template_sha256"]
                and key in changed and a[key] == retry_plan["before"] and b[key] == retry_plan["after"],
                "unregistered retry handles change")
        allowed.add(key)
    require(set(changed) <= allowed, f"solver source changed {changed}")
    return {name: [a[name], b[name]] for name in changed}


def allocation_controls(base, candidate, axis, cap, protocol):
    """Validate G2 changes against the predeclared, fixed m4 exterior-area budget."""
    i, j = base["identity"], candidate["identity"]
    code = shared_identity(i, j)
    plan = protocol[axis]
    require(i["template_sha256"] == protocol["reference_sha256"] and i["hours"] == 216
            and i["series"] == "B" and i["shells"] == 4 and i["interval_s"] == 86400
            and j["interval_s"] == 120 and j["hours"] == plan["hours"]
            and j["shells"] == plan["shells"], "different study or storage schedule")
    cfg = deepcopy(base["config"])
    area = cfg["rate_control"]
    require(area["label"] == "G2" and area["area_model"] == "A1"
            and area["initial_area_allocation"] == "grain_by_moles" and area["area_roughness"] == 1.875
            and cfg["solver"]["max_iter"] == 100 and cfg["particle"]["n_shells"] == 4
            and cfg["numerics"]["overrides"]["solver_dt_max_s"] == 3600, "wrong control")
    end = j["hours"] * 3600
    expected = [s for s in i["targets_s"] if s <= end]
    if axis == "time":
        require(cap in plan["caps_s"] and j["shells"] == 4, "wrong time cap")
        cfg["numerics"]["overrides"]["solver_dt_max_s"] = cap
    elif axis == "space":
        require(cap == plan["cap_s"] and list(base["grain"])[1:3] == [3600, 7200],
                "invalid 2 h control")
        expected.append(end)
        cfg["particle"]["n_shells"] = j["shells"]
    else:
        raise ValueError(axis)
    require(cfg == candidate["config"], "unplanned configuration change")
    require(j["targets_s"] == expected and expected[-1] == end, "schedule changed")
    return code, res.common_times(base["grain"], candidate["grain"], expected)


def trial_window(grain, trials, cap, end):
    """Stop on the accepted trial at end, excluding retries for the following step."""
    included = []
    for row in trials:
        require(row["accepted"] in ("True", "False"), "invalid trial status")
        included.append(row)
        if row["accepted"] == "True" and int(row["step"]) == int(grain[end]["step"]):
            break
    records = [g for t, g in grain.items() if t <= end]
    dt = res.dt_statistics(records, cap, included)
    accepted = [v for v in included if v["accepted"] == "True"]
    rejected = [v for v in included if v["accepted"] == "False"]
    require(included[-1] == accepted[-1] and len(accepted) == int(grain[end]["step"]), "missing stop")
    return dict(**dt, accepted=len(accepted), rejected=len(rejected),
                max_relative_drift=max(abs(float(r["global_relative_drift"])) for r in accepted),
                trial_wall_s=fsum(float(r["wall_s"]) for r in included),
                rejected_wall_s=fsum(float(r["wall_s"]) for r in rejected))


def material_window(case, shell_rows, end):
    """Recompute events on the common prefix, including the local Bn maximum."""
    grain = case["grain"]
    n = case["identity"]["shells"]
    times = [t for t in grain if t <= end]
    require(times[0] == 0 and times[-1] == end, "missing exact stop")
    decoded = []
    for t in times:
        g = grain[t]
        data = {p+"_mol": float(g[p+"_mol"]) for p in CODES}
        decoded.append(dict(**data, t_s=t, X_Hem=float(g["X_Hem"]), R_um=float(g["R_um"]),
                            delta_Ccp_Bn_pp=float(g["delta_Ccp_Bn_pp"]) if g["delta_Ccp_Bn_pp"] else None))
    material = {}
    shells = []
    for row in shell_rows:
        t = float(row["t_s"])
        if t > end:
            break
        index, shell = divmod(len(shells), n)
        require(index < len(times) and (t, int(row["shell"])) == (times[index], shell),
                "missing or unordered material shell")
        shells.append(dict(Hem_mol=float(row["Hem_mol"]), phi=float(row["phi"])))
        material.setdefault(t, []).append(row)
        initial = float(material[0][shell]["Hem_mol"])
        require(initial > 0 and isclose(1-shells[-1]["Hem_mol"]/initial,
                float(row["X_Hem"]), abs_tol=1e-14, rel_tol=1e-12), "material loss fraction mismatch")
    require(len(shells) == len(times)*n, "incomplete shell prefix")
    events = event_rows(decoded, shells, n, case["meta"]["ratio_floor_mol"],
                        case["config"]["moving_boundary"]["porosity_min"])
    return material, events


def profile(case, material, bins, time):
    """Separate material shell conversion from inventory change in moving r/R intervals."""
    g = case["grain"][time]
    core, rim = material[time][0], material[time][-1]
    d = float(g["delta_Ccp_Bn_pp"]) if g["delta_Ccp_Bn_pp"] else None
    row = {key: g[key] for key in res.GRAIN}
    row.update(order=res.dominance(g, case["meta"]["ratio_floor_mol"]),
               small_difference=None if d is None else abs(d) < .1,
               shell_core_X=float(core["X_Hem"]), shell_rim_X=float(rim["X_Hem"]),
               shell_rim_minus_core_pp=100*(float(rim["X_Hem"])-float(core["X_Hem"])),
               shell_rim_inner_um=rim["inner_um"], shell_rim_Cu_mol=rim["Cu_solid_mol"])
    for label, band in zip(("core", "rim"), (res.BINS[0], res.BINS[-1]), strict=True):
        initial = float(bins[0][band]["Hem_mol"])
        require(initial > 0, "missing initial Hem in observation interval")
        row[label+"_bin_Hem_relative_loss"] = 1-float(bins[time][band]["Hem_mol"])/initial
        for element in ("Cu", "Fe", "S"):
            row[f"{label}_bin_{element}_mol"] = bins[time][band][element+"_solid_mol"]
    return row
