"""Threshold diagnostics for Lagrangian spherical shell means. No subcell interpolation."""
from __future__ import annotations

from math import fsum, isfinite
from ..particle.verification import require


def classify(faces, progress, target):
    require(0 < target <= 1 and len(faces) == len(progress)+1 and len(faces) >= 2
            and faces[0] == 0 and all(isfinite(r) and r > l for l, r in zip(faces, faces[1:])),
            "invalid shell grid or threshold")
    result = dict(pattern="missing", qualifying_count=None, rim_count=None, rim_thickness_um=None,
                  contact_um=None, deeper_mid_um=None, shallower_mid_um=None)
    if any(x is None for x in progress):
        return result
    require(all(isfinite(x) and x <= 1 for x in progress), "invalid net depletion")
    flags = [x >= target for x in progress]
    n = len(flags)
    i = n
    while i and flags[i-1]:
        i -= 1
    count = sum(flags)
    blocks = sum(x and (k == 0 or not flags[k-1]) for k, x in enumerate(flags))
    if not count:
        pattern = "none"
    elif count == n:
        pattern = "all"
    elif blocks > 1:
        pattern = "multiple"
    elif i == n:
        pattern = "buried"
    else:
        pattern = "exterior"
        result.update(contact_um=faces[i], deeper_mid_um=(faces[i-1]+faces[i])/2,
                      shallower_mid_um=(faces[i]+faces[i+1])/2)
    result.update(pattern=pattern, qualifying_count=count, rim_count=n-i,
                  rim_thickness_um=faces[-1]-faces[i])
    return result


def cu_centroid(faces, amounts, floor):
    require(len(amounts)+1 == len(faces) and faces[0] == 0 and len(amounts) > 0
            and all(isfinite(r) and r > l for l, r in zip(faces, faces[1:])), "invalid Cu grid")
    require(isfinite(floor) and floor >= 0 and all(isfinite(n) and n >= 0 for n in amounts),
            "invalid Cu inventories")
    total = fsum(amounts)
    if total <= floor:
        return None, "zero" if not total else "unresolved"
    # Cancel (b-a) from the 4th and 3rd power differences for thin shells.
    mean = fsum(n*.75*(a+b)*(a*a+b*b)/(a*a+a*b+b*b)
                for a, b, n in zip(faces[:-1], faces[1:], amounts, strict=True))/total
    return mean, "computed"


def profiles(grains, shells, n, floor, targets):
    require(n > 0 and len(grains) and len(grains)*n == len(shells), "incomplete trajectory")
    times, states = [], []
    bands = []
    for i, g in enumerate(grains):
        t = float(g["t_s"])
        group = shells[i*n:(i+1)*n]
        require((t == 0 if not i else t > times[-1]) and all(
            int(row["shell"]) == k and int(row["step"]) == i and float(row["t_s"]) == t
            for k, row in enumerate(group)), "misaligned shell data")
        faces = [0.]+[float(row["outer_um"]) for row in group]
        require(faces[-1] == float(g["R_um"]) and all(
            float(row["inner_um"]) == faces[k] for k, row in enumerate(group)), "shell gap")
        x = [float(z["X_Hem"]) if z["X_Hem"] not in (None, "") else None for z in group]
        for k, z in enumerate(group):
            initial = float(shells[k]["Hem_mol"])
            current = float(z["Hem_mol"])
            require(isfinite(initial) and isfinite(current) and initial >= 0 and current >= 0
                    and (x[k] == 1-current/initial if initial else x[k] is None), "inventory mismatch")
        cu, status = cu_centroid(faces, [float(z["Cu_solid_mol"]) for z in group], floor)
        for target in targets:
            bands.append(dict(step=i, t_s=t, t_d=t/86400., X_Hem=g["X_Hem"], R_um=faces[-1],
                              fraction=target, Cu_mean_radius_um=cu,
                              Cu_mean_r_R=cu/faces[-1] if cu is not None else None, Cu_status=status,
                              **classify(faces, x, target)))
        times.append(t)
        states.append(x)
    windows = []
    for k in range(n):
        for target in targets:
            first = next((i for i, values in enumerate(states) if values[k] is not None
                          and values[k] >= target), None)
            status = "undefined" if states[0][k] is None else "not_reached" if first is None else "bracketed"
            item = dict(shell=k, fraction=target, status=status,
                        recrossed=any(row[k] < target for row in states[first+1:]) if first is not None else None,
                        initial_inner_um=shells[k]["inner_um"], initial_outer_um=shells[k]["outer_um"])
            for prefix, idx in [("lower", max(0, first-1) if first is not None else len(times)-1),
                                ("upper", first)]:
                row = None if idx is None else shells[idx*n+k]
                for key in ("t_s", "inner_um", "outer_um", "X_Hem", "Cu_solid_mol",
                            "Cu_in_Ccp_mol", "Cu_in_Bn_mol", "Cu_in_Cc_mol", "Cu_in_Cu_mol", "pH", "pe"):
                    item[prefix+"_"+key] = row[key] if row else None
                for key in ("X_Hem", "cumulative_S_release_mol_vessel"):
                    item[prefix+"_grain_"+key] = grains[idx][key] if idx is not None else None
            windows.append(item)
    return bands, windows
