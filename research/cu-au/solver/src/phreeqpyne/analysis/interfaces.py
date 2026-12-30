"""Independent shell and reservoir ledger checks from physical amounts.

The legacy raw density divides a population amount by the area of one grain.
Only per-grain amounts are used here. The transport interval precedes the
morphology update, so its area is the area at the START of the interval.
"""
from __future__ import annotations

from itertools import islice
import math

from ..particle.verification import ELEMENTS, check_close, require, table

NON_MOLAR = ("charge_positive", "charge_negative", "water")


def density(amount, area, seconds):
    """Inward mol m^-2 s^-1 from mol per grain and m^2 per grain."""
    require(all(math.isfinite(x) for x in (amount, area, seconds))
            and seconds > 0 and area >= 0, "invalid face units")
    if area == 0:
        require(amount == 0, "nonzero transfer through zero area")
        return 0.
    return amount / (area * seconds)


def exchange(folder, states, trajectory, count, bulk, releases):
    """Return one row per physical face, including the shared internal faces."""
    m = len(states[0].shells)
    require(math.isfinite(count) and count > 0 and m > 0, "invalid population")
    require(len(trajectory) == m * len(states) and len(states) == len(bulk) == len(releases),
            "incomplete exchange input")
    flux, morph = table(folder, "face_fluxes"), table(folder, "morph_ledger")
    gates = table(folder, "step_conservation_v6")
    output = []
    peak = boundary = max_ratio = 0.
    worst = None
    for i, (prev, state) in enumerate(zip(states, states[1:]), 1):
        dt = state.time_s - prev.time_s
        require(dt > 0, "non-increasing accepted time")
        start, end = prev.faces_um, state.faces_um
        transfers = list(islice(morph, m))
        require(len(transfers) == m and all(int(r["shell_index"]) == k and int(r["step_index"]) == i
                for k, r in enumerate(transfers)), "morphology sequence")
        group = list(islice(gates, len(ELEMENTS)))
        limits = {r["element"]: 1e-6 * float(r["baseline_mol_vessel"]) + 1e-16 for r in group}
        require(limits.keys() == set(ELEMENTS) and all(int(r["step_index"]) == i for r in group),
                "gate order")
        inward = []
        for j in range(m + 1):
            area = 4 * math.pi * (start[j]*1e-6)**2
            after = 4 * math.pi * (end[j]*1e-6)**2
            row = dict(step=i, t_s=state.time_s, dt_s=dt, face=j, start_radius_um=start[j],
                       end_radius_um=end[j], area_transport_m2=area, area_after_m2=after)
            amounts = {}
            for rec in islice(flux, len(ELEMENTS) + len(NON_MOLAR)):
                ch = rec["channel"]
                require(int(rec["face_index"]) == j and int(rec["step_index"]) == i
                        and float(rec["time_s"]) == state.time_s and ch not in amounts
                        and rec["sign_convention"] == "inward_positive_toward_particle_centre",
                        "face sequence or sign")
                check_close(dt, float(rec["dt_s"]), "interval", atol=math.ulp(state.time_s))
                check_close(after, float(rec["face_area_m2"]), "post-morph area")
                amount = float(rec["inward_mol_per_particle_interval"])
                check_close(count*amount, float(rec["inward_mol_population_interval"]), "population")
                require(j or amount == 0., "centre flux")
                amounts[ch] = amount
                if ch in ELEMENTS:
                    row[ch+"_inward_mol"] = amount
                    row[ch+"_inward_mol_m2_s"] = density(amount, area, dt)
            require(amounts.keys() == set(ELEMENTS + NON_MOLAR), "missing face channel")
            inward.append(amounts)
            output.append(row)
        for e in ELEMENTS:
            moved = [float(a[f"transfer_{e}_mol_per_particle"]) for a in transfers]
            # Recompute the difference of the two physical inventories, including
            # exchange with bulk by pore-water displacement. The same face is
            # subtracted on the next shell. Allow rounding in a sum of m doubles.
            before = [float(trajectory[(i-1)*m+k][f"total_{e}_mol"]) for k in range(m)]
            current = [float(trajectory[i*m+k][f"total_{e}_mol"]) for k in range(m)]
            scale = max(map(abs, before + current + moved + [a[e] for a in inward]))
            for k in range(m):
                defect = math.fsum([current[k], -before[k], moved[k], inward[k][e], -inward[k+1][e]])
                require(abs(defect) <= (32 + 4*m)*math.ulp(scale),
                        f"unbalanced face {i}/{k}/{e}: {defect:.4g} mol")
                peak = max(peak, abs(defect))
            # This end-to-end physical residual includes source addition and
            # morphology. Keep it distinct from the pre-morph v6 solver gate.
            key = f"source_net_{e}_mol"
            residual = math.fsum([float(bulk[i][f"total_{e}_mol"]), -float(bulk[i-1][f"total_{e}_mol"]),
                                  -float(releases[i].get(key, 0)), float(releases[i-1].get(key, 0)),
                                  -count*math.fsum(moved), count*inward[-1][e]])
            require(math.isfinite(residual), "nonfinite boundary")
            ratio = abs(residual) / limits[e]
            if ratio > max_ratio:
                max_ratio, worst = ratio, dict(step=i, element=e, mol=residual)
            boundary = max(boundary, abs(residual))
    require(all(next(reader, None) is None for reader in (flux, morph, gates)), "trailing balance rows")
    return output, dict(shared_face_rows=len(output), worst_local_roundoff_mol=peak,
                        max_end_to_end_abs_mol_vessel=boundary, max_end_to_end_ratio=max_ratio,
                        worst_by_ratio=worst, end_to_end_status="NUMERICAL_PASS" if max_ratio <= 1 else "NUMERICAL_FAIL",
                        definition="bulk change - sources - population morphology outflow + inward rim amount",
                        units="per grain. Positive toward centre. Normalize by pre-morph face area and accepted duration.",
                        raw_column_excluded="inward_flux_mol_per_m2_per_s uses population over one post-step face")
