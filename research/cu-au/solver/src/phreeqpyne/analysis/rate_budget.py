"""Independent surface and integrated kinetic ceiling reconstruction in physical units."""
from __future__ import annotations

from math import expm1, fsum, isfinite, log, pi
import sys

from ..particle.verification import require


def budget(moles, area, si, k, seconds):
    """Return k*A*dt, driving factor and integrated limit, with SI in log10 units."""
    require(all(map(isfinite, (moles, area, si, k, seconds))) and
            min(moles, area, k) >= 0 and seconds > 0, "invalid rate inputs")
    exposure = area*k*seconds
    require(isfinite(exposure), "nonfinite exposure")
    driving = -expm1(log(10.)*si) if si < 0 else 0.
    if not moles:
        return exposure, driving, 0.
    z = min(1., exposure*driving/(3.*moles))
    return exposure, driving, moles*z*(3.-3.*z+z*z)


def initial_areas(shells, allocation):
    """m² per shell. The comparison uses the same initial total in G2 and M2."""
    faces = [4*pi*(1e-6*float(s["outer_um"]))**2 for s in shells]
    if allocation == "shell_faces":
        return faces
    require(allocation in ("matched_total", "fixed_m4"), "unexpected allocation")
    amounts = [float(row["Hem_mol"]) for row in shells]
    require(fsum(amounts) > 0, "zero total reference")
    # G2 resolution trials retain the m4 area, not the sum on the refined mesh.
    total = faces[-1]*(1+4+9+16)/16 if allocation == "fixed_m4" else fsum(faces)
    return [total*n/fsum(amounts) for n in amounts]


def feedback_k(name, initial, before, logrow, k0):
    """Audit the M4 or M5 multiplier at one accepted step start, using physical mol."""
    require(name in ("M4", "M5") and k0 == 1.6e-7, "unknown feedback scenario")
    r0 = 1e-6*float(initial["outer_um"])
    m, m0 = float(before["Hem_mol"]), float(initial["Hem_mol"])
    require(all(map(isfinite, [r0, m, m0])) and r0 > 0 and m0 > 0 and m >= 0, "feedback inputs")
    require(logrow["zero_inventory"] is (m == 0.) and logrow["d_conv"] == 1.,
            "incorrect zero state or extra mechanism")
    eps = 64*sys.float_info.epsilon
    raw = m/m0
    f = min(raw, 1.)
    require(abs(logrow["M0_mol_per_particle"]-m0) <= eps*m0
            and abs(logrow["r_out0_m"]-r0) <= eps*r0
            and abs(logrow["f_raw"]-raw) <= eps*max(1., raw)
            and abs(logrow["f"]-f) <= eps, "incorrect feedback reference")
    # For f near 1, use an independent loss-of-radius formula. Validate the
    # recorded delta in units of r0 before checking the resistance at that
    # delta. Rounding a sub-ulp thickness must not change the audit's k.
    expected = (r0*(-expm1(log(f)/3.) if f else 1.)) if name == "M4" else 0.
    delta = logrow["delta_layer_m"]
    require(0 <= delta <= logrow["r_out0_m"] and abs(expected-delta) <= eps*r0
            and (name == "M4" or delta == 0.), "layer proxy mismatch")
    transport = 1e-15 * 1.  # D_layer (m²/s) times c_ref (mol/m³)
    attenuation = transport/(transport + k0*delta)
    if m:
        ph = float(before["pH"])
        require(isfinite(ph) and ph == logrow["pH"], "changed step-start pH")
        ph_factor = 10.**((5.-ph)/2) if name == "M5" else 1.
    else:
        require(logrow["pH"] is None, "kinetic pH without inventory")
        ph_factor = 1.
    k = k0*attenuation*ph_factor if m else 0.
    for key, ref in (("pH_factor", ph_factor), ("d_diff", attenuation), ("k_eff_mol_m2_s", k)):
        require(isfinite(ref) and abs(logrow[key]-ref) <= eps*ref, "rate factor mismatch "+key)
    return k


def series(shells, n, logs, targets_s, *, model, allocation, k0, feedback=None, factors=None):
    """Audit A0 or A1 on a uniform grid, optionally with the M4 or M5 feedback."""
    require(n > 0 and len(shells) == n*(len(logs)+1) and model in {"A0", "A1"}, "rate layout")
    first = shells[:n]
    areas = initial_areas(first, allocation)
    m0 = [float(x["Hem_mol"]) for x in first]
    require(min(m0) > 0, "undefined initial molar area")
    total = {key: [0.]*n for key in ("exposure", "permitted", "loss", "increase")}
    worst = dict(area_m2=0., cap_mol=0., excess_mol=0., start_mol=0.)
    stops = set(targets_s)
    out = []
    for step, entry in enumerate(logs):
        t, dt = entry["time_s"], entry["dt_s"]
        require(len(entry["shells"]) == n and entry["area_model"] == model, "unexpected rate law")
        if feedback:
            require(model == "A0" and allocation == "shell_faces" and entry["k0_mol_m2_s"] == k0
                    and not entry["local_conversion"]["enabled"] and entry["pH_ref"] == 5.
                    and entry["pH_exponent"] == (.5 if feedback == "M5" else 0.)
                    and entry["local_diffusion"] == dict(enabled=feedback == "M4",
                                                         D_layer_m2_s=1e-15, c_ref_mol_m3=1.),
                    "changed feedback configuration")
        for i, logrow in enumerate(entry["shells"]):
            before, after = shells[step*n+i], shells[(step+1)*n+i]
            require(int(before["shell"]) == int(after["shell"]) == logrow["shell_index"] == i and
                    float(before["t_s"]) == t and float(after["t_s"]) == t+dt, "invalid accepted interval")
            start, finish = float(before["Hem_mol"]), float(after["Hem_mol"])
            require(isfinite(finish) and finish >= 0, "invalid end inventory")
            if feedback:
                k = feedback_k(feedback, first[i], before, logrow, k0)
            else:
                k = k0 if start else 0.
                require(logrow["k_eff_mol_m2_s"] == k, "unsupported kinetics")
            area = areas[i]*(start/m0[i])**(2./3.)
            if model == "A0":
                area *= (float(before["capacity_kg"])/float(first[i]["capacity_kg"]))**(1./3.)
            if start:
                si = float(before["SI_Hem"])
                require(si == logrow["SI_Hematite"], "different initial saturation index")
                exposure, driving, cap = budget(start, area, si, k, dt)
            else:
                require(logrow["SI_Hematite"] is None, "kinetic SI without inventory")
                exposure, driving, cap = 0., 0., 0.
            require(abs(logrow["u"] - driving) <= 64*sys.float_info.epsilon, "driving force")
            change = start-finish
            if factors is not None:
                factors.append(dict(step=step+1, shell=i, start_s=t, dt_s=dt, start_mol=start,
                                    pH=logrow["pH"], layer_proxy_m=logrow["delta_layer_m"],
                                    d_diff=logrow["d_diff"], pH_factor=logrow["pH_factor"],
                                    k_eff_mol_m2_s=k, area_m2=area, driving=driving,
                                    permitted_mol=cap, net_loss_mol=change))
            errors = dict(area_m2=abs(area-logrow["area_proxy_m2"]),
                          cap_mol=abs(cap-logrow["permitted_mol_per_particle"]),
                          excess_mol=max(change-cap, 0.), start_mol=abs(start-logrow["M_mol_per_particle"]))
            for key, value in errors.items():
                limit = 64*sys.float_info.epsilon*(max(areas[i], area) if key == "area_m2" else max(m0[i], start))
                require(value <= limit, f"rate mismatch {key} {value} > {limit} at step {step} shell {i}")
                worst[key] = max(worst[key], value)
            for key, value in (("exposure", exposure), ("permitted", cap),
                               ("loss", max(change, 0.)), ("increase", max(-change, 0.))):
                total[key][i] += value
        end = t+dt
        if end not in stops:
            continue
        for i in range(n+1):
            indices = range(n) if i == n else [i]
            init = fsum(m0[j] for j in indices)
            area = fsum(areas[j] for j in indices)
            m = fsum(float(shells[(step+1)*n+j]["Hem_mol"]) for j in indices)
            row = dict(t_s=end, t_d=end/86400, shell="grain" if i == n else i, initial_mol=init,
                       initial_area_m2=area, initial_area_m2_per_mol=area/init,
                       current_mol=m, X_Hem=1.-m/init)
            for key, values in total.items():
                row[key+"_mol"] = fsum(values[j] for j in indices)
                row[key+"_over_initial"] = row[key+"_mol"]/init
            out.append(row)
        stops.remove(end)
    require(not stops, "missing budget stop")
    return out, worst
