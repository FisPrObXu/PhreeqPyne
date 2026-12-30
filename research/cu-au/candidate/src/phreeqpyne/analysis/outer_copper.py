"""Postprocess G1 and T2 copper exchange on a per-particle basis.

The contrast is inferred from the integrated flux. It is neither an independent
concentration observation nor an attribution of physical cause.
"""
from math import fsum, isfinite, pi, ulp

from ..particle.verification import require


def geometry(inner_um, radius_um, diffusivity, *, film_speed=None):
    """Return distance (m) and conductance (m³/s), with optional film speed k in m/s."""
    require(all(map(isfinite, (inner_um, radius_um, diffusivity)))
            and 0 <= inner_um < radius_um and diffusivity > 0, "invalid face geometry")
    a, b = inner_um*1e-6, radius_um*1e-6
    # Stable expression for b - 3/4 (b^4-a^4)/(b^3-a^3).
    length = (b-a)*(b*b+2*a*b+3*a*a)/(4*(a*a+a*b+b*b))
    require(isfinite(length) and length > 0, "invalid outer distance")
    if film_speed is None:
        return length, diffusivity*4*pi*b*b/length
    require(isfinite(film_speed) and film_speed > 0, "invalid transfer speed")
    return length, 4*pi*b*b/(length/diffusivity + 1/film_speed)


def residual(terms, limit, scale=0.):
    require(all(map(isfinite, terms)), "nonfinite exchange")
    error = fsum(terms)
    require(abs(error) <= limit*ulp(max(scale, *map(abs, terms))), "unbalanced Cu exchange")
    return error


def integrate(n, grain, outer, displacements, targets, *, film_speed=None):
    """Inputs are accepted whole-grain, outer-shell and water-displacement records."""
    require(len(grain) == len(outer) == len(displacements)+1 and n > 0, "incomplete trajectory")
    initial, *later = grain
    require(initial["step"] == 0 and initial["t_s"] == 0, "missing initial state")
    K, F, U, records, stops = [], [], [], [], set(targets)
    peak = 0.
    for i, row in enumerate(later, 1):
        p, left, rim = grain[i-1], outer[i-1], outer[i]
        dt, t = row["dt_s"], row["t_s"]
        water = displacements[i-1]
        require(i == row["step"] == rim["step"] == water["step"]
                and t == rim["t_s"] == water["t_s"] and left["t_s"] == p["t_s"]
                and left["shell"] == rim["shell"] == n-1
                and dt > 0 and t > p["t_s"] and isfinite(t) and p["t_s"]+dt == t,
                "unmatched outer interval")
        length, g = geometry(left["inner_um"], left["outer_um"], left["kernel_D_m2_s"],
                             film_speed=film_speed)
        flow = rim["Cu_inward_outer_mol_interval"]
        out = water["Cu_to_bulk_mol"]
        s, a = row["Cu_solid_mol"], row["Cu_pore_mol"]
        require(min(s, a, p["Cu_solid_mol"], p["Cu_pore_mol"]) >= 0, "negative Cu inventory")
        error = residual([s, -p["Cu_solid_mol"], a, -p["Cu_pore_mol"], out, -flow], 32+4*n)
        peak = max(peak, abs(error))
        K.append(g*dt)
        F.append(flow)
        U.append(out)
        if t in stops:
            weight, transfer = fsum(K), fsum(F)
            require(isfinite(weight) and weight > 0, "invalid integrated conductance")
            records.append(dict(shells=n, step=i, t_s=t, X_Hem=row["X_Hem"], R_um=row["R_um"],
                                last_distance_um=length*1e6, K_m3=weight, F_mol=transfer,
                                inferred_contrast_mol_m3=transfer/weight, U_mol=fsum(U),
                                Cu_solid_mol=s, solid_gain_mol=s-initial["Cu_solid_mol"],
                                pore_change_mol=a-initial["Cu_pore_mol"], max_step_residual_mol=peak))
            stops.remove(t)
    require(not stops, "target not accepted")
    return records


def difference(left, right):
    """Exact symmetric two-factor split of the change in net inward Cu transfer."""
    require(left["t_s"] == right["t_s"] and left["shells"] < right["shells"], "different observation")
    def delta(name):
        return right[name]-left[name]
    def mean(name):
        return (left[name]+right[name])/2
    flow = delta("F_mol")
    geometry_term = delta("K_m3")*mean("inferred_contrast_mol_m3")
    contrast_term = mean("K_m3")*delta("inferred_contrast_mol_m3")
    scale = max(abs(left["F_mol"]), abs(right["F_mol"]))
    split_error = residual([flow, -geometry_term, -contrast_term], 64, scale)
    gain = delta("solid_gain_mol")
    pore, expelled = delta("pore_change_mol"), delta("U_mol")
    budget_error = residual([gain, -flow, pore, expelled], 64, scale)
    return dict(coarse=left["shells"], fine=right["shells"], t_s=left["t_s"], delta_K_m3=delta("K_m3"),
                delta_F_mol=flow, conductance_term_mol=geometry_term, inferred_contrast_term_mol=contrast_term,
                delta_U_mol=expelled, delta_pore_change_mol=pore, delta_solid_gain_mol=gain,
                split_residual_mol=split_error, budget_residual_mol=budget_error)
