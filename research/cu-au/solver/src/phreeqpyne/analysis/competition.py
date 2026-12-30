"""Stoichiometric feasibility of the Ccp/Bn mass ordering at fixed paired Cu.

All amounts are mol on a single physical basis (one grain or a subset).
The upper inventories allow every non-parent solid to reallocate its Fe
and S. No transfer from fluid, new Hem dissolution, equilibrium or kinetic
claim enters the bound. Other Cu hosts do not add Cu to the pair.
"""
from __future__ import annotations

from math import fsum, isfinite, isclose

from ..particle.verification import require


def paired_copper_bound(q_ccp, q_bn, fe, sulfur, mw_ccp, mw_bn, floor):
    """q_ccp, q_bn are mol Cu, not mol mineral. Formula masses in g/mol."""
    require(all(isfinite(x) and x >= 0 for x in (q_ccp, q_bn, fe, sulfur, floor))
            and all(isfinite(x) and x > 0 for x in (mw_ccp, mw_bn)), "invalid inventory")
    q = q_ccp + q_bn
    f_eq = mw_bn / (5*mw_ccp + mw_bn)
    result = dict(paired_Cu_mol=q, fraction_at_equal_mass=f_eq,
                  actual_Ccp_Cu_fraction=q_ccp/q if q > floor else None)
    for element, present, low, slope in (("Fe", fe, .2, .8), ("S", sulfur, .8, 1.2)):
        # At f = 0 the pair consists entirely of Bn. Ccp needs more Fe and S per Cu.
        need = (low + slope*f_eq) * q
        margin = present-need
        result.update({element+"_nonparent_solid_mol": present, element+"_tie_min_mol": need,
                       element+"_margin_mol": margin,
                       element+"_status": ("no_paired_copper" if q == 0 else
                                           "unresolved" if q <= floor or abs(margin) <= floor else
                                           "insufficient" if margin < 0 else "not_excluded")})
    return result


def formula_masses(grains):
    out = []
    for code in ("Ccp", "Bn"):
        samples = [float(x[code+"_g"])/float(x[code+"_mol"]) for x in grains
                   if float(x[code+"_mol"]) > 0.]
        if not samples:
            return None
        mass = fsum(samples)/len(samples)
        require(all(isclose(v, mass, rel_tol=1e-12) for v in samples), "varying formula mass")
        out.append(mass)
    return tuple(out)


def bound(row, masses, floor):
    fe = fsum(float(row[f"Fe_in_{p}_mol"]) for p in ("Ccp", "Bn", "Py", "Mag"))
    sulfur = fsum(float(row[f"S_in_{p}_mol"]) for p in ("Ccp", "Bn", "Py", "Cc"))
    return paired_copper_bound(float(row["Cu_in_Ccp_mol"]), float(row["Cu_in_Bn_mol"]),
                               fe, sulfur, *masses, floor)
