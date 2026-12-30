"""Necessary Fe and S budgets for equal masses of Ccp and Bn on a one-grain basis."""
from __future__ import annotations

from math import fsum, isfinite

from ..particle.verification import require
from .competition import bound
from .particle import ratio


def _identity(value, other, *terms):
    scale = max(abs(x) for x in (value, other, *terms))
    require(all(isfinite(x) for x in (value, other, *terms))
            and abs(value - other) <= 1e-10*scale + 1e-26, "inconsistent molar balance")


def inventory(row, masses, floor):
    """The upper bound permits redistribution even of Fe and S in other solids."""
    for phase, n in (("Ccp", 1), ("Bn", 5), ("Cc", 2), ("Cu", 1)):
        _identity(float(row["Cu_in_"+phase+"_mol"]), n*float(row[phase+"_mol"]))
    result = bound(row, masses, floor)
    q = result["paired_Cu_mol"]
    _identity(float(row["Cu_solid_mol"]), fsum([q, float(row["Cu_in_Cc_mol"]), float(row["Cu_in_Cu_mol"])]))
    f = result["fraction_at_equal_mass"]
    amounts = []
    for e, coeff in (("Fe", .2+.8*f), ("S", .8+1.2*f)):
        stock = result[e+"_nonparent_solid_mol"]
        total = float(row[e+"_solid_mol"])
        _identity(total, stock + (float(row["Fe_in_Hem_mol"]) if e == "Fe" else 0.))
        result[e+"_mol_per_mol_Cu"] = coeff
        result[e+"_Cu_limit_mol"] = stock / coeff
        amounts.append(stock / coeff)
    threshold = max(floor/result[e+"_mol_per_mol_Cu"] for e in ("Fe", "S"))
    excess = q - min(amounts)
    result.update(Cu_limit_mol=min(amounts), Cu_excess_mol=excess, screen_Cu_mol=threshold)
    result["lower_capacity"] = ("unresolved" if abs(amounts[0]-amounts[1]) <= threshold else
                                "Fe" if amounts[0] < amounts[1] else "S")
    result["minimum_Cu_diversion"], status = ratio(max(0., excess), q, threshold)
    if status == "defined" and abs(excess) <= threshold:
        status = "unresolved_margin"
        result["minimum_Cu_diversion"] = None
    result["minimum_Cu_diversion_status"] = status
    return result


def contributions(initial, current, rim, masses, floor):
    """Tie-margin change = net supply of E minus its demand due to net paired Cu.

    Terms are mol E per grain. The Cu in Cc and native Cu is excluded from
    demand, though all S in Cc remains available to the hypothetical pair.
    """
    first, last = (inventory(s, masses, floor) for s in (initial, current))
    terms = ("from_Hem", "from_bulk_transport", "from_interior", "from_morph_water",
             "pore_change", "error")
    ledgers = {}
    for e in ("Cu", "Fe", "S"):
        ledger = {k: float(rim[f"{e}_{k}_mol"]) * (-1 if k == "pore_change" else 1) for k in terms}
        require(abs(ledger["error"]) <= 1e-12, "outer shell closure")
        parent = float(initial["Fe_in_Hem_mol"]) - float(current["Fe_in_Hem_mol"]) if e == "Fe" else 0.
        _identity(ledger["from_Hem"], parent)
        _identity(-ledger["pore_change"], float(current[e+"_aq_mol"])-float(initial[e+"_aq_mol"]))
        solid = float(current[e+"_solid_mol"])
        original = float(initial[e+"_solid_mol"])
        _identity(solid-original+parent, fsum(ledger.values()), original, solid, *ledger.values())
        ledgers[e] = ledger
    diverted = fsum(float(current["Cu_in_"+p+"_mol"])-float(initial["Cu_in_"+p+"_mol"])
                    for p in ("Cc", "Cu"))
    result = {}
    for e in ("Fe", "S"):
        k = last[e+"_mol_per_mol_Cu"]
        parts = {key: ledgers[e][key]-k*ledgers["Cu"][key] for key in terms}
        parts["other_Cu_hosts"] = k*diverted
        delta = last[e+"_margin_mol"]-first[e+"_margin_mol"]
        _identity(delta, fsum(parts.values()), float(initial[e+"_solid_mol"]),
                  float(current[e+"_solid_mol"]), *ledgers[e].values(), *ledgers["Cu"].values())
        result[e+"_margin_change_mol"] = delta
        result.update({e+"_contribution_"+key+"_mol": value for key, value in parts.items()})
        result[e+"_reconstruction_error_mol"] = fsum(parts.values())-delta
    return result
