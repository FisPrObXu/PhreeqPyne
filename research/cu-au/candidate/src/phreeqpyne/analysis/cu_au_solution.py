"""Audit a saved engine solution separately from its material advection state."""
from __future__ import annotations

import math
import sys

from ..particle.verification import require


def solution_gold(raw):
    """Extract total Au and water in the solution only, per reference capacity."""
    lines = [v.split() for v in raw.splitlines() if v.strip()]
    require(lines and lines[0][0] == "SOLUTION_RAW", "missing solution")
    totals = {}
    water = None
    section = None
    found = False
    for cols in lines[1:]:
        key = cols[0]
        if key.endswith("_RAW") or key == "END":
            break
        if key.startswith("-"):
            section = key
            if key == "-mass_water":
                require(water is None and len(cols) == 2, "water field")
                water = float(cols[1])
            elif key == "-totals":
                require(not found, "multiple solution totals")
                found = True
        elif section == "-totals" and key.split("(")[0] == "Au":
            require(key not in totals and len(cols) == 2, "duplicate gold total")
            totals[key] = float(cols[1])
    require(found and water is not None and 0 < water < math.inf and
            all(0 <= v < math.inf for v in totals.values()), "invalid aqueous dump")
    require("Au" not in totals or len(totals) == 1, "ambiguous gold basis")
    return math.fsum(totals.values()), water


def reconcile_gold(row, raw, floor):
    amount, kg = solution_gold(raw)
    cap, c = row["capacity_kg"], row["sum_mol_kgw"]
    gold, water = row["Au_aq_mol"], row["water_kg"]
    a, w = amount*cap, kg*cap
    require(all(0 < x < math.inf for x in (cap, water, floor)) and
            all(0 <= x < math.inf for x in (c, gold)), "invalid diagnostic")
    dump, saved, hydration = c*w-a, a-gold, c*(water-w)
    physical = c*water-gold
    scale = 256*sys.float_info.epsilon*math.fsum((c*w, c*water, a, gold))
    require(abs(math.fsum((dump, saved, hydration, -physical))) <= scale, "closure decomposition")
    data = dict(raw_water_kg=w, raw_Au_mol=a, raw_species_error_mol=dump,
                raw_minus_inventory_mol=saved, water_basis_effect_mol=hydration,
                physical_error_mol=physical, reporting_floor_mol=floor,
                raw_closed=math.isclose(a,c*w,rel_tol=1e-12,abs_tol=0.))
    valid = row["molality_closed"] and gold > floor and c > 0
    data["fraction_status"] = ("below_floor" if gold <= floor else
                               "molality_mismatch" if not valid else "concentration_basis")
    for name in ("chloride", "sulfide", "other"):
        data[name+"_molality_pct"] = 100*row[name+"_mol_kgw"]/c if valid else None
    return data
