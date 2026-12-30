"""Net sources to the outer material shell from reference-water ledgers."""
from __future__ import annotations

import math

from ..particle.verification import require, table


class _Amount:
    """Compensated signed accumulation with bounded storage."""

    def __init__(self):
        self.total = self.error = 0.

    def add(self, amount):
        before = self.total
        self.total += amount
        self.error += math.fsum((before, amount, -self.total))

    def value(self):
        return self.total + self.error


def cumulative(folder, grains, shells, radial, count):
    """Outward redistribution from deeper shells is positive into this shell.

    Do not equate this shell with the common radial observation interval.
    All cumulative quantities are signed physical mol per grain.
    """
    require(count > 0 and len(shells) == len(grains)*count
            and len(radial) == 4*len(grains), "shell budget shape")
    ledger = iter(row for row in table(folder, "morph_ledger") if int(row["shell_index"]) == count-1)
    initial = shells[count-1]
    elements = ("Cu", "Fe", "S", "Au")
    sums = {e: [_Amount() for _ in range(3)] for e in elements}
    peak, results = 0., []
    for i, g in enumerate(grains):
        sh, annulus = shells[(i+1)*count-1], radial[4*i+3]
        require(sh["step"] == annulus["step"] == g["step"] == i
                and annulus["r_R_low"] == .75 and annulus["r_R_high"] == 1., "rim alignment")
        if i:
            event = next(ledger, None)
            require(event and int(event["step_index"]) == i
                    and float(event["time_s"]) == sh["t_s"], "unmatched pore transfer")
        row = {key: g[key] for key in ("step", "t_s", "t_h", "t_d", "X_Hem", "delta_Ccp_Bn_pp",
               "cumulative_S_release_mol_vessel", "bulk_pH", "bulk_pe")}
        for key in ("shell", "inner_um", "outer_um", "phi", "capacity_kg", "X_Hem", "pH", "pe",
                    "Cu_Fe_ratio_aqueous", "Cu_Fe_ratio_aqueous_status", "Cu_S_ratio_aqueous",
                    "Cu_S_ratio_aqueous_status", "Cu_in_Ccp_mol", "Cu_in_Bn_mol", "Cu_in_Cc_mol",
                    "Cu_in_Cu_mol", "Fe_aq_mol", "Cu_aq_mol", "S_aq_mol", "SI_Ccp", "SI_Bn"):
            row["rim_" + key] = sh[key]
        for e in elements:
            outer, inner, pore = sums[e]
            if i:
                outer.add(sh[f"{e}_inward_outer_mol_interval"])
                inner.add(-sh[f"{e}_inward_inner_mol_interval"])
                pore.add(-float(event[f"transfer_{e}_mol_per_particle"]))
            released = (initial["Fe_in_Hem_mol"] - sh["Fe_in_Hem_mol"]) if e == "Fe" else 0.
            stored = math.fsum([sh[e+"_solid_mol"], -initial[e+"_solid_mol"], released])
            liquid = sh[e+"_aq_mol"] - initial[e+"_aq_mol"]
            terms = [released, outer.value(), inner.value(), pore.value()]
            residual = math.fsum([stored, liquid, *[-x for x in terms]])
            require(abs(residual) <= 1e-12, f"rim {e} closure at {g['t_s']} s")
            peak = max(peak, abs(residual))
            row[e+"_outer_quarter_solid_mol"] = annulus[e+"_solid_mol"]
            row[e+"_rim_solid_mol"] = sh[e+"_solid_mol"]
            for key, value in zip(("from_Hem", "from_bulk_transport", "from_interior",
                                   "from_morph_water", "other_solid_change", "pore_change", "error"),
                                  terms + [stored, liquid, residual], strict=True):
                row[f"{e}_{key}_mol"] = value
        results.append(row)
    require(next(ledger, None) is None, "extra rim records")
    return results, peak


def progress_states(marks, profiles):
    selections = []
    for band in marks:
        if band["status"] != "bracketed":
            continue
        for side in ("lower", "upper"):
            point = profiles[band[side+"_step"]]
            require(point["t_s"] == band[side+"_s"], "unmatched progress interval")
            selections.append(dict(fraction=band["fraction"], edge=side, **point))
    return selections
