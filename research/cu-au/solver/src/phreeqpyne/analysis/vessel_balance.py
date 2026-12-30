"""Separate replay of the regional, solvent, charge and elemental ledgers for closed M cases."""
from __future__ import annotations

import csv
from itertools import islice
import json
import math
import sys

from ..particle.verification import ELEMENTS, require, table, verify_manifest

SOURCE = {"S": 1, "N": 1, "Acetate": 1, "H": 2, "O": -2}
WATER_KG_MOL = 0.018015  # resources/loading.json, (2*1.008 + 15.999) g/mol
TAA = {"C": 2, "H": 5, "N": 1, "S": 1}


def number(row, key):
    value = float(row[key])
    require(math.isfinite(value), f"nonfinite {key}")
    return value


def reconcile(x, y, scale, name, step=0):
    limit = (256 + 2*step)*sys.float_info.epsilon*scale
    require(math.isfinite(scale) and abs(x-y) <= limit, f"{name} mismatch {x} vs {y} (scale {scale})")


def complete_atoms(inventory, remaining):
    require(math.isfinite(remaining) and remaining >= 0 and set(inventory) == set(ELEMENTS)
            and all(math.isfinite(x) and x >= 0 for x in inventory.values()), "invalid inventory")
    result = inventory.copy()
    ac = result.pop("Acetate")
    result["C"] = 2*ac
    result["H"] += 3*ac
    result["O"] += 2*ac
    for element, factor in TAA.items():
        result[element] += remaining*factor
    return result


def release(row, step):
    initial = number(row, "taa_nominal_total_mol")
    remaining = number(row, "taa_remaining_mol")
    released = number(row, "taa_total_released_mol")
    require(number(row, "taa_initial_released_mol") == 0 and 0 <= released <= initial and remaining >= 0,
            "requires closed dynamic release")
    reconcile(released+remaining, initial, initial, "remaining TAA", step)
    for element, factor in SOURCE.items():
        expected = released*factor
        reconcile(number(row, "source_net_"+element+"_mol"), expected, abs(expected), element, step)
    water = -2*WATER_KG_MOL*released
    reconcile(number(row, "source_net_water_kg"), water, abs(water), "hydrolysis water", step)
    return initial, remaining, water, number(row, "chemical_water_change_kg")


def region_gate(gate, regions, weights):
    """Recombine signed errors, including cancellation, in the original spatial order."""
    require(len(regions) == len(weights) and len(weights) > 1, "missing region")
    baseline = residual = 0.
    local_failures = 0
    for index, (row, weight) in enumerate(zip(regions, weights)):
        require(row["element"] == gate["element"] and int(row["region_index"]) == index
                and number(row, "weight") == weight and number(row, "inert_baseline_mol") == 0
                and row["informational_only"] == row["finite"] == "True", "invalid region")
        r = number(row, "residual_mol")
        b = number(row, "baseline_mol")
        require(b >= 0 and weight > 0, "negative pre-inventory or population")
        baseline += b*weight
        residual += r*weight
        local_failures += int(abs(r) > 1e-6*b+1e-16)
    limit = 1e-6*baseline+1e-16
    require(number(gate, "rtol") == 1e-6 and number(gate, "atol_mol") == 1e-16
            and number(gate, "baseline_mol_vessel") == baseline
            and number(gate, "residual_mol_vessel") == residual
            and abs(residual) <= limit and gate["passed"] == "True", "vessel gate")
    return abs(residual)/limit, local_failures


def charge_check(row, prefix):
    plus, minus = (number(row, f"{prefix}_charge_{side}_per_particle") for side in ("positive", "negative"))
    name = "" if prefix == "step" else "morph_"
    net = number(row, name+"charge_net_eq_per_particle")
    split = number(row, name+"max_split_charge_eq_per_particle")
    require(net == plus-minus and split == max(abs(plus), abs(minus))
            and max(abs(net), split) <= 1e-12, "split or net charge")
    return abs(net), split


def _entries(iterator, n, step, t):
    rows = list(islice(iterator, n))
    require(len(rows) == n and all(int(q["step_index"]) == step and number(q, "time_s") == t
                                   for q in rows), f"missing or misaligned rows at step {step}")
    return rows


def _chemical_state(rows, weights):
    for k, row in enumerate(rows):
        require(int(row["shell_index"]) == k-1 and
                row["basis"] == ("per_particle" if k else "per_vessel")
                and number(row, "population_count") == weights[1]
                and number(row, "water_kg") > 0, "wrong inventory basis")
    amounts = {}
    for e in ELEMENTS:
        values = []
        for row, w in zip(rows, weights):
            aq, mineral, total = (number(row, f"{key}_{e}_mol") for key in ("aq", "solid", "total"))
            require(min(aq, mineral) >= 0, f"negative {e}")
            reconcile(aq+mineral, total, total, e)
            values.append(w*total)
        amounts[e] = math.fsum(values)
    water = math.fsum(w*number(row, "water_kg") for w, row in zip(weights, rows))
    return amounts, water


def replay(folder, excursions=None):
    csv.field_size_limit(1 << 28)
    files = verify_manifest(folder)
    doc = json.loads((folder/"summary.json").read_bytes())
    names = ("bulk_trajectory", "particle_trajectory", "fluid_state", "release_ledger", "step_log",
             "closure_per_particle", "step_conservation_v6", "step_conservation_regions_v6",
             "cumulative_global_audit_v6")
    require(all(name+".csv" in files for name in names), "incomplete evidence")
    data = {name: table(folder, name) for name in names}
    n = doc["accepted_steps"]
    m = doc["model_parameters"]["n_shells"]
    count = float(doc["geometry"]["count"])
    require(count > 0 and n > 0 and m >= 1 and doc["all_original_controls_passed"], "not accepted")
    weights = [1.] + [count]*m
    peak = {}
    region_exceedances = 0
    transitions = []
    last_t = -1.

    def measure(key, value):
        peak[key] = max(abs(value), peak.get(key, 0.))

    for i in range(n+1):
        bath = next(data["bulk_trajectory"], None)
        require(bath and int(bath["step_index"]) == i, "missing bath")
        t = number(bath, "time_s")
        require(t > last_t and (i or t == 0), "non-monotone time")
        last_t = t

        def take(name, size=1):
            return _entries(data[name], size, i, t)

        shells = take("particle_trajectory", m)
        inventory, water = _chemical_state([bath, *shells], weights)
        declared, remaining, hydro, reaction = release(take("release_ledger")[0], i)
        atoms = complete_atoms(inventory, remaining)
        for k, fluid in enumerate(take("fluid_state", m+1)):
            require(int(fluid["shell_index"]) == k-1 and number(fluid, "pe") == -number(fluid, "log_a_e_minus"),
                    "redox diagnostic")
            number(fluid, "pH")
        if i == 0:
            initial, nominal, water0, hydro0, reaction0 = atoms, declared, water, hydro, reaction
            continue
        require(declared == nominal, "changed reservoir")
        log = take("step_log")[0]
        require(log["h_o_passed"] == log["audit_passed"] == "True"
                and 0 <= number(log, "h_o_max_ratio_to_limit") <= 1., "H/O or transport")
        measure("H_O_gate_ratio", number(log, "h_o_max_ratio_to_limit"))
        closure = take("closure_per_particle")[0]
        require(number(closure, "limit_per_particle") == 1e-12, "wrong closure tolerance")
        for prefix in ("step", "morph"):
            net, split = charge_check(closure, prefix)
            measure("charge_eq_per_particle", net)
            measure("split_charge_eq_per_particle", split)
            for e in ELEMENTS:
                value = number(closure, f"{prefix}_{e}_per_particle")
                require(abs(value) <= 1e-12, f"particle {e}")
                measure("component_mol_per_particle", value)
            wr = number(closure, prefix+"_water_per_particle")
            require(abs(wr) <= 1e-12, "water closure")
            measure("water_kg_per_particle", wr)
        raw = number(closure, "water_raw_change_kg_per_particle")
        chemical = number(closure, "chemical_water_change_step_kg_vessel")/count
        require(raw-chemical == number(closure, "water_kg_per_particle"), "solvent step")
        water_defect = math.fsum([water, -water0, hydro0, -hydro, reaction0, -reaction])
        reconcile(water_defect, 0., max(water, water0), "physical solvent mass", i)
        measure("solvent_drift_kg_vessel", water_defect)
        signed = {e: amount-initial[e] for e, amount in atoms.items()}
        for e, delta in signed.items():
            measure(e+"_drift_mol_vessel", delta)
        seen = set()
        for gate in take("step_conservation_v6", len(ELEMENTS)):
            e = gate["element"]
            require(e in inventory and e not in seen, "duplicate component")
            seen.add(e)
            regions = take("step_conservation_regions_v6", m+1)
            ratio, exceed = region_gate(gate, regions, weights)
            measure("step_ratio", ratio)
            region_exceedances += exceed
            if exceed and excursions is not None:
                absolute = math.fsum(w*abs(number(row, "residual_mol"))
                                     for row, w in zip(regions, weights))
                for row, w in zip(regions, weights):
                    err, base = number(row, "residual_mol"), number(row, "baseline_mol")
                    local = abs(err)/(1.e-6*base+1.e-16)
                    if local > 1.:
                        excursions.append(dict(step=i, time_s=t, day=t/86400, element=e,
                            region=row["region"], weight=w, local_mol=err, local_baseline_mol=base,
                            local_ratio=local, weighted_error_mol=w*err, sum_abs_mol=absolute,
                            net_mol=number(gate, "residual_mol_vessel"), step_ratio=ratio,
                            vessel_limit_mol=number(gate, "limit_mol_vessel")))
        seen = set()
        for cumulative in take("cumulative_global_audit_v6", len(ELEMENTS)):
            e = cumulative["element"]
            require(e in inventory and e not in seen, "cumulative elements")
            seen.add(e)
            recorded = number(cumulative, "inventory_after_step_mol")
            reconcile(inventory[e], recorded, recorded, "vessel "+e)
        transitions.append(dict(t_s=t, t_d=t/86400, water_kg=water, hydrolysis_water_kg=hydro-hydro0,
                                chemistry_water_kg=reaction-reaction0, solvent_drift_kg=water_defect,
                                charge_eq_per_particle=number(closure, "charge_net_eq_per_particle"),
                                **{e+"_drift_mol": d for e, d in signed.items()}))
    require(all(next(it, None) is None for it in data.values()), "trailing data")
    return dict(steps=n, shells=m, end_s=t, regional_rows=n*(m+1)*len(ELEMENTS),
                regional_diagnostic_exceedances=region_exceedances,
                initial_mol_vessel=initial, final_drift_mol_vessel=signed, peak_abs=peak), transitions
