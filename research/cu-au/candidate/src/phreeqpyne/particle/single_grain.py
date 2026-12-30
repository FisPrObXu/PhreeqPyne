"""An explicit one-grain loading on the existing hematite vessel and RM basis.

Units refer to the entire sealed vessel. Liquid volume includes the initial pores.
The supplied density is a scenario value, independent of RM solution density.
"""
from __future__ import annotations

from copy import deepcopy
from math import fsum, isclose, isfinite

from .geometry import build_population, SizeClass
from .loading import build_ledger, formula_mass_kg_mol

SIEVE = "one_hematite_grain"
SCHEMA = "single_hematite_v1"
FIELDS = {"schema", "parent", "initial_radius_um", "liquid_volume_uL", "feed_mol",
          "initial_pH_guess", "source", "synthetic"}


def _number(value, name, *, positive=False):
    if type(value) not in (int, float) or not isfinite(value) or (positive and value <= 0):
        raise ValueError(f"invalid single-grain {name}")
    return float(value)


def _row(config, series, spec, hem_mol):
    formulas = config["formulas"]
    feeds = spec["feed_mol"]
    if not isinstance(feeds, dict) or set(feeds) != set(config["feed_columns"]) | {"KAuCl4"}:
        raise ValueError("specify every registered feed in mol, including zero amounts")
    for name, value in feeds.items():
        if _number(value, name) < 0:
            raise ValueError("negative feed "+name)
    volume = _number(spec["liquid_volume_uL"], "liquid_volume_uL", positive=True)*1e-3
    row = dict(series=series, name=SIEVE, nominal_total_mL=volume, background_mL=volume,
               Hem_mol=hem_mol, Au_mol=feeds["KAuCl4"])
    row.update({col: feeds[name] for name, col in config["feed_columns"].items()})
    # Recompute the source columns on the same anhydrous formula basis as loading.csv.
    for element, column in (("Na", "Na_mol"), ("Cl", "Cl_mol"), ("K", "K_mol"), ("P", "P_mol"),
                            ("Cu", "Cu_mol"), ("Au", "Au_mol"), ("S", "S_potential_mol"),
                            ("C", "C_feed_mol"), ("N", "N_feed_mol"), ("Fe", "Fe_from_Hem_mol"),
                            ("H", "H_excluding_solvent_and_hydration_mol"),
                            ("O", "O_excluding_solvent_and_hydration_mol")):
        row[column] = fsum(amt*formulas[name].get(element, 0)
                           for name, amt in {**feeds, "Hematite": hem_mol}.items())
    return {key: str(value) for key, value in row.items()}


def prepare(config, series, template):
    spec = template["single_grain"]
    particle, chem = template["particle"], template["chemistry"]
    if not isinstance(spec, dict) or set(spec) != FIELDS or spec["schema"] != SCHEMA:
        raise ValueError("invalid single_grain schema")
    if spec["parent"] != "Hematite" or particle["sieve"] != SIEVE:
        raise ValueError("explicit single grain supports only one hematite sphere")
    if template["series"] != [series] or series not in ("A", "B"):
        raise ValueError("use one output label for each explicit mixture")
    if not isinstance(spec["source"], str) or not spec["source"].strip() or spec["synthetic"] is not True:
        raise ValueError("single_grain requires an identified synthetic scenario")
    if (template.get("execution", {}).get("rollback") != "rm_cells_v1"
            or not template.get("initial_equilibrium", True)):
        raise ValueError("explicit loading requires local initialization and full RM rollback")
    radius = _number(spec["initial_radius_um"], "initial_radius_um", positive=True)
    tc = _number(chem["temperature_C"], "temperature_C")
    # These are the extreme nodes in the pinned Thermoddem LLNL parameter grid.
    # Interpolation availability is not a mineral stability or phase-state check.
    if not 0. <= tc <= 300.:
        raise ValueError("temperature_C outside the Thermoddem LLNL grid")
    pressure = _number(chem["pressure_bar"], "pressure_bar", positive=True)
    guess = _number(spec["initial_pH_guess"], "initial_pH_guess")
    phi = _number(particle["porosity"], "porosity", positive=True)
    density = _number(particle["density_kg_L"], "density_kg_L", positive=True)
    physical = config["physical_assumptions"]
    mw = formula_mass_kg_mol(config["formulas"]["Hematite"], config["atomic_g_mol"])
    rho = physical["hematite_density_kg_m3"]["value"]
    # Use the very same per-grain formula as the population constructor.
    unit = build_population(1., [SizeClass(SIEVE, 2*radius*1e-6, 1.)],
                            hematite_molar_mass_kg_mol=mw, hematite_density_kg_m3=rho,
                            water_density_kg_m3=1000*density, porosity=phi, n_shells=1)
    hem = unit.classes[0].hem_mol_per_particle
    row = _row(config, series, spec, hem)
    cfg = deepcopy(config)
    cfg["sieve_scenarios"][SIEVE] = {"classes": [dict(name=SIEVE, diameter_um=2*radius, weight=1.)]}
    cfg["one_grain_conditions"] = dict(temperature_C=tc, pressure_bar=pressure, initial_pH_guess=guess)
    ledger = build_ledger(cfg, row, density_kg_L=density, density_scenario="explicit",
                          sieve_scenario=SIEVE, taa_scenario=chem["taa_scenario"],
                          n_shells=particle["n_shells"], mesh_power=particle["mesh_power"],
                          porosity=phi, inaccessible_fraction=0.)
    if ledger.population.total_count != 1.:
        raise ValueError("expected exactly one physical grain")
    if template.get("release", {}).get("enabled") and ledger.row.feed_mol["thioacetamide"] == 0:
        raise ValueError("release requires a positive thioacetamide feed")
    return ledger


def check_conditions(model):
    """Check the accepted RM cells, including the bulk, without resetting them."""
    from .model.rm_chemistry import _raw_temperature_pressure
    for state in (model.bulk, *model.classes[0]["states"]):
        actual = dict(_raw_temperature_pressure(state.raw))
        for key, expected in (("-temp", model.temperature_C), ("-pressure", model.pressure_bar/1.01325)):
            if key not in actual or not isclose(actual[key], expected, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"unexpected accepted {key} for {state.domain}: {actual.get(key)}")


def provenance(model, spec):
    row = model.ledger.row
    return dict(**spec, physical_count=model.ledger.population.total_count,
                initial_Hem_mol=row.hem_mol, initial_solvent_kg=row.water_kg,
                initial_solute_kg=row.solute_mass_kg, total_elements_mol=row.elements_mol,
                temperature_C=model.temperature_C, pressure_bar=model.pressure_bar,
                initial_pH_after_charge=model.bulk.diagnostics["pH"],
                initialization_balance=deepcopy(model.p0_balance),
                scope="single liquid, imposed T and P, constant kinetic inputs, no vapor or host calibration")
