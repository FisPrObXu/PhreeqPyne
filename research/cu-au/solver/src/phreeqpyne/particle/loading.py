"""Closed one-vessel experiment loading ledger for the 0909 manuscript.

The ledger starts from the extracted feeding table (nominal mol per batch) and
converts recipe mol/L to mol/kg water only through an explicit solution density
scenario. It allocates every element to solvent, dissolved feed species or
initial Hematite, splits Hematite across size classes and shells using the
geometry module, and reserves inaccessible solid separately. It performs no
calibration and rejects configurations that enable experimental fitting.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path

from .geometry import Population, SizeClass, build_population

ROOT = Path(__file__).resolve().parents[3]


def _load_config(path: Path) -> dict:
    cfg = json.loads(path.read_bytes())
    if cfg.get("experimental_fit_allowed") is not False:
        raise ValueError("experimental_fit_allowed must be false for the uncalibrated model")
    return cfg


def formula_mass_kg_mol(formula: dict[str, float], atomic_g_mol: dict[str, float]) -> float:
    return fsum(n * atomic_g_mol[e] for e, n in formula.items()) * 1e-3


@dataclass(frozen=True)
class LoadingRow:
    series: str
    volume_name: str
    source: dict[str, str]
    nominal_total_mL: float
    background_mL: float
    hem_mol: float
    feed_mol: dict[str, float]
    gold_mol: float
    dissolved_species_mass_kg: float
    solute_mass_kg: float
    water_kg: float
    solution_volume_m3: float
    water_density_kg_m3: float
    elements_mol: dict[str, float]
    hem_element_mol: dict[str, float]
    aqueous_element_mol: dict[str, float]


@dataclass(frozen=True)
class VesselLedger:
    row: LoadingRow
    config: dict
    density_kg_L: float
    density_scenario: str
    population: Population
    sieve_scenario: str
    bulk_water_kg: float
    pore_water_kg: float
    total_water_kg: float
    bulk_solution_volume_m3: float
    pore_solution_volume_m3: float
    aqueous_mol_by_class: tuple[dict, ...]
    hem_accessible_per_class_mol: tuple[float, ...]
    hem_inaccessible_per_class_mol: tuple[float, ...]
    outer_shell_hem_accessible_mol: float
    outer_shell_hem_inaccessible_mol: float
    external_taa_fraction: float

    @property
    def total_hem_mol(self) -> float:
        return self.row.hem_mol

    @property
    def accessible_hem_mol(self) -> float:
        return fsum(self.hem_accessible_per_class_mol)

    @property
    def inaccessible_hem_mol(self) -> float:
        return fsum(self.hem_inaccessible_per_class_mol)

    def summary(self) -> dict:
        pop = self.population
        return {
            "series": self.row.series,
            "volume_name": self.row.volume_name,
            "nominal_total_mL": self.row.nominal_total_mL,
            "density_kg_L": self.density_kg_L,
            "density_scenario": self.density_scenario,
            "sieve_scenario": self.sieve_scenario,
            "solute_mass_kg": self.row.solute_mass_kg,
            "water_kg": self.row.water_kg,
            "water_density_kg_m3": self.row.water_density_kg_m3,
            "total_hem_mol": self.total_hem_mol,
            "accessible_hem_mol": self.accessible_hem_mol,
            "inaccessible_hem_mol": self.inaccessible_hem_mol,
            "hem_mass_mg": self.total_hem_mol * formula_mass_kg_mol(
                self.config["formulas"]["Hematite"], self.config["atomic_g_mol"]) * 1e6,
            "particle_count_total": pop.total_count,
            "solid_volume_m3": pop.total_solid_volume_m3,
            "particle_volume_m3": pop.total_particle_volume_m3,
            "pore_volume_m3": pop.total_pore_volume_m3,
            "pore_water_kg": self.pore_water_kg,
            "bulk_water_kg": self.bulk_water_kg,
            "total_water_kg": self.total_water_kg,
            "pore_solution_volume_m3": self.pore_solution_volume_m3,
            "bulk_solution_volume_m3": self.bulk_solution_volume_m3,
            "external_area_m2": pop.total_external_area_m2,
            "outer_shell_hem_accessible_mol": self.outer_shell_hem_accessible_mol,
            "outer_shell_hem_inaccessible_mol": self.outer_shell_hem_inaccessible_mol,
            "taa_initial_release_fraction": self.external_taa_fraction,
            "experimental_fit_allowed": False,
            "element_total_mol": dict(self.row.elements_mol),
        }


def read_loading(config: dict) -> list[dict[str, str]]:
    path = ROOT / config["source_loading_csv"]
    if path.name != "loading.csv":
        raise ValueError("unexpected loading input")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 4:
        raise ValueError("expected A/B x two volume loading rows")
    return rows


def prepare_loading_row(row: dict[str, str], config: dict, density_kg_L: float) -> LoadingRow:
    if not (isfinite(density_kg_L) and density_kg_L > 0):
        raise ValueError("density must be finite and positive")
    atomic = config["atomic_g_mol"]
    formulas = config["formulas"]
    total_mL = float(row["nominal_total_mL"])
    background_mL = float(row["background_mL"])
    volume_m3 = total_mL * 1e-6
    hem_mol = float(row["Hem_mol"])
    gold_mol = float(row["Au_mol"])
    feed_mol = {name: float(row[col]) for name, col in config["feed_columns"].items()}
    # KAuCl4 is the gold stock salt: K=Au=gold_mol, Cl=4*Au.
    species_atoms = {name: formulas[name] for name in feed_mol}
    species_atoms["KAuCl4"] = formulas["KAuCl4"]
    species_mol = dict(feed_mol)
    species_mol["KAuCl4"] = gold_mol
    solute_mass_kg = 0.0
    elements: dict[str, float] = {}
    for name, mol in species_mol.items():
        formula = species_atoms[name]
        solute_mass_kg += mol * formula_mass_kg_mol(formula, atomic)
        for e, n in formula.items():
            elements[e] = elements.get(e, 0.0) + mol * n
    hem_formula = formulas["Hematite"]
    hem_elements = {e: hem_mol * n for e, n in hem_formula.items()}
    hem_solid_mass_kg = hem_mol * formula_mass_kg_mol(hem_formula, atomic)
    # Nominal 10 mg Hem is the declared loading; purity >99.5% is not silently
    # applied as a mass correction.
    nominal_hem_kg = 10e-6
    if "one_grain_conditions" in config:
        # The explicit feed derives its loading from one physical sphere.
        # prepare() subsequently verifies the complete population count.
        if _volume_name(row) != "one_hematite_grain":
            raise ValueError("one-grain input cannot override an archived loading")
    elif abs(hem_solid_mass_kg - nominal_hem_kg) > 1e-9 * nominal_hem_kg:
        raise ValueError("Hem loading does not match nominal 10 mg")
    liquid_mass_kg = density_kg_L * 1000.0 * volume_m3
    water_kg = liquid_mass_kg - solute_mass_kg
    if not (isfinite(water_kg) and water_kg > 0):
        raise ValueError("non-positive solvent water mass")
    # Cross-check extracted element columns against stoichiometric formula sums.
    expected = {
        "Na": fsum(species_mol[n] * formulas[n].get("Na", 0) for n in species_mol),
        "Cl": fsum(species_mol[n] * formulas[n].get("Cl", 0) for n in species_mol),
        "K": fsum(species_mol[n] * formulas[n].get("K", 0) for n in species_mol),
        "P": fsum(species_mol[n] * formulas[n].get("P", 0) for n in species_mol),
        "Cu": fsum(species_mol[n] * formulas[n].get("Cu", 0) for n in species_mol),
        "Au": fsum(species_mol[n] * formulas[n].get("Au", 0) for n in species_mol),
        "S": fsum(species_mol[n] * formulas[n].get("S", 0) for n in species_mol),
        "Fe": hem_elements["Fe"],
        "C": fsum(species_mol[n] * formulas[n].get("C", 0) for n in species_mol),
        "N": fsum(species_mol[n] * formulas[n].get("N", 0) for n in species_mol),
    }
    column_map = {"Na": "Na_mol", "Cl": "Cl_mol", "K": "K_mol", "P": "P_mol", "Cu": "Cu_mol",
                  "Au": "Au_mol", "S": "S_potential_mol", "Fe": "Fe_from_Hem_mol",
                  "C": "C_feed_mol", "N": "N_feed_mol"}
    for e, col in column_map.items():
        if abs(expected[e] - float(row[col])) > 1e-9 * max(1.0, abs(expected[e])):
            raise ValueError(f"loading column mismatch for {e}")
    h_excl = float(row["H_excluding_solvent_and_hydration_mol"])
    o_excl = float(row["O_excluding_solvent_and_hydration_mol"])
    expected_h_feed = fsum(species_mol[n] * formulas[n].get("H", 0) for n in species_mol)
    expected_o_feed = fsum(species_mol[n] * formulas[n].get("O", 0) for n in species_mol)
    if abs(expected_h_feed - h_excl) > 1e-9:
        raise ValueError("H feed column mismatch")
    if abs(expected_o_feed + hem_elements["O"] - o_excl) > 1e-9:
        raise ValueError("O feed column mismatch")
    m_water = (2 * atomic["H"] + atomic["O"]) * 1e-3
    water_mol = water_kg / m_water
    total_elements = dict(elements)
    total_elements["Fe"] = total_elements.get("Fe", 0.0) + hem_elements["Fe"]
    total_elements["O"] = total_elements.get("O", 0.0) + hem_elements["O"]
    total_elements["H"] = total_elements.get("H", 0.0) + 2.0 * water_mol
    total_elements["O"] = total_elements["O"] + water_mol
    aqueous_elements = {e: v for e, v in total_elements.items()}
    aqueous_elements["Fe"] = 0.0
    aqueous_elements["O"] = aqueous_elements["O"] - hem_elements["O"]
    # Aqueous includes solvent H/O + all dissolved feed atoms.
    return LoadingRow(
        series=row["series"], volume_name=_volume_name(row),
        source=dict(row), nominal_total_mL=total_mL, background_mL=background_mL,
        hem_mol=hem_mol, feed_mol=feed_mol, gold_mol=gold_mol,
        dissolved_species_mass_kg=solute_mass_kg, solute_mass_kg=solute_mass_kg,
        water_kg=water_kg, solution_volume_m3=volume_m3,
        water_density_kg_m3=water_kg / volume_m3,
        elements_mol=total_elements, hem_element_mol=hem_elements,
        aqueous_element_mol=aqueous_elements,
    )


def _volume_name(row: dict[str, str]) -> str:
    for key in ("volume_name", "name", "volume"):
        if key in row and row[key]:
            return row[key]
    # loading.csv has columns series, background_mL, nominal_total_mL, name? match manuscript config names.
    total = float(row["nominal_total_mL"])
    return "8_plus_stock" if abs(total - 8.2) < 1e-9 else "8_including_stock"


def build_ledger(
    config: dict,
    row: dict[str, str],
    *,
    density_kg_L: float | None = None,
    sieve_scenario: str | None = None,
    taa_scenario: str | None = None,
    density_scenario: str = "main",
    n_shells: int | None = None,
    mesh_power: float | None = None,
    porosity: float | None = None,
    inaccessible_fraction: float | None = None,
) -> VesselLedger:
    phys = config["physical_assumptions"]
    density = float(phys["solution_density_kg_L"]["value"] if density_kg_L is None else density_kg_L)
    loading = prepare_loading_row(row, config, density)
    sieve_name = sieve_scenario or "single_100um"
    sieve = config["sieve_scenarios"][sieve_name]
    classes = [SizeClass(c["name"], float(c["diameter_um"]) * 1e-6, float(c["weight"]))
               for c in sieve["classes"]]
    phi = float(phys["porosity"]["value"] if porosity is None else porosity)
    rho_hem = float(phys["hematite_density_kg_m3"]["value"])
    rho_water = loading.water_density_kg_m3
    hem_formula = config["formulas"]["Hematite"]
    m_hem = formula_mass_kg_mol(hem_formula, config["atomic_g_mol"])
    ns = int(phys["n_shells"]["value"] if n_shells is None else n_shells)
    mp = float(phys["mesh_power"]["value"] if mesh_power is None else mesh_power)
    population = build_population(
        loading.hem_mol, classes, hematite_molar_mass_kg_mol=m_hem,
        hematite_density_kg_m3=rho_hem, porosity=phi, water_density_kg_m3=rho_water,
        n_shells=ns, mesh_power=mp,
    )
    inert = float(phys["inaccessible_hematite_fraction"]["value"]
                  if inaccessible_fraction is None else inaccessible_fraction)
    if not (0.0 <= inert <= 1.0):
        raise ValueError("inaccessible fraction must be in [0,1]")
    pore_water_kg = population.total_water_kg
    if pore_water_kg >= loading.water_kg:
        raise ValueError("pore water exceeds vessel water")
    bulk_water_kg = loading.water_kg - pore_water_kg
    total_pore_vol = population.total_pore_volume_m3
    bulk_vol = loading.solution_volume_m3 - total_pore_vol
    if bulk_vol <= 0:
        raise ValueError("pore volume exceeds vessel solution volume")
    # Uniform initial molality across bulk and pores; each particle has the same
    # solution composition, scaled by its own shell water capacity.
    classes = population.classes
    pore_fraction = pore_water_kg / loading.water_kg
    aqueous_by_class = []
    hem_accessible = []
    hem_inert = []
    outer_acc = 0.0
    outer_inert = 0.0
    for c in classes:
        class_hem = loading.hem_mol * c.weight
        acc = class_hem * (1.0 - inert)
        inr = class_hem * inert
        hem_accessible.append(acc)
        hem_inert.append(inr)
        outer_fraction = c.shell_volume_fraction[-1]
        outer_acc += acc * outer_fraction
        outer_inert += inr * outer_fraction
        water_fraction = (c.count * c.water_kg) / loading.water_kg
        aqueous_by_class.append({
            "class": c.name,
            "water_fraction": water_fraction,
            "aqueous_mol": {e: v * water_fraction for e, v in loading.aqueous_element_mol.items()},
        })
    taa_fraction = 0.0
    if taa_scenario is not None:
        tcfg = config["taa_release"]["scenarios"][taa_scenario]
        taa_fraction = float(tcfg["initial_fraction"])
        if not (0.0 <= taa_fraction <= 1.0):
            raise ValueError("invalid TAA release fraction")
    return VesselLedger(
        row=loading, config=config, density_kg_L=density, density_scenario=density_scenario,
        population=population, sieve_scenario=sieve_name,
        bulk_water_kg=bulk_water_kg, pore_water_kg=pore_water_kg, total_water_kg=loading.water_kg,
        bulk_solution_volume_m3=bulk_vol, pore_solution_volume_m3=total_pore_vol,
        aqueous_mol_by_class=tuple(aqueous_by_class),
        hem_accessible_per_class_mol=tuple(hem_accessible),
        hem_inaccessible_per_class_mol=tuple(hem_inert),
        outer_shell_hem_accessible_mol=outer_acc,
        outer_shell_hem_inaccessible_mol=outer_inert,
        external_taa_fraction=taa_fraction,
    )


def load_config() -> dict:
    return _load_config(ROOT / "cases/cfas/experiment/particle_model_v1.json")


def ledger_rows(config: dict) -> list[VesselLedger]:
    density_cfg = config["physical_assumptions"]["solution_density_kg_L"]
    main = float(density_cfg["value"])
    out = []
    for row in read_loading(config):
        out.append(build_ledger(config, row, density_kg_L=main, density_scenario="main"))
        for value in density_cfg["sensitivity"]:
            value = float(value)
            if abs(value - main) > 1e-12:
                out.append(build_ledger(config, row, density_kg_L=value,
                                        density_scenario=f"sensitivity_{value:g}"))
    return out
