"""Read-only element and sulfide phase-competition budget on existing checkpoints."""
from __future__ import annotations

from math import fsum, isfinite

from ..icdr.linked import CHANNELS, STOICH
from .comparison import channel_mole_totals, phase_mole_totals

PHASE_BUDGET_ELEMENTS = ("Fe", "Cu", "S", "Au")
COPPER_SULFIDE_PHASES = (
    "Chalcopyrite(alpha)", "Bornite(alpha)", "Chalcocite(alpha)")
OXIDE_PHASES = ("Hematite", "Magnetite")
PHASE_BUDGET_CAVEAT = (
    "Read-only accounting diagnostic on existing failed-P2 checkpoints: element "
    "amounts are decomposed into aqueous channels and modeled mineral phases to "
    "quantify closed inventory and sulfide/oxide competition in the pure-phase "
    "local-equilibrium model. This does not validate P2, add kinetics or "
    "thermodynamic parameters, fit observations, or predict the real experiment."
)
_ASSUMPTION = (
    "Element mol in a phase come from its tracked stoichiometry times phase moles; "
    "aqueous mol are the checkpoint channel totals; totals are compared with the "
    "checkpoint initial inventory."
)


def _validated_time(checkpoint: dict) -> tuple[float, float]:
    if not isinstance(checkpoint, dict) or "time_s" not in checkpoint:
        raise ValueError("checkpoint must contain time_s")
    value = checkpoint["time_s"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("checkpoint time_s must be finite non-negative")
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError("checkpoint time_s must be finite non-negative")
    return value, value / 86400.0


def _initial_inventory(checkpoint: dict) -> dict[str, float]:
    raw = checkpoint.get("initial_inventory")
    if not isinstance(raw, list) or len(raw) != len(CHANNELS):
        raise ValueError("checkpoint initial_inventory must match channel count")
    values = {}
    for name, item in zip(CHANNELS, raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("initial_inventory entries must be finite non-negative")
        item = float(item)
        if not isfinite(item) or item < 0.0:
            raise ValueError("initial_inventory entries must be finite non-negative")
        values[name] = item
    return values


def _pct(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0.0 else 100.0 * numerator / denominator


def phase_inventory_budget(
    checkpoint: dict,
    elements: tuple[str, ...] = PHASE_BUDGET_ELEMENTS,
) -> dict:
    if not isinstance(elements, tuple) or not elements:
        raise ValueError("elements must be a non-empty tuple")
    for element in elements:
        if element not in CHANNELS:
            raise ValueError(f"unknown element channel: {element}")
    time_s, day = _validated_time(checkpoint)
    initial = _initial_inventory(checkpoint)
    phase_totals = phase_mole_totals(checkpoint)
    channel_totals = channel_mole_totals(checkpoint)
    geometry = checkpoint.get("geometry_signature", {})

    element_rows = {}
    for element in elements:
        aqueous = channel_totals[element]
        phase_contributions = {}
        for phase in STOICH:
            coefficient = STOICH[phase].get(element, 0)
            if coefficient:
                phase_contributions[phase] = phase_totals[phase] * coefficient
        solid = fsum(phase_contributions.values())
        total = aqueous + solid
        inventory = initial[element]
        residual = total - inventory
        if not (isfinite(aqueous) and isfinite(solid) and isfinite(total)):
            raise ValueError("computed element budget must be finite")
        element_rows[element] = {
            "aqueous_mol": aqueous,
            "solid_mol": solid,
            "total_mol": total,
            "initial_inventory_mol": inventory,
            "inventory_residual_mol": residual,
            "aqueous_fraction_pct": _pct(aqueous, total),
            "solid_fraction_pct": _pct(solid, total),
            "solid_phase_mol": phase_contributions,
            "solid_phase_share_of_solid_pct": {
                phase: _pct(amount, solid)
                for phase, amount in phase_contributions.items()
            },
            "solid_phase_share_of_initial_inventory_pct": {
                phase: _pct(amount, inventory)
                for phase, amount in phase_contributions.items()
            },
        }

    sulfide_sulfur = {
        phase: phase_totals[phase] * STOICH[phase]["S"]
        for phase in STOICH if STOICH[phase].get("S", 0) > 0
    }
    solid_sulfide_sulfur = fsum(sulfide_sulfur.values())
    pyrite_sulfur = sulfide_sulfur.get("Pyrite", 0.0)
    copper_sulfide_phases = tuple(
        phase for phase in COPPER_SULFIDE_PHASES if phase in STOICH)
    copper_sulfide_sulfur = fsum(
        sulfide_sulfur.get(phase, 0.0) for phase in copper_sulfide_phases)
    copper_in_sulfides = fsum(
        phase_totals[phase] * STOICH[phase].get("Cu", 0)
        for phase in copper_sulfide_phases)
    iron_in_sulfides = fsum(
        phase_totals[phase] * STOICH[phase].get("Fe", 0)
        for phase in sulfide_sulfur)
    iron_in_oxides = fsum(
        phase_totals[phase] * STOICH[phase].get("Fe", 0)
        for phase in OXIDE_PHASES if phase in STOICH)
    solid_iron = element_rows["Fe"]["solid_mol"] if "Fe" in element_rows else fsum(
        phase_totals[phase] * STOICH[phase].get("Fe", 0) for phase in STOICH)
    total_sulfur = (
        element_rows["S"]["total_mol"] if "S" in element_rows
        else channel_totals["S"] + solid_sulfide_sulfur)
    initial_sulfur = initial["S"]
    copper_row = element_rows.get("Cu")
    if copper_row is None:
        copper_total = channel_totals["Cu"] + fsum(
            phase_totals[phase] * STOICH[phase].get("Cu", 0) for phase in STOICH)
    else:
        copper_total = copper_row["total_mol"]

    return {
        "status": "phase_inventory_budget_computed",
        "time_s": time_s,
        "day": day,
        "series": geometry.get("series"),
        "elements": element_rows,
        "sulfide_competition": {
            "solid_sulfide_sulfur_mol_by_phase": sulfide_sulfur,
            "total_solid_sulfide_sulfur_mol": solid_sulfide_sulfur,
            "total_sulfur_mol": total_sulfur,
            "initial_sulfur_mol": initial_sulfur,
            "solid_sulfide_sulfur_fraction_of_total_sulfur_pct": _pct(
                solid_sulfide_sulfur, total_sulfur),
            "solid_sulfide_sulfur_fraction_of_initial_sulfur_pct": _pct(
                solid_sulfide_sulfur, initial_sulfur),
            "pyrite_sulfur_share_of_solid_sulfide_pct": _pct(
                pyrite_sulfur, solid_sulfide_sulfur),
            "copper_sulfide_sulfur_share_of_solid_sulfide_pct": _pct(
                copper_sulfide_sulfur, solid_sulfide_sulfur),
            "copper_sulfide_to_pyrite_sulfur_ratio": (
                None if pyrite_sulfur == 0.0
                else copper_sulfide_sulfur / pyrite_sulfur),
            "copper_in_sulfide_minerals_mol": copper_in_sulfides,
            "copper_in_sulfide_minerals_fraction_of_total_copper_pct": _pct(
                copper_in_sulfides, copper_total),
            "iron_in_sulfide_minerals_mol": iron_in_sulfides,
            "iron_in_oxide_minerals_mol": iron_in_oxides,
            "iron_in_sulfide_fraction_of_solid_iron_pct": _pct(
                iron_in_sulfides, solid_iron),
        },
        "assumption": _ASSUMPTION,
        "caveat": PHASE_BUDGET_CAVEAT,
        "scope": {
            "experimental_fit_allowed": False,
            "checkpoint_modified": False,
            "pure_phase_ledger_modified": False,
            "production_entry_replaced": False,
            "model_status_is_failed_p2_pure_phase_assemblage": True,
            "kinetics_or_new_thermodynamics_added": False,
        },
    }
