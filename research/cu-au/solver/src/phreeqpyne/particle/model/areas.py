"""Explicit shell area proxies. Inputs are SI quantities for a single material shell."""
from __future__ import annotations

import math

MODES = {
    "A0": "historic specific area A0_specific*(s/s0)^(2/3)",
    "A1": "A0_physical*(N_Hem/N_Hem0)^(2/3) / C",
    "A2": "current outer face 4*pi*r_out^2*roughness / C when Hem remains",
    "A3": "A1 times the Hem volume share of reactive solids (coverage hypothesis)",
}


def inventory(stored_mol_kg: float, capacity_kg: float) -> float:
    """Moles per particle. Use only for per-reference-water phase stores."""
    if not math.isfinite(stored_mol_kg) or stored_mol_kg < 0:
        raise ValueError("invalid stored amount")
    if not math.isfinite(capacity_kg) or capacity_kg <= 0:
        raise ValueError("invalid water capacity")
    amount = stored_mol_kg * capacity_kg
    if not math.isfinite(amount):
        raise ValueError("inventory overflow")
    return amount


def exposure(phases, molar_volumes):
    """Uncalibrated accessibility proxy. The common shell capacity cancels."""
    if set(phases) - molar_volumes.keys():
        raise ValueError("no molar volume for a phase")
    volumes = {}
    for name, amount in phases.items():
        vm = molar_volumes[name]
        if not (math.isfinite(vm) and vm > 0 and math.isfinite(amount) and amount >= 0):
            raise ValueError("invalid phase volume for product cover")
        volumes[name] = amount * vm
    total = math.fsum(volumes.values())
    if not math.isfinite(total):
        raise ValueError("nonfinite total volume")
    return volumes.get("Hematite", 0.) / total if total else 0.


def grain_allocation(initial_mol, radius_m, roughness):
    """One initial exterior area per grain, uniform m²/mol over active Hem."""
    if not all(math.isfinite(x) and x > 0 for x in (radius_m, roughness)):
        raise ValueError("invalid radius or roughness")
    if any(not math.isfinite(n) or n < 0 for n in initial_mol.values()):
        raise ValueError("invalid initial amount")
    total = math.fsum(initial_mol.values())
    if total == 0:
        raise ValueError("no initial mineral for area allocation")
    exterior = 4.0 * math.pi * radius_m**2 * roughness
    return {key: exterior * (n / total) for key, n in initial_mol.items()}


def specific_area(mode, *, initial_m2_kg, capacity0_kg, capacity_kg, stored_mol_kg,
                  stored0_mol_kg, radius_m, roughness, accessible=1.0):
    """m²/kg reference water. Do not clamp net growth to the initial inventory."""
    if mode not in MODES:
        raise ValueError("unsupported area model")
    if not all(math.isfinite(v) and v > 0 for v in (initial_m2_kg, radius_m, roughness)):
        raise ValueError("invalid shell surface reference")
    if not 0 <= accessible <= 1:
        raise ValueError("invalid accessible fraction")
    mol = inventory(stored_mol_kg, capacity_kg)
    mol0 = inventory(stored0_mol_kg, capacity0_kg)
    if not mol:
        return 0.0
    if not mol0:
        raise ValueError("positive Hem without a reference inventory")
    if mode == "A0":
        result = initial_m2_kg * (stored_mol_kg / stored0_mol_kg) ** (2.0 / 3.0)
    elif mode == "A2":
        result = 4.0 * math.pi * radius_m * radius_m * roughness / capacity_kg
    else:
        result = initial_m2_kg * capacity0_kg * (mol / mol0) ** (2.0 / 3.0) / capacity_kg
        if mode == "A3":
            result *= accessible
    if not math.isfinite(result):
        raise ValueError("nonfinite specific area")
    return result
