"""Area diagnostics for archived single-particle rate caps. No state advancement.

All areas are m² per particle, inventories mol per particle, capacities kg
reference water per particle. The models are hypotheses, not fitted surfaces.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, pi
from typing import Sequence


def _nonnegative(*values: float) -> None:
    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("expected finite non-negative values")


@dataclass(frozen=True)
class ShellArea:
    """Initial area and shrinking-sphere reference for a single material shell."""

    initial_m2: float
    initial_mol: float
    capacity0_kg: float

    def __post_init__(self) -> None:
        _nonnegative(self.initial_m2, self.initial_mol, self.capacity0_kg)
        if self.capacity0_kg == 0 or (self.initial_mol > 0 and self.initial_m2 == 0):
            raise ValueError("invalid initial capacity or reactive area")

    def inventory_m2(self, mol: float) -> float:
        """Hold initial surface fixed and scale only by the solid inventory."""
        _nonnegative(mol)
        if mol == 0:
            return 0.0
        if self.initial_mol == 0:
            raise ValueError("new hematite has no initial surface reference")
        return self.initial_m2 * (mol / self.initial_mol) ** (2.0 / 3.0)

    def legacy_m2(self, mol: float, capacity_kg: float) -> float:
        """Stage A v2 and B v3 specific area multiplied by current capacity."""
        _nonnegative(capacity_kg)
        if capacity_kg == 0:
            raise ValueError("zero current capacity")
        return self.inventory_m2(mol) * (capacity_kg / self.capacity0_kg) ** (1.0 / 3.0)


def face_areas_m2(faces_m: Sequence[float], roughness: float) -> tuple[float, ...]:
    """Historical geometric allocation includes each non-central face once."""
    _nonnegative(roughness, *faces_m)
    if (roughness == 0 or len(faces_m) < 2 or faces_m[0] != 0
            or any(a >= b for a, b in zip(faces_m, faces_m[1:]))):
        raise ValueError("expected positive roughness and increasing radii from zero")
    return tuple(4 * pi * r**2 * roughness for r in faces_m[1:])


def allocate_m2(total_m2: float, initial_mol: Sequence[float]) -> tuple[float, ...]:
    """Separate mesh control, assuming uniform initial accessible m²/mol Hem."""
    _nonnegative(total_m2, *initial_mol)
    total_mol = fsum(initial_mol)
    if total_mol == 0 or total_m2 == 0:
        raise ValueError("positive initial inventory and surface required")
    return tuple(total_m2 * (m / total_mol) for m in initial_mol)


def allowance_mol(mol: float, area_m2: float, k_mol_m2_s: float, u: float, dt_s: float) -> float:
    """Independent audit of Stage 08 permitted_amount on a fixed pre-step state.

    Evaluate 1-(1-x)^3 in factored form to avoid cancellation near saturation.
    u is the dimensionless clipped undersaturation. This is an upper bound.
    """
    _nonnegative(mol, area_m2, k_mol_m2_s, u, dt_s)
    if u > 1 or dt_s == 0:
        raise ValueError("expected 0 <= u <= 1 and positive step duration")
    if mol == 0:
        return 0.0
    x = min(1.0, k_mol_m2_s * area_m2 * u * dt_s / (3 * mol))
    return min(mol, mol * x * (3 - x * (3 - x)))
