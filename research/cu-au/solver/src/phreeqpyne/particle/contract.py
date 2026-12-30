"""Portable observables from an accepted local state. No engine restart semantics."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from types import MappingProxyType
from typing import Mapping, Protocol
import re

Amounts = Mapping[str, float]


def frozen(values: Amounts, *, signed=False) -> Amounts:
    if any(not k or not isfinite(v) or (not signed and v < 0) for k, v in values.items()):
        raise ValueError("invalid inventory or diagnostic")
    return MappingProxyType(dict(values))


@dataclass(frozen=True)
class Basis:
    engine: str
    engine_sha256: str
    database_sha256: str
    # mol element per mol formula unit, for stoichiometric solids only
    solids: Mapping[str, Amounts]

    def __post_init__(self):
        if not self.engine or any(not re.fullmatch('[0-9a-f]{64}', h)
                                  for h in (self.engine_sha256, self.database_sha256)):
            raise ValueError("missing engine/database identity")
        if any(not p or not v or min(v.values()) <= 0 for p, v in self.solids.items()):
            raise ValueError("invalid phase composition")
        object.__setattr__(self, 'solids', MappingProxyType(
            {p: frozen(v) for p, v in self.solids.items()}))


@dataclass(frozen=True)
class Region:
    """Physical extensive values. Aqueous H and O include solvent, water is metadata."""
    name: str
    temperature_K: float
    pressure_Pa: float
    water_kg: float
    charge_eq: float
    aqueous_mol: Amounts
    phases_mol: Amounts
    diagnostics: Amounts
    radii_m: tuple[float, float] | None = None

    def __post_init__(self):
        if not self.name or not isfinite(self.charge_eq) or any(
            not isfinite(x) or x <= 0 for x in (self.temperature_K, self.pressure_Pa, self.water_kg)
        ):
            raise ValueError("invalid physical state")
        if not {'H', 'O'} <= self.aqueous_mol.keys():
            raise ValueError("missing solvent totals")
        if self.radii_m is not None:
            a, b = self.radii_m
            if not (0 <= a < b and isfinite(b)):
                raise ValueError("invalid spherical shell")
            object.__setattr__(self, "radii_m", (a, b))
        for key in ('aqueous_mol', 'phases_mol', 'diagnostics'):
            object.__setattr__(self, key, frozen(getattr(self, key), signed=key == 'diagnostics'))


@dataclass(frozen=True)
class Particle:
    basis: Basis
    time_s: float
    bulk: Region
    surface: Region
    cells: tuple[Region, ...]

    def __post_init__(self):
        object.__setattr__(self, 'cells', tuple(self.cells))
        if not self.cells or not isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("missing grid or invalid time")
        if self.bulk.radii_m or self.surface.radii_m:
            raise ValueError("reservoirs have no assigned shell volume")
        edge = 0.
        for c in self.cells:
            if c.radii_m is None or c.radii_m[0] != edge:
                raise ValueError("shells must exactly partition the sphere")
            edge = c.radii_m[1]
        if len({c.name for c in self.regions}) != len(self.regions):
            raise ValueError("nonunique region")
        for c in self.regions:
            if c.aqueous_mol.keys() != self.bulk.aqueous_mol.keys():
                raise ValueError("inconsistent aqueous basis")
            if c.phases_mol.keys() != self.basis.solids.keys():
                raise ValueError("incomplete phase basis")
        if any(not v.keys() <= self.bulk.aqueous_mol.keys() for v in self.basis.solids.values()):
            raise ValueError("solid element missing from balance")

    @property
    def regions(self):
        return (self.bulk, self.surface, *self.cells)

    def inventory(self, element: str) -> float:
        """mol in the particle plus both reservoirs, excluding external fluxes."""
        return fsum(x for c in self.regions for x in (
            c.aqueous_mol[element],
            *(n * self.basis.solids[p].get(element, 0.) for p, n in c.phases_mol.items())
        ))


class AcceptedStateReader(Protocol):
    """Each backend must translate its own accepted snapshot, including its basis."""
    def snapshot(self) -> Particle: ...
