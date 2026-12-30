"""Spherical particle geometry and one-vessel population bookkeeping.

All volumes are geometric m^3, water masses are kg of solvent, and phase
amounts are mol. Initial hematite is the only solid and its volume is derived
from moles, molar mass, density and solid volume fraction (1 - porosity).
No film reservoir is created: the outer shell is part of the same allocated
solid inventory and its share is reported as a view, not added to the total.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, pi
from typing import Iterable, Sequence

import numpy as np


def shell_faces(radius_m: float, n_shells: int, mesh_power: float = 1.0) -> np.ndarray:
    """Return monotonically increasing radial faces from centre 0 to radius_m.

    mesh_power=1 gives uniform radial faces; mesh_power>1 clusters faces near
    the outer surface ``f(u)=R*(1-(1-u)**p)``. Only the spatial grid changes;
    it never changes declared inventories or solution volumes.
    """
    if not (isfinite(radius_m) and radius_m > 0):
        raise ValueError("radius_m must be finite and positive")
    if type(n_shells) is not int or n_shells < 1:
        raise ValueError("n_shells must be a positive integer")
    if not (isfinite(mesh_power) and mesh_power >= 1.0):
        raise ValueError("mesh_power must be finite and >= 1")
    u = np.linspace(0.0, 1.0, n_shells + 1)
    faces = radius_m * (1.0 - (1.0 - u) ** mesh_power)
    faces[0], faces[-1] = 0.0, radius_m
    return faces


def shell_volumes(faces: Sequence[float]) -> np.ndarray:
    faces = np.asarray(faces, dtype=float)
    if faces.ndim != 1 or len(faces) < 2 or faces[0] != 0.0 or not np.all(np.diff(faces) > 0):
        raise ValueError("faces must strictly increase from 0")
    return 4.0 * pi / 3.0 * np.diff(faces ** 3)


@dataclass(frozen=True)
class SizeClass:
    name: str
    diameter_m: float
    weight: float


@dataclass(frozen=True)
class ClassGeometry:
    name: str
    diameter_m: float
    weight: float
    count: float
    particle_volume_m3: float
    solid_volume_fraction: float
    particle_solid_volume_m3: float
    hem_mol_per_particle: float
    radius_m: float
    faces_m: tuple[float, ...]
    shell_volume_m3: tuple[float, ...]
    shell_volume_fraction: tuple[float, ...]
    shell_pore_volume_m3: tuple[float, ...]
    shell_water_kg: tuple[float, ...]
    shell_hem_mol: tuple[float, ...]

    @property
    def pore_volume_m3(self) -> float:
        return fsum(self.shell_pore_volume_m3)

    @property
    def water_kg(self) -> float:
        return fsum(self.shell_water_kg)

    @property
    def external_area_per_particle_m2(self) -> float:
        return 4.0 * pi * self.radius_m ** 2

    @property
    def total_external_area_m2(self) -> float:
        return self.count * self.external_area_per_particle_m2

    @property
    def total_hem_mol(self) -> float:
        return self.count * self.hem_mol_per_particle


@dataclass(frozen=True)
class Population:
    """Multi-size particle population sharing one vessel; weights allocate Hem."""
    total_hem_mol: float
    classes: tuple[ClassGeometry, ...]
    porosity: float
    hematite_density_kg_m3: float
    water_density_kg_m3: float
    n_shells: int
    mesh_power: float

    @property
    def total_hem_mol_represented(self) -> float:
        return fsum(c.total_hem_mol for c in self.classes)

    @property
    def total_solid_volume_m3(self) -> float:
        return fsum(c.count * c.particle_solid_volume_m3 for c in self.classes)

    @property
    def total_particle_volume_m3(self) -> float:
        return fsum(c.count * c.particle_volume_m3 for c in self.classes)

    @property
    def total_pore_volume_m3(self) -> float:
        return fsum(c.count * c.pore_volume_m3 for c in self.classes)

    @property
    def total_water_kg(self) -> float:
        return fsum(c.count * c.water_kg for c in self.classes)

    @property
    def total_external_area_m2(self) -> float:
        return fsum(c.total_external_area_m2 for c in self.classes)

    @property
    def total_count(self) -> float:
        return fsum(c.count for c in self.classes)


def build_population(
    total_hem_mol: float,
    classes: Iterable[SizeClass],
    *,
    hematite_molar_mass_kg_mol: float,
    hematite_density_kg_m3: float,
    porosity: float,
    water_density_kg_m3: float,
    n_shells: int,
    mesh_power: float = 1.0,
) -> Population:
    """Derive particle counts and shell inventories from allocated Hem.

    ``total_hem_mol`` is the entire initial Hematite inventory of the vessel.
    Each class receives ``weight * total_hem_mol``. Because every particle has
    solid volume ``(1-porosity)*pi*d^3/6`` and hematite volume
    ``hem_mol_per_particle*M/rho``, the particle count follows uniquely; there
    is no independent grain-count knob that could duplicate material.
    """
    classes = tuple(classes)
    if not (isfinite(total_hem_mol) and total_hem_mol > 0):
        raise ValueError("total_hem_mol must be finite and positive")
    if not (isfinite(hematite_molar_mass_kg_mol) and hematite_molar_mass_kg_mol > 0):
        raise ValueError("invalid hematite molar mass")
    if not (isfinite(hematite_density_kg_m3) and hematite_density_kg_m3 > 0):
        raise ValueError("invalid hematite density")
    if not (isfinite(porosity) and 0.0 <= porosity < 1.0):
        raise ValueError("porosity must be in [0,1)")
    if not (isfinite(water_density_kg_m3) and water_density_kg_m3 > 0):
        raise ValueError("invalid water density")
    if not classes:
        raise ValueError("at least one size class is required")
    if len({c.name for c in classes}) != len(classes):
        raise ValueError("size class names must be unique")
    if any(c.name == "" or not isfinite(c.diameter_m) or c.diameter_m <= 0
           or not isfinite(c.weight) or c.weight <= 0 for c in classes):
        raise ValueError("invalid size class")
    if abs(fsum(c.weight for c in classes) - 1.0) > 1e-12:
        raise ValueError("size class weights must sum to one")

    phi = float(porosity)
    solid_fraction = 1.0 - phi
    rho = float(hematite_density_kg_m3)
    out = []
    for sc in sorted(classes, key=lambda c: (c.diameter_m, c.name)):
        class_hem_mol = total_hem_mol * sc.weight
        radius = 0.5 * sc.diameter_m
        sphere_volume = 4.0 * pi / 3.0 * radius ** 3
        particle_solid_volume = solid_fraction * sphere_volume
        hem_mol_per_particle = particle_solid_volume * rho / hematite_molar_mass_kg_mol
        count = class_hem_mol / hem_mol_per_particle
        faces = shell_faces(radius, n_shells, mesh_power)
        volumes = shell_volumes(faces)
        fractions = volumes / sphere_volume
        pore = phi * volumes
        pore_water_kg = pore * water_density_kg_m3
        shell_hem = class_hem_mol / count * fractions
        out.append(ClassGeometry(
            name=sc.name, diameter_m=sc.diameter_m, weight=sc.weight, count=count,
            particle_volume_m3=sphere_volume, solid_volume_fraction=solid_fraction,
            particle_solid_volume_m3=particle_solid_volume,
            hem_mol_per_particle=hem_mol_per_particle, radius_m=radius,
            faces_m=tuple(float(x) for x in faces),
            shell_volume_m3=tuple(float(x) for x in volumes),
            shell_volume_fraction=tuple(float(x) for x in fractions),
            shell_pore_volume_m3=tuple(float(x) for x in pore),
            shell_water_kg=tuple(float(x) for x in pore_water_kg),
            shell_hem_mol=tuple(float(x) for x in shell_hem),
        ))
    return Population(
        total_hem_mol=float(total_hem_mol), classes=tuple(out), porosity=phi,
        hematite_density_kg_m3=rho, water_density_kg_m3=float(water_density_kg_m3),
        n_shells=n_shells, mesh_power=float(mesh_power),
    )
