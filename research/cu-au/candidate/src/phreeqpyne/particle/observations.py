"""Observation operators. Never modify a solver state or integrate physical time."""
from math import fsum, isfinite, pi

from .contract import Particle


def solid_weights(regions, formula_mass_g_mol):
    """Pool absolute masses first. A sample with no solid has undefined wt%."""
    regions = tuple(regions)
    if not regions or any(c.phases_mol.keys() != formula_mass_g_mol.keys() for c in regions):
        raise ValueError("incomplete mass basis")
    if any(not isfinite(m) or m <= 0 for m in formula_mass_g_mol.values()):
        raise ValueError("invalid formula mass")
    mass = {p: m * fsum(c.phases_mol[p] for c in regions)
            for p, m in formula_mass_g_mol.items()}
    total = fsum(mass.values())
    return total, {p: 100 * v / total if total else None for p, v in mass.items()}


def depth_inventory(state: Particle, shallow_m: float, deep_m: float):
    """Interior phase mol in the depth bin, constant mol/m³ in each native shell."""
    radius = state.cells[-1].radii_m[1]
    if not 0 <= shallow_m < deep_m <= radius:
        raise ValueError("invalid depth range")
    parts = []
    for c in state.cells:
        a, b = c.radii_m
        lo, hi = max(a, radius - deep_m), min(b, radius - shallow_m)
        if lo < hi:
            parts.append((c, (hi**3 - lo**3) / (b**3 - a**3)))
    return {p: fsum(c.phases_mol[p] * w for c, w in parts) for p in state.basis.solids}


def section(state: Particle, offset_m: float):
    """Ideal plane at |z|=offset_m. Annulus areas are geometric, not mineral areas."""
    radius = state.cells[-1].radii_m[1]
    if not 0 <= offset_m < radius:
        raise ValueError("section misses the particle")
    for c in state.cells:
        a, b = c.radii_m
        if b <= offset_m:
            continue
        lo2 = max(0., a*a - offset_m**2)
        hi2 = b*b - offset_m**2
        yield dict(cell=c.name, offset_m=offset_m, rho_inner_m=lo2**0.5,
                   rho_outer_m=hi2**0.5, annulus_m2=pi*(hi2-lo2),
                   depth_shallow_m=radius-b, depth_deep_m=radius-max(a, offset_m))
