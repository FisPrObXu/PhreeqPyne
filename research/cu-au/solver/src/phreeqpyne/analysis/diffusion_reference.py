"""Synthetic radial diffusion checks. Never used to advance a production state."""
from __future__ import annotations

from math import exp, fsum, isclose, pi

from ..icdr import SphericalDiffusion
from ..particle.verification import require

R = 50e-6         # m
D = 1e-13         # m²/s, flux coefficient before the pore concentration gradient
PHI = .20
RHO = 1000.       # kg water/m³ pore volume, synthetic conversion only
CONC = 1.         # mol/m³ liquid


def exact_uptake(fo):
    """Spherical diffusion with fixed surface, initially empty, dimensionless."""
    require(0.05 <= fo <= .25, "unregistered Fourier number")
    return 1. - 6./pi**2 * fsum(exp(-i*i*pi*pi*fo)/(i*i) for i in range(1, 32))


def fixed_surface(m, steps, fo):
    """Return fractional integrated uptake and boundary closure, in mol."""
    faces = [R * i/m for i in range(m+1)]
    water = [RHO*PHI*4*pi/3*(hi**3-lo**3) for lo, hi in zip(faces[:-1], faces[1:])]
    seconds = fo*PHI*R**2 / D
    with SphericalDiffusion(faces, [PHI]*m, water, 1) as k:
        k.set_diffusion(D)
        k.set_totals([[0.]]*m)
        k.set_boundary_fixed_bath([CONC/RHO], RHO, 1.)
        k.capture_initial_state()
        for _ in range(steps):
            k.step(seconds/steps)
        uptake = k.inventory_mol()[0]
        closure = uptake + k.cumulative_out_mol(0)
    exact = exact_uptake(fo)
    predicted = uptake / (CONC * fsum(water) / RHO)
    return dict(m=m, steps=steps, fo=fo, t_s=seconds, dt_s=seconds/steps, predicted=predicted,
                exact=exact, difference=predicted-exact, closure_mol=closure)


def finite_transfer(k_if):
    """One initially empty shell and finite bath. Exact backward Euler exchange."""
    v = PHI*4*pi/3*R**3
    bath = 2*v
    dt = 120.
    area = 4*pi*R**2
    length = R/4
    g = area/(length/D + (1/k_if if k_if else 0.))
    amount = dt*g*CONC/(1. + dt*g*(1./bath + 1./v))
    with SphericalDiffusion([0., R], [PHI], [RHO*v], 1) as k:
        k.set_diffusion(D)
        k.set_interfacial_transfer(k_if)
        k.set_totals([[0.]])
        k.set_boundary_finite_bath([CONC/RHO], RHO*bath, bath)
        k.capture_initial_state()
        k.step(dt)
        result, remaining = k.inventory_mol()[0], k.bath_inventory_mol(0)
    return dict(k_m_per_s=k_if, g_m3_s=g, dt_s=dt, predicted_mol=result, exact_mol=amount,
                final_vessel_mol=result+remaining, initial_vessel_mol=bath*CONC)


def verify_reference(spec):
    fixed, finite = [], []
    for fo in (.05, .25):
        rows = [fixed_surface(m, n, fo) for m in spec["mesh"] for n in spec["steps"]]
        errors = {(x["m"], x["steps"]): abs(x["difference"]) for x in rows}
        require(errors[64, 1024] < min(.002, errors[4, 1024], errors[64, 64]), "convergence check")
        require(max(abs(x["closure_mol"]) for x in rows) <= 1e-12, "fixed bath closure")
        fixed.extend(rows)
    for k_if in (None, 0., D/R, 10*D/R):
        result = finite_transfer(k_if)
        require(isclose(result["predicted_mol"], result["exact_mol"], rel_tol=1e-12),
                "finite bath exchange")
        require(isclose(result["final_vessel_mol"], result["initial_vessel_mol"], rel_tol=1e-13),
                "finite bath inventory")
        finite.append(result)
    return dict(fixed=fixed, finite=finite)
