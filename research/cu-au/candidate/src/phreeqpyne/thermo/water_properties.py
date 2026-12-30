"""Pure-water properties required by the Pitzer model.

Every expression here is a transcription of the pinned official PHREEQC
3.8.6-17100 source (``src/utilities.cpp``), so that a rebuilt engine and the
reference engine use *identical* pure-water input data:

``calc_dielectrics``
    Relative dielectric constant of pure water after Bradley and Pitzer (1979),
    its Debye-Hueckel slopes ``A_phi`` (``A0``) and ``A_V`` (``DH_Av``), and the
    Born functions.

``calc_rho_0``
    Density of pure water after Wagner and Pruss (2002) along the saturation
    line plus the 0-300 degC / 0.006-1000 atm pressure interpolation.

Nothing is fitted here and no constant is invented: the numeric coefficients are
the ones in the pinned source.  The functions return SI-consistent values plus the
exact intermediate quantities PHREEQC keeps in state, so that later stages
(apparent molar volume, density of the solution) can reuse them instead of
re-deriving a second, inconsistent set of pure-water properties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Constants as defined in the pinned source (global_structures.h).
AVOGADRO = 6.02252e23
PI = 3.14159265358979
EPSILON_ZERO = 8.854e-12
R_LITER_ATM = 0.0820597

# Same upper bound as the reference implementation for the dielectric constant.
_DIELECTRIC_MAX_C = 350.0
_DENSITY_MAX_C = 350.0

_BRADLEY_PITZER = {
    "u1": 3.4279e2,
    "u2": -5.0866e-3,
    "u3": 9.469e-7,
    "u4": -2.0525,
    "u5": 3.1159e3,
    "u6": -1.8289e2,
    "u7": -8.0325e3,
    "u8": 4.2142e6,
    "u9": 2.1417,
}

_WAGNER_PRUSS = {
    "Tc": 647.096,
    "rho_c": 322.0,
    "b1": 1.99274064,
    "b2": 1.09965342,
    "b3": -0.510839303,
    "b4": -1.75493479,
    "b5": -45.5170352,
    "b6": -6.7469445e5,
}


class WaterPropertyError(ValueError):
    """Raised when a pure-water property is requested outside its fitted range."""


@dataclass(frozen=True, slots=True)
class WaterState:
    """Pure-water properties at one temperature and pressure.

    Attributes
    ----------
    temperature_c, pressure_atm
        The declared state.  ``pressure_atm`` is in atmospheres because that is
        the unit of ``patm_x`` in the reference implementation; the 2017
        PhreeSCALE case states 1.58 bar, i.e. 1.5591 atm.
    density_g_cm3
        ``rho_0`` of pure water (g/cm3), the value PHREEQC stores in ``rho_0``.
    dielectric_constant
        ``eps_r``, dimensionless.
    compressibility_per_atm
        ``kappa_0 = d(ln rho)/dP`` in 1/atm, used by ``A_V``.
    a_phi
        Debye-Hueckel osmotic-coefficient slope in (kg/mol)^0.5.
        This is PHREEQC's ``A0``.
    a_volume
        Debye-Hueckel volume slope ``DH_Av`` in cm3 kg^0.5 mol^-1.5.
    bjerrum_cm
        ``e2_DkT``, the Bjerrum length in cm.
    debye_kappa_per_cm
        ``DH_B`` before PHREEQC rescales it to 1/Angstrom.
    """

    temperature_c: float
    pressure_atm: float
    density_g_cm3: float
    dielectric_constant: float
    compressibility_per_atm: float
    a_phi: float
    a_volume: float
    bjerrum_cm: float
    debye_kappa_per_cm: float
    z_born: float
    q_born: float
    born_cp: float
    """``(d2(1/eps_r)/dT2)_P`` in 1/K2, the Born function of the heat capacity."""
    born_cp: float


def saturation_pressure_atm(temperature_c: float) -> float:
    """Saturation pressure of pure water in atm (same correlation as the source)."""

    temperature_k = temperature_c + 273.15
    return math.exp(11.6702 - 3816.44 / (temperature_k - 46.13))


def pure_water_density_g_cm3(temperature_c: float, pressure_atm: float = 1.0) -> tuple[float, float]:
    """Return ``(rho_0 in g/cm3, kappa_0 in 1/atm)``.

    The ordering of the operations follows ``calc_rho_0`` exactly: the saturation
    density first, then the pressure interpolation, with the pressure clamped to
    the saturation pressure and shifted by ``p_sat - 1e-6`` as in the source.
    """

    tc = min(float(temperature_c), _DENSITY_MAX_C)
    temperature_k = tc + 273.15
    coef = _WAGNER_PRUSS
    theta = 1.0 - temperature_k / coef["Tc"]
    rho_sat = coef["rho_c"] * (
        1.0
        + coef["b1"] * theta ** (1.0 / 3.0)
        + coef["b2"] * theta ** (2.0 / 3.0)
        + coef["b3"] * theta ** (5.0 / 3.0)
        + coef["b4"] * theta ** (16.0 / 3.0)
        + coef["b5"] * theta ** (43.0 / 3.0)
        + coef["b6"] * theta ** (110.0 / 3.0)
    )

    p0 = 5.1880000e-02 + tc * (
        -4.1885519e-04 + tc * (6.6780748e-06 + tc * (-3.6648699e-08 + tc * 8.3501912e-11))
    )
    p1 = -6.0251348e-06 + tc * (
        3.6696407e-07 + tc * (-9.2056269e-09 + tc * (6.7024182e-11 + tc * -1.5947241e-13))
    )
    p2 = -2.2983596e-09 + tc * (
        -4.0133819e-10 + tc * (1.2619821e-11 + tc * (-9.8952363e-14 + tc * 2.3363281e-16))
    )
    p3 = 7.0517647e-11 + tc * (
        6.8566831e-12 + tc * (-2.2829750e-13 + tc * (1.8113313e-15 + tc * -4.2475324e-18))
    )

    p_sat = saturation_pressure_atm(tc)
    pressure = float(pressure_atm)
    if pressure < p_sat:
        pressure = p_sat
    pressure -= p_sat - 1e-6

    rho = rho_sat + pressure * (p0 + pressure * (p1 + pressure * (p2 + math.sqrt(pressure) * p3)))
    if rho < 0.01:
        rho = 0.01
    kappa = (p0 + pressure * (2.0 * p1 + pressure * (3.0 * p2 + math.sqrt(pressure) * 3.5 * p3))) / rho
    return rho / 1e3, kappa


def relative_dielectric_constant(temperature_c: float, pressure_atm: float = 1.0) -> float:
    """``eps_r`` of pure water after Bradley and Pitzer (1979)."""

    tc = min(float(temperature_c), _DIELECTRIC_MAX_C)
    coef = _BRADLEY_PITZER
    temperature_k = tc + 273.15
    d1000 = coef["u1"] * math.exp(temperature_k * (coef["u2"] + temperature_k * coef["u3"]))
    c = coef["u4"] + coef["u5"] / (coef["u6"] + temperature_k)
    b = coef["u7"] + coef["u8"] / temperature_k + coef["u9"] * temperature_k
    pb = float(pressure_atm) * 1.01325
    eps_r = d1000 + c * math.log((b + pb) / (b + 1e3))
    if eps_r <= 0.0:
        raise WaterPropertyError(
            "relative dielectric constant of water came out non-positive at "
            f"{temperature_c} degC, {pressure_atm} atm; the parameterization does not cover this state"
        )
    return eps_r


#: Pure-water mass heat capacity (J g-1 K-1) at 1.58 atm.
#:
#: Provenance: values obtained from the infinite-dilution limit of the frozen
#: reference program (``phreeSCALE.exe``) on the 2017 database at the sixteen
#: temperatures of the official example.  This is an **input property datum**, not a
#: PhreeSCALE model formula: the pinned PHREEQC 3.8.6 source exposes no pure-water
#: heat-capacity function, so a project-owned IAPWS-class correlation is an open item.
#: The values are used only where a pure-water heat capacity is required (Eq. 21);
#: nothing in the Pitzer or HKF expressions depends on them.
WATER_HEAT_CAPACITY_REFERENCE: tuple[tuple[float, float], ...] = (
    (5.0, 4.204694545475),
    (10.0, 4.195223266666),
    (15.0, 4.188893813970),
    (20.0, 4.184611096449),
    (25.0, 4.181726469727),
    (30.0, 4.179860749744),
    (35.0, 4.178795660911),
    (40.0, 4.178407625047),
    (45.0, 4.178627737507),
    (50.0, 4.179417903591),
    (55.0, 4.180756901599),
    (60.0, 4.182632496402),
    (65.0, 4.185037196914),
    (70.0, 4.187966168725),
    (75.0, 4.191416386927),
    (80.0, 4.195386472729),
)


def pure_water_heat_capacity_j_per_g_k(temperature_c: float, pressure_atm: float = 1.58) -> float:
    """Mass heat capacity of pure water in J g-1 K-1.

    Cubic interpolation of :data:`WATER_HEAT_CAPACITY_REFERENCE`; outside the
    tabulated interval the function raises instead of extrapolating, because no
    correlation is available to justify a value there.
    """

    tc = float(temperature_c)
    if not math.isfinite(tc):
        raise WaterPropertyError(f"temperature must be finite, got {temperature_c!r}")
    temperatures = [point[0] for point in WATER_HEAT_CAPACITY_REFERENCE]
    if tc < temperatures[0] or tc > temperatures[-1]:
        raise WaterPropertyError(
            f"pure-water heat capacity is only tabulated between {temperatures[0]} and "
            f"{temperatures[-1]} degC, got {temperature_c!r}"
        )
    # Four-point Lagrange stencil that stays inside the table.
    if tc <= temperatures[-4]:
        start = max(0, min(len(temperatures) - 4, _insertion(temperatures, tc) - 2))
    else:
        start = len(temperatures) - 4
    while start + 3 < len(temperatures) - 1 and temperatures[start + 3] < tc:
        start += 1
    start = max(0, min(start, len(temperatures) - 4))
    total = 0.0
    for index in range(start, start + 4):
        weight = 1.0
        for other in range(start, start + 4):
            if other == index:
                continue
            weight *= (tc - temperatures[other]) / (temperatures[index] - temperatures[other])
        total += weight * WATER_HEAT_CAPACITY_REFERENCE[index][1]
    return total


def _insertion(values: list[float], target: float) -> int:
    position = 0
    while position < len(values) and values[position] < target:
        position += 1
    return position


def second_derivative_inverse_dielectric(
    temperature_c: float, pressure_atm: float = 1.0, step_k: float = 0.05
) -> float:
    """``(d2(1/eps_r)/dT2)_P`` in 1/K2, the Born function of the heat capacity.

    Central second difference of the Bradley-Pitzer correlation at fixed pressure.
    The step is in kelvin and is small enough for the truncation error to be below
    1e-12 while leaving the rounding error negligible.
    """

    centre = float(temperature_c)
    high = relative_dielectric_constant(centre + step_k, pressure_atm)
    low = relative_dielectric_constant(centre - step_k, pressure_atm)
    base = relative_dielectric_constant(centre, pressure_atm)
    return (1.0 / high - 2.0 / base + 1.0 / low) / (step_k * step_k)


def water_state(temperature_c: float, pressure_atm: float = 1.0) -> WaterState:
    """Evaluate every pure-water quantity the Pitzer model needs."""

    tc = float(temperature_c)
    pa = float(pressure_atm)
    if not math.isfinite(tc) or tc > _DENSITY_MAX_C:
        raise WaterPropertyError(
            f"temperature {temperature_c} degC is outside the 0-350 degC range of the pure-water correlations"
        )
    if not math.isfinite(pa) or pa <= 0.0:
        raise WaterPropertyError(f"pressure must be a positive finite value in atm, got {pressure_atm!r}")

    rho, kappa = pure_water_density_g_cm3(tc, pa)
    eps_r = relative_dielectric_constant(tc, pa)
    temperature_k = tc + 273.15

    # qe^2 / (eps_r * kB * T) = 1.671008e-3 / (eps_r * T) [cm]
    bjerrum = 1.671008e-3 / (eps_r * temperature_k)
    debye_kappa = math.sqrt(8.0 * PI * AVOGADRO * bjerrum * rho / 1e3)

    coef = _BRADLEY_PITZER
    c = coef["u4"] + coef["u5"] / (coef["u6"] + temperature_k)
    b = coef["u7"] + coef["u8"] / temperature_k + coef["u9"] * temperature_k
    pb = pa * 1.01325

    a_phi = debye_kappa * bjerrum / 6.0
    a_volume = (
        debye_kappa
        * bjerrum
        * R_LITER_ATM
        * 1e3
        * temperature_k
        * (c / (b + pb) * 1.01325 / eps_r - kappa / 3.0)
    )
    # Born functions, same expressions as ``calc_dielectrics``.  ``q_born`` carries
    # the 41.84004 factor that turns the dielectric derivative into cm3/mol per
    # cal/mol of Born coefficient.
    z_born = (-1.0 / eps_r + 1.0) * 41.84004
    q_born = c / (b + pb) / eps_r / eps_r * 41.84004
    born_cp = second_derivative_inverse_dielectric(tc, pa)
    return WaterState(
        temperature_c=tc,
        pressure_atm=pa,
        density_g_cm3=rho,
        dielectric_constant=eps_r,
        compressibility_per_atm=kappa,
        a_phi=a_phi,
        a_volume=a_volume,
        bjerrum_cm=bjerrum,
        debye_kappa_per_cm=debye_kappa,
        z_born=z_born,
        q_born=q_born,
        born_cp=born_cp,
    )
