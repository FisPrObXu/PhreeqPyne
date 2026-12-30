"""Standard-state volumes, Pitzer excess volume and solution density.

Chain implemented here (Lach et al., 2016, Eqs. 27-32):

1. **Standard partial molar volume at infinite dilution** from the eight-number
   ``-HKF`` record of a species::

       V0 = 10 * [a1 + a2/(2600 + P_bar) + (a3 + a4/(2600 + P_bar))/(T - 228)]
            - w * Q_born / 4.184

   ``a1..a4`` are the Supercrit92 coefficients, ``w`` the Born coefficient and
   ``Q_born`` the Born function of water (already carrying the 41.84004 factor of
   ``calc_dielectrics``).  The factor 10 is exact: 1 J/(mol bar) = 10 cm3/mol, and
   4.184 converts the Born term from cal/mol to J/mol.  Both factors were verified
   against the volumetric standard states printed by the historical program (see
   ``docs/icdr/P5_PHREESCALE_VOLUME_CN.md``), not fitted.

2. **Pitzer excess volume** from the pressure derivative of the excess Gibbs
   energy.  Because the excess Gibbs energy is linear in every interaction
   parameter, ``dV_ex/dP`` contributions are obtained by evaluating the *same*
   activity model twice, once with the volumetric interaction parameters in place
   of the thermal ones.  :func:`excess_apparent_molar_volume` does this by central
   differences in pressure on the validated model; no separate transcription of
   Eq. (27) is needed and no factor can be lost.

3. **Apparent molar volume**::

       V_phi = (sum_i m_i V0_i + R T sum_i m_i dln(gamma_i)/dP) / sum_i m_i

4. **Density** (Eq. 32)::

       rho = (1000 + sum_i m_i M_i) / (V_phi sum_i m_i + 1e6/rho_w[kg/m3])
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .pitzer_activity import ActivityModelError, evaluate_pitzer_activity
from .pitzer_parameters import PitzerDatabase
from .species_parameters import HkfParameters, SpeciesEntry
from .water_properties import WaterState, water_state

#: 1 J/(mol bar) expressed in cm3/mol.
J_PER_MOL_BAR_TO_CM3_PER_MOL = 10.0

#: cal -> J, used to put the Born coefficient on the same energy scale as a1..a4.
CAL_TO_J = 4.184

#: Molar gas constant in cm3 bar / (mol K), the unit system of the volume equations.
R_CM3_BAR_PER_MOL_K = 83.14472

#: 1 atm expressed in bar.
BAR_PER_ATM = 1.01325

#: Reference pressure of the Supercrit92 volume equation (bar).
SUPCRIT_REFERENCE_PRESSURE_BAR = 2600.0

#: Temperature offset of the Supercrit92 volume equation (K): ``T - 228``.
SUPCRIT_TEMPERATURE_OFFSET_K = 228.0


class VolumeModelError(RuntimeError):
    """Raised when a standard-state volume cannot be evaluated."""


@dataclass(frozen=True, slots=True)
class ApparentMolarVolume:
    """Volume ledger for one solution state, all values in cm3/mol."""

    temperature_c: float
    pressure_bar: float
    standard_volume: float
    excess_volume: float
    apparent_molar_volume: float
    standard_by_species: dict[str, float]
    excess_by_species: dict[str, float]
    q_born: float
    water_density_g_cm3: float


def standard_molar_volume_cm3_per_mol(
    hkf: HkfParameters,
    temperature_k: float,
    pressure_bar: float,
    q_born: float,
) -> float:
    """``V0_i(T, P)`` from the Supercrit92/HKF expression, in cm3/mol."""

    if not math.isfinite(temperature_k) or temperature_k <= SUPCRIT_TEMPERATURE_OFFSET_K:
        raise VolumeModelError(
            f"temperature {temperature_k} K is at or below the {SUPCRIT_TEMPERATURE_OFFSET_K} K "
            "singularity of the Supercrit92 volume equation"
        )
    pb = SUPCRIT_REFERENCE_PRESSURE_BAR + float(pressure_bar)
    tk = temperature_k - SUPCRIT_TEMPERATURE_OFFSET_K
    polynomial = hkf.a1 + hkf.a2 / pb + (hkf.a3 + hkf.a4 / pb) / tk
    return J_PER_MOL_BAR_TO_CM3_PER_MOL * polynomial - hkf.w * q_born / CAL_TO_J


def standard_heat_capacity_j_per_mol_k(
    hkf: HkfParameters,
    temperature_k: float,
    pressure_bar: float,
    born_cp: float,
) -> float:
    """Standard partial molar heat capacity at infinite dilution, J/(mol K).

    ``Cp0 = c1 + c2/(T-228)^2 - (2T/(T-228)^3)(a3 + a4/(2600+P))
             - w T (d2(1/eps)/dT2)``

    The Born term uses the second temperature derivative of ``1/eps`` of pure water
    and is evaluated from the same Bradley-Pitzer correlation as the dielectric
    constant, not fitted.  This reproduces the ``CPSTAN`` values printed by the
    historical program to better than 0.06 J/(mol K) for the 2017 solution but not
    exactly; the remaining systematic residual is an open item.
    """

    pb = SUPCRIT_REFERENCE_PRESSURE_BAR + float(pressure_bar)
    tk = temperature_k - SUPCRIT_TEMPERATURE_OFFSET_K
    if tk <= 0.0:
        raise VolumeModelError("the heat-capacity expression is singular at T = 228 K")
    return (
        hkf.c1
        + hkf.c2 / (tk * tk)
        - (2.0 * temperature_k / (tk**3)) * (hkf.a3 + hkf.a4 / pb)
        - hkf.w * temperature_k * born_cp
    )


def excess_apparent_molar_volume(
    database: PitzerDatabase,
    molalities: dict[str, float],
    *,
    temperature_c: float,
    pressure_atm: float,
    pressure_bar: float,
    step_bar: float = 0.01,
    include_etheta: bool = True,
) -> tuple[float, dict[str, float]]:
    """Pitzer excess contribution to ``V_phi`` and its per-species split.

    The apparent molar volume of a solute in a real solution is not the solute's
    partial molar excess volume: the solvent also changes its molar volume, and the
    definition of ``V_phi`` uses the **pure** solvent.  With
    ``ln a_w = -(sum m) phi / 55.50837`` and ``w_w = 55.50837 mol/kg`` this gives::

        V_phi - sum_i x_i V0_i = R T [ sum_i x_i dln(gamma_i)/dP - dphi/dP ]

    Both derivatives are taken on the validated activity model with the volumetric
    interaction parameters active.  For the Debye-Hueckel limiting law the bracket
    reduces to ``(2 A_V / 4 R T) sqrt(I)``, i.e. ``V_phi - V0 = (A_V/2) sqrt(I)`` for
    a 1:1 electrolyte, which is the classical Pitzer result.
    """

    total = sum(molalities.values())
    if total <= 0.0:
        raise VolumeModelError("no species with a positive molality were supplied")

    low = _model_state(database, molalities, temperature_c, pressure_atm - step_bar / BAR_PER_ATM, include_etheta)
    high = _model_state(database, molalities, temperature_c, pressure_atm + step_bar / BAR_PER_ATM, include_etheta)
    per_species: dict[str, float] = {}
    accumulated = 0.0
    rt = R_CM3_BAR_PER_MOL_K * (temperature_c + 273.15)
    for name, molality in molalities.items():
        derivative = (high["ln_gamma"][name] - low["ln_gamma"][name]) / (2.0 * step_bar)
        contribution = rt * derivative
        per_species[name] = contribution
        accumulated += molality * contribution
    accumulated /= total
    osmotic_derivative = (high["osmotic"] - low["osmotic"]) / (2.0 * step_bar)
    return accumulated - rt * osmotic_derivative, per_species


def _model_state(
    database: PitzerDatabase,
    molalities: dict[str, float],
    temperature_c: float,
    pressure_atm: float,
    include_etheta: bool = True,
) -> dict[str, object]:
    result = evaluate_pitzer_activity(
        database,
        molalities,
        temperature_c=temperature_c,
        pressure_atm=pressure_atm,
        volume_terms=True,
        include_etheta=include_etheta,
    )
    return {"ln_gamma": result.ln_gamma, "osmotic": result.osmotic_coefficient}


def _bar_of(pressure_atm: float) -> float:
    return float(pressure_atm) * BAR_PER_ATM


def apparent_molar_volume(
    database: PitzerDatabase,
    molalities: dict[str, float],
    species: dict[str, SpeciesEntry],
    *,
    temperature_c: float,
    pressure_atm: float,
) -> ApparentMolarVolume:
    """Build the full volume ledger for one solution state."""

    water: WaterState = water_state(temperature_c, pressure_atm)
    temperature_k = temperature_c + 273.15
    pressure_bar = _bar_of(pressure_atm)

    standard_by_species: dict[str, float] = {}
    total = 0.0
    weighted_standard = 0.0
    for name, molality in molalities.items():
        entry = species.get(name)
        if entry is None or entry.hkf is None:
            raise VolumeModelError(f"species {name!r} has no -HKF record; its standard volume is unknown")
        value = standard_molar_volume_cm3_per_mol(entry.hkf, temperature_k, pressure_bar, water.q_born)
        standard_by_species[name] = value
        total += molality
        weighted_standard += molality * value
    if total <= 0.0:
        raise VolumeModelError("no species with a positive molality were supplied")

    excess, excess_by_species = excess_apparent_molar_volume(
        database,
        molalities,
        temperature_c=temperature_c,
        pressure_atm=pressure_atm,
        pressure_bar=pressure_bar,
    )
    standard = weighted_standard / total
    return ApparentMolarVolume(
        temperature_c=temperature_c,
        pressure_bar=pressure_bar,
        standard_volume=standard,
        excess_volume=excess,
        apparent_molar_volume=standard + excess,
        standard_by_species=standard_by_species,
        excess_by_species=excess_by_species,
        q_born=water.q_born,
        water_density_g_cm3=water.density_g_cm3,
    )


def density_g_cm3(
    molalities: dict[str, float],
    molar_masses: dict[str, float],
    volume: ApparentMolarVolume,
) -> float:
    """Solution density from Eq. (32) of Lach et al. (2016).

    ``rho = (1000 + sum m_i M_i) / (V_phi sum m_i + 1e6/rho_w[kg/m3])``
    with ``m_i`` in mol/kg water, ``M_i`` in g/mol, ``V_phi`` in cm3/mol and the
    pure-water density converted to kg/m3.
    """

    solute_mass = 0.0
    total = 0.0
    for name, molality in molalities.items():
        if name not in molar_masses:
            raise VolumeModelError(f"no molar mass available for species {name!r}")
        solute_mass += molality * molar_masses[name]
        total += molality
    pure_water_kg_m3 = volume.water_density_g_cm3 * 1e3
    denominator = volume.apparent_molar_volume * total + 1.0e6 / pure_water_kg_m3
    if denominator <= 0.0:
        raise VolumeModelError(f"non-positive solution volume: {denominator!r}")
    return (1000.0 + solute_mass) / denominator
