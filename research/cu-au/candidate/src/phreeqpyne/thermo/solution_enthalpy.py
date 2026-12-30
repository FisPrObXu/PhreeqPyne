"""Solution enthalpy and heat capacity on the validated Pitzer/HKF framework.

Implements Eqs. (7)-(21) of Lach et al. (2016) on top of the modules that are
already validated against the reference engines:

* the Pitzer activity model (:mod:`phreeqpyne.thermo.pitzer_activity`), whose
  interaction parameters use the nine-coefficient temperature function;
* the pure-water properties (:mod:`phreeqpyne.thermo.water_properties`);
* the HKF standard-state properties (:mod:`phreeqpyne.thermo.solution_density`).

The two quantities are obtained from the *same* excess Gibbs energy:

``L_phi = R T^2 [ dphi/dT - sum_i x_i dln(gamma_i)/dT ]``            (relative enthalpy)

``Cp_phi = sum_i x_i Cp0_i + dL_phi/dT``                              (apparent heat capacity)

``cp = (1000 cp_w + Cp_phi sum_i m_i) / (1000 + sum_i m_i M_i)``      (Eq. 21)

The first expression is the exact counterpart of the volume relation used for the
density: ``V_phi - sum x_i V0_i = R T [sum x_i dln(gamma_i)/dP - dphi/dP]``, with
``H_i - H0_i = -R T^2 dln(gamma_i)/dT`` and the solvent term
``n_w (H_w - H0_w) = +R T^2 d(phi sum m)/dT``.  Both therefore share one
thermodynamic potential instead of four independently fitted formulas.

Temperature derivatives
-----------------------
The derivatives of the interaction parameters are analytic
(:func:`phreeqpyne.thermo.pitzer_temperature.temperature_derivative` and
``temperature_second_derivative``).  The derivatives of ``ln gamma`` and ``phi``
that also involve the Debye-Hueckel term are evaluated with central differences in
temperature at fixed composition and pressure; the step-size convergence is an
acceptance test, and the analytic parameter derivatives are cross-checked against
finite differences of the parameter functions themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .pitzer_activity import evaluate_pitzer_activity
from .pitzer_parameters import PitzerDatabase
from .solution_density import standard_heat_capacity_j_per_mol_k
from .species_parameters import SpeciesEntry
from .water_properties import pure_water_heat_capacity_j_per_g_k, water_state

#: Molar gas constant in J/(mol K).
R_J_PER_MOL_K = 8.314462618

#: Default temperature step (K) of the central differences in the acceptance runs.
DEFAULT_TEMPERATURE_STEP_K = 0.05


class EnthalpyModelError(RuntimeError):
    """Raised when an enthalpy or heat-capacity term cannot be evaluated."""


@dataclass(frozen=True, slots=True)
class EnthalpyLedger:
    """Every term of the enthalpy and heat-capacity chain, with its unit."""

    temperature_k: float
    pressure_atm: float
    sum_molality: float
    solute_mass_g_per_kg_water: float
    dphi_dt_per_k: float
    sum_x_dln_gamma_dt_per_k: float
    relative_enthalpy_j_per_mol: float
    d_relative_enthalpy_dt_j_per_mol_k: float
    standard_heat_capacity_j_per_mol_k: float
    apparent_heat_capacity_j_per_mol_k: float
    water_heat_capacity_j_per_g_k: float
    mass_heat_capacity_j_per_g_k: float
    standard_by_species: dict[str, float] = field(default_factory=dict)
    details: dict[str, float] = field(default_factory=dict)


def _temperature_derivatives(
    database: PitzerDatabase,
    molalities: dict[str, float],
    temperature_c: float,
    pressure_atm: float,
    step_k: float,
) -> tuple[float, dict[str, float], float, dict[str, float]]:
    """``dphi/dT``, ``dln(gamma_i)/dT``, ``d2phi/dT2`` and ``d2ln(gamma_i)/dT2``.

    Central differences at fixed composition and pressure.  The second derivative
    uses the five-point stencil ``(-f(+2h) + 16 f(+h) - 30 f(0) + 16 f(-h) - f(-2h)) /
    12h^2``, whose truncation error is ``O(h^4)``.
    """

    if step_k <= 0.0:
        raise EnthalpyModelError(f"temperature step must be positive, got {step_k!r}")

    def state(offset: float):
        result = evaluate_pitzer_activity(
            database,
            molalities,
            temperature_c=temperature_c + offset,
            pressure_atm=pressure_atm,
        )
        return result.osmotic_coefficient, result.ln_gamma

    phi_plus, gamma_plus = state(step_k)
    phi_minus, gamma_minus = state(-step_k)
    d_phi = (phi_plus - phi_minus) / (2.0 * step_k)
    d_gamma = {
        name: (gamma_plus[name] - gamma_minus[name]) / (2.0 * step_k) for name in molalities
    }

    phi_0, gamma_0 = state(0.0)
    phi_2p, gamma_2p = state(2.0 * step_k)
    phi_2m, gamma_2m = state(-2.0 * step_k)
    d2_phi = (-phi_2p + 16.0 * phi_plus - 30.0 * phi_0 + 16.0 * phi_minus - phi_2m) / (
        12.0 * step_k * step_k
    )
    d2_gamma = {
        name: (
            -gamma_2p[name]
            + 16.0 * gamma_plus[name]
            - 30.0 * gamma_0[name]
            + 16.0 * gamma_minus[name]
            - gamma_2m[name]
        )
        / (12.0 * step_k * step_k)
        for name in molalities
    }
    return d_phi, d_gamma, d2_phi, d2_gamma


def enthalpy_ledger(
    database: PitzerDatabase,
    molalities: dict[str, float],
    species: dict[str, SpeciesEntry],
    molar_masses: dict[str, float],
    *,
    temperature_c: float,
    pressure_atm: float,
    step_k: float = DEFAULT_TEMPERATURE_STEP_K,
) -> EnthalpyLedger:
    """Evaluate the relative enthalpy and the heat capacities of one solution state."""

    total = sum(molalities.values())
    if total <= 0.0:
        raise EnthalpyModelError("no species with a positive molality were supplied")
    fractions = {name: molality / total for name, molality in molalities.items()}

    d_phi, d_gamma, d2_phi, d2_gamma = _temperature_derivatives(
        database, molalities, temperature_c, pressure_atm, step_k
    )
    weighted_d_gamma = sum(fractions[name] * d_gamma[name] for name in molalities)
    weighted_d2_gamma = sum(fractions[name] * d2_gamma[name] for name in molalities)

    temperature_k = temperature_c + 273.15
    rt2 = R_J_PER_MOL_K * temperature_k * temperature_k

    relative_enthalpy = rt2 * (d_phi - weighted_d_gamma)
    d_relative_enthalpy = 2.0 * R_J_PER_MOL_K * temperature_k * (d_phi - weighted_d_gamma) + rt2 * (
        d2_phi - weighted_d2_gamma
    )

    state = water_state(temperature_c, pressure_atm)
    pressure_bar = pressure_atm * 1.01325
    standard_by_species: dict[str, float] = {}
    weighted_cp0 = 0.0
    for name, molality in molalities.items():
        entry = species.get(name)
        if entry is None or entry.hkf is None:
            raise EnthalpyModelError(f"species {name!r} has no -HKF record; its heat capacity is unknown")
        value = standard_heat_capacity_j_per_mol_k(entry.hkf, temperature_k, pressure_bar, state.born_cp)
        standard_by_species[name] = value
        weighted_cp0 += fractions[name] * value

    apparent_cp = weighted_cp0 + d_relative_enthalpy

    solute_mass = sum(molality * molar_masses[name] for name, molality in molalities.items())
    water_cp = pure_water_heat_capacity_j_per_g_k(temperature_c, pressure_atm)
    mass_cp = (1000.0 * water_cp + apparent_cp * total) / (1000.0 + solute_mass)

    return EnthalpyLedger(
        temperature_k=temperature_k,
        pressure_atm=pressure_atm,
        sum_molality=total,
        solute_mass_g_per_kg_water=solute_mass,
        dphi_dt_per_k=d_phi,
        sum_x_dln_gamma_dt_per_k=weighted_d_gamma,
        relative_enthalpy_j_per_mol=relative_enthalpy,
        d_relative_enthalpy_dt_j_per_mol_k=d_relative_enthalpy,
        standard_heat_capacity_j_per_mol_k=weighted_cp0,
        apparent_heat_capacity_j_per_mol_k=apparent_cp,
        water_heat_capacity_j_per_g_k=water_cp,
        mass_heat_capacity_j_per_g_k=mass_cp,
        standard_by_species=standard_by_species,
        details={
            "d2phi_dt2_per_k2": d2_phi,
            "sum_x_d2ln_gamma_dt2_per_k2": weighted_d2_gamma,
            "rt2_j_k_per_mol": rt2,
        },
    )
