"""The Pitzer ion-interaction activity model, evaluated from a declared database.

Scope
-----
This module evaluates the *complete* Pitzer activity model for an aqueous
solution whose free-species molalities are known:

* the Debye-Hueckel long-range term ``A_phi(T)`` from the pure-water dielectric
  constant (:mod:`phreeqpyne.thermo.water_properties`);
* the binary virial coefficients ``B = B0 + B1 g(alpha1 sqrt(I)) + B2 g(alpha2 sqrt(I))``
  and the triplet ``C0`` term;
* the like-charge ``THETA`` and triple-interaction ``PSI`` parameters, including
  the higher-order electrostatic ``E_THETA`` term that the reference
  implementation generates for every unlike-charge pair of same-sign ions;
* the osmotic coefficient and the water activity.

The equations, the ionic-strength functions and every combinatorial factor are
transcribed from the pinned official PHREEQC implementation
(``src/pitzer.cpp``: ``Phreeqc::pitzer``, ``G``, ``GP``, ``ETHETAS``), because the
same database keywords carry different *parameter* semantics in the two dialects
while the *model equations* are shared.

What is deliberately not here
-----------------------------
Speciation.  The caller must supply free species molalities; this module never
assumes that an analytical concentration equals a free-ion molality, and it does
not implement mass-action or mass-balance solving.

Dialect handling
----------------
The parameter *values* are produced with the dialect's own temperature function:
the nine-coefficient absolute-temperature form of PhreeSCALE or the six-coefficient
deviation form of standard PHREEQC.  A dialect must be declared; there is no
inference from coefficient counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from .dialect import ThermodynamicDialect
from .pitzer_parameters import PitzerDatabase, PitzerDatabaseError, PitzerRecord, species_charge
from .pitzer_temperature import (
    COEFFICIENT_COUNT,
    STANDARD_COEFFICIENT_COUNT,
    standard_value,
    temperature_value,
    validate_temperature,
    volumetric_value,
)
from .water_properties import WaterState, water_state

#: Volumetric counterpart of each thermal parameter family (Lach et al., 2016, Eq. 30).
_VOLUME_FAMILY = {"B0": "B0V", "B1": "B1V", "B2": "B2V", "C0": "C0V"}

#: Universal Pitzer parameter b (kg/mol)^0.5 in the Debye-Hueckel term.
PITZER_B = 1.2

#: Molar mass of water in g/mol, exactly as used by the reference implementation.
WATER_MOLAR_MASS = 55.50837

#: Charges above this magnitude are not supported by the alpha-default rules.
_EPS = 1.0e-8


class ActivityModelError(RuntimeError):
    """Raised when the activity model cannot be evaluated without guessing."""


@dataclass(frozen=True, slots=True)
class InteractionTerm:
    """One evaluated interaction parameter, kept for traceability."""

    family: str
    species: tuple[str, ...]
    value: float
    alpha: float | None = None


@dataclass(slots=True)
class ActivityResult:
    """Activity model output for one solution at one temperature and pressure."""

    temperature_k: float
    pressure_atm: float
    ionic_strength: float
    sum_molality: float
    big_z: float
    a_phi: float
    a_phi_source: str
    osmotic_coefficient: float
    water_activity: float
    ln_gamma: dict[str, float]
    terms: list[InteractionTerm] = field(default_factory=list)
    rejected_records: tuple[str, ...] = ()
    etheta_pairs: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)

    def log10_gamma(self) -> dict[str, float]:
        return {name: value / math.log(10.0) for name, value in self.ln_gamma.items()}

    def gamma(self) -> dict[str, float]:
        return {name: math.exp(value) for name, value in self.ln_gamma.items()}

    def activities(self, molalities: Mapping[str, float]) -> dict[str, float]:
        """Activities of the supplied species, ``a = gamma * m``."""

        return {name: math.exp(self.ln_gamma[name]) * float(molality) for name, molality in molalities.items()}

    def to_dict(self) -> dict[str, object]:
        return {
            "temperature_k": self.temperature_k,
            "pressure_atm": self.pressure_atm,
            "ionic_strength": self.ionic_strength,
            "sum_molality": self.sum_molality,
            "big_z": self.big_z,
            "a_phi": self.a_phi,
            "a_phi_source": self.a_phi_source,
            "osmotic_coefficient": self.osmotic_coefficient,
            "water_activity": self.water_activity,
            "ln_gamma": dict(sorted(self.ln_gamma.items())),
            "log10_gamma": dict(sorted(self.log10_gamma().items())),
            "gamma": dict(sorted(self.gamma().items())),
            "etheta_pairs": {f"{a}|{b}": list(v) for (a, b), v in sorted(self.etheta_pairs.items())},
            "rejected_records": list(self.rejected_records),
            "terms": [
                {
                    "family": term.family,
                    "species": list(term.species),
                    "value": term.value,
                    **({"alpha": term.alpha} if term.alpha is not None else {}),
                }
                for term in self.terms
            ],
        }


# --------------------------------------------------------------------------
# Ionic-strength functions of the reference implementation
# --------------------------------------------------------------------------


def g_function(y: float) -> float:
    """``g(y) = 2(1 - (1+y)exp(-y)) / y^2``, zero at ``y = 0`` as in the source."""

    if y == 0.0:
        return 0.0
    return 2.0 * (1.0 - (1.0 + y) * math.exp(-y)) / (y * y)


def gp_function(y: float) -> float:
    """``y g'(y) / 2``: the ionic-strength derivative used in the ``F`` term."""

    if y == 0.0:
        return 0.0
    return -2.0 * (1.0 - (1.0 + y + y * y / 2.0) * math.exp(-y)) / (y * y)


_AKX: tuple[float, ...] = (
    1.925154014814667e0,
    -0.060076477753119e0,
    -0.029779077456514e0,
    -0.007299499690937e0,
    0.000388260636404e0,
    0.000636874599598e0,
    0.000036583601823e0,
    -0.000045036975204e0,
    -0.000004537895710e0,
    0.000002937706971e0,
    0.000000396566462e0,
    -0.000000202099617e0,
    -0.000000025267769e0,
    0.000000013522610e0,
    0.000000001229405e0,
    -0.000000000821969e0,
    -0.000000000050847e0,
    0.000000000046333e0,
    0.000000000001943e0,
    -0.000000000002563e0,
    -0.000000000010991e0,
    0.628023320520852e0,
    0.462762985338493e0,
    0.150044637187895e0,
    -0.028796057604906e0,
    -0.036552745910311e0,
    -0.001668087945272e0,
    0.006519840398744e0,
    0.001130378079086e0,
    -0.000887171310131e0,
    -0.000242107641309e0,
    0.000087294451594e0,
    0.000034682122751e0,
    -0.000004583768938e0,
    -0.000003548684306e0,
    -0.000000250453880e0,
    0.000000216991779e0,
    0.000000080779570e0,
    0.000000004558555e0,
    -0.000000006944757e0,
    -0.000000002849257e0,
    0.000000000237816e0,
)


def _etheta_params(x: float) -> tuple[float, float]:
    """Chebyshev approximation of the ``J0``/``J1`` integrals (``ETHETA_PARAMS``)."""

    if x <= 1.0:
        pow_x = x**0.2
        z = 4.0 * pow_x - 2.0
        dz = 0.8 * pow_x / 2.0
        offset = 0
    else:
        pow_x = x**-0.1
        z = (40.0 * pow_x - 22.0) / 9.0
        dz = -4.0 * pow_x / 18.0
        offset = 21

    ak = _AKX[offset : offset + 21]
    bk = [0.0] * 21
    dk = [0.0] * 21
    bk[20] = ak[20]
    bk[19] = z * ak[20] + ak[19]
    dk[19] = ak[20]
    for index in range(18, -1, -1):
        bk[index] = z * bk[index + 1] - bk[index + 2] + ak[index]
        dk[index] = bk[index + 1] + z * dk[index + 1] - dk[index + 2]

    jay = x / 4.0 - 1.0 + 0.5 * (bk[0] - bk[2])
    jprime = x * 0.25 + dz * (dk[0] - dk[2])
    return jay, jprime


def etheta_values(charge_j: float, charge_k: float, ionic_strength: float, a_phi: float) -> tuple[float, float]:
    """Higher-order electrostatic term for a pair of same-sign ions.

    Returns ``(etheta, ethetap)``; both are zero for equal charges, which is the
    reason the term only matters in mixed-valence solutions.
    """

    if abs(charge_j - charge_k) <= _EPS or ionic_strength <= 0.0:
        return 0.0, 0.0
    xcon = 6.0 * a_phi * math.sqrt(ionic_strength)
    zz = charge_j * charge_k
    x_jk = xcon * zz
    x_jj = xcon * charge_j * charge_j
    x_kk = xcon * charge_k * charge_k
    jay_jk, jp_jk = _etheta_params(x_jk)
    jay_jj, jp_jj = _etheta_params(x_jj)
    jay_kk, jp_kk = _etheta_params(x_kk)
    etheta = zz * (jay_jk - jay_jj / 2.0 - jay_kk / 2.0) / (4.0 * ionic_strength)
    ethetap = zz * (jp_jk - jp_jj / 2.0 - jp_kk / 2.0) / (8.0 * ionic_strength * ionic_strength) - etheta / ionic_strength
    return etheta, ethetap


# --------------------------------------------------------------------------
# Parameter evaluation
# --------------------------------------------------------------------------


def _record_value(record: PitzerRecord, temperature_k: float, dialect: ThermodynamicDialect) -> float:
    if dialect is ThermodynamicDialect.PHREESCALE_2016:
        return temperature_value(record.padded(COEFFICIENT_COUNT), temperature_k)
    return standard_value(record.coefficients, temperature_k)


def _find_pair(database: PitzerDatabase, family: str, first: str, second: str) -> PitzerRecord | None:
    record = database.lookup(family, (first, second))
    if record is None:
        record = database.lookup(family, (second, first))
    return record


def _alpha_defaults(charge_a: float, charge_b: float) -> tuple[float, float]:
    """``alpha1``/``alpha2`` defaults of the reference implementation."""

    za, zb = abs(charge_a), abs(charge_b)
    if abs(za - 1.0) <= _EPS or abs(zb - 1.0) <= _EPS:
        order = 1
    elif abs(za - 2.0) <= _EPS and abs(zb - 2.0) <= _EPS:
        order = 2
    else:
        order = 3
    alpha1 = 1.4 if order == 2 else 2.0
    alpha2 = 50.0 if order == 3 else 12.0
    return alpha1, alpha2


def evaluate_pitzer_activity(
    database: PitzerDatabase,
    molalities: Mapping[str, float],
    *,
    temperature_c: float,
    pressure_atm: float = 1.0,
    dialect: ThermodynamicDialect = ThermodynamicDialect.PHREESCALE_2016,
    include_etheta: bool = True,
    volume_terms: bool = False,
    a_phi_override: float | None = None,
) -> ActivityResult:
    """Evaluate the complete Pitzer activity model for free-species molalities.

    Parameters
    ----------
    molalities
        Free species molalities in mol/kg water, keyed by the database species
        name.  Zero and negative entries are ignored; species that the model
        cannot charge-balance-independent classify raise.
    temperature_c, pressure_atm
        State of the solution.  Pressure is in atm to match the reference
        implementation (1.58 bar = 1.5591 atm).
    dialect
        Declared parameter semantics.
    include_etheta
        Include the higher-order electrostatic term.  It is part of the reference
        implementation and only acts on unlike-charge pairs of same-sign ions, so
        it affects mixed-valence solutions such as the 2017 Na-K-Ca-Mg-Cl case.
    volume_terms
        Add the volumetric interaction parameters to their thermal counterparts with
        the linear pressure dependence of Eq. (30), ``Y(P) = Y(T) + Y_V(T,P) P``.
        The model is then the one whose pressure derivative is the Pitzer excess
        volume; the parameter values themselves change, so this mode must only be
        used to take that derivative (see
        :func:`phreeqpyne.thermo.solution_density.apparent_molar_volume`).
    """

    temperature_k = validate_temperature(temperature_c + 273.15) if dialect is ThermodynamicDialect.PHREESCALE_2016 else temperature_c + 273.15
    state: WaterState = water_state(temperature_c, pressure_atm)

    concentrations: dict[str, float] = {}
    for name, value in molalities.items():
        amount = float(value)
        if not math.isfinite(amount):
            raise ActivityModelError(f"molality of {name!r} is not finite: {value!r}")
        if amount < 0.0:
            raise ActivityModelError(f"molality of {name!r} is negative: {value!r}")
        if amount > 0.0:
            concentrations[str(name)] = amount
    if not concentrations:
        raise ActivityModelError("no species with a positive molality were supplied")

    try:
        charges = {name: species_charge(name) for name in concentrations}
    except PitzerDatabaseError as error:
        raise ActivityModelError(str(error)) from error
    total = sum(concentrations.values())
    ionic_strength = 0.5 * sum(m * charges[name] ** 2 for name, m in concentrations.items())
    big_z = sum(m * abs(charges[name]) for name, m in concentrations.items())

    a_phi_record = database.lookup("APHI", ())
    if a_phi_override is not None:
        a_phi = float(a_phi_override)
        a_phi_source = "caller override"
    elif a_phi_record is not None and len(a_phi_record.coefficients) >= 1:
        a_phi = _record_value(a_phi_record, temperature_k, dialect)
        a_phi_source = "database -Aphi record"
    else:
        a_phi = state.a_phi
        a_phi_source = "pure-water dielectric constant (Bradley and Pitzer 1979)"

    root_i = math.sqrt(ionic_strength)
    b_dh = PITZER_B * root_i
    f_term = -a_phi * (root_i / (1.0 + b_dh) + 2.0 * math.log(1.0 + b_dh) / PITZER_B)
    osmot = -a_phi * ionic_strength**1.5 / (1.0 + b_dh)
    csum = 0.0
    ln_gamma = {name: 0.0 for name in concentrations}
    terms: list[InteractionTerm] = []
    rejected: list[str] = []

    cations = [name for name in concentrations if charges[name] > 0.0]
    anions = [name for name in concentrations if charges[name] < 0.0]

    pressure_bar = pressure_atm * 1.01325

    def value_of(family: str, record: PitzerRecord) -> float:
        """Parameter value, optionally with its volumetric counterpart added."""

        base = _record_value(record, temperature_k, dialect)
        if not volume_terms:
            return base
        volume_family = _VOLUME_FAMILY.get(family)
        if volume_family is None or len(record.species) != 2:
            return base
        volume_record = _find_pair(database, volume_family, record.species[0], record.species[1])
        if volume_record is None:
            return base
        return base + volumetric_value(volume_record.coefficients, temperature_k, pressure_bar) * pressure_bar

    # --- binary cation-anion terms -----------------------------------------
    for cation in cations:
        for anion in anions:
            z_c, z_a = charges[cation], charges[anion]
            alpha1, alpha2 = _alpha_defaults(z_c, z_a)
            alpha_record = _find_pair(database, "ALPHA", cation, anion)
            if alpha_record is not None and len(alpha_record.coefficients) >= 2:
                alpha1, alpha2 = alpha_record.coefficients[0], alpha_record.coefficients[1]
            m_c, m_a = concentrations[cation], concentrations[anion]

            b0_record = _find_pair(database, "B0", cation, anion)
            b1_record = _find_pair(database, "B1", cation, anion)
            b2_record = _find_pair(database, "B2", cation, anion)
            c0_record = _find_pair(database, "C0", cation, anion)

            if b0_record is not None:
                value = value_of("B0", b0_record)
                ln_gamma[cation] += 2.0 * m_a * value
                ln_gamma[anion] += 2.0 * m_c * value
                osmot += m_c * m_a * value
                terms.append(InteractionTerm("B0", (cation, anion), value))

            for family, record, alpha in (
                ("B1", b1_record, alpha1),
                ("B2", b2_record, alpha2),
            ):
                if record is None:
                    continue
                value = value_of(family, record)
                if value == 0.0:
                    terms.append(InteractionTerm(family, (cation, anion), value, alpha))
                    continue
                y = alpha * root_i
                f_term += m_c * m_a * value * gp_function(y) / ionic_strength if ionic_strength > 0.0 else 0.0
                ln_gamma[cation] += 2.0 * m_a * value * g_function(y)
                ln_gamma[anion] += 2.0 * m_c * value * g_function(y)
                osmot += m_c * m_a * value * math.exp(-y)
                terms.append(InteractionTerm(family, (cation, anion), value, alpha))

            if c0_record is not None:
                value = value_of("C0", c0_record)
                scale = 2.0 * math.sqrt(abs(z_c * z_a))
                csum += m_c * m_a * value / scale
                ln_gamma[cation] += m_a * big_z * value / scale
                ln_gamma[anion] += m_c * big_z * value / scale
                osmot += m_c * m_a * big_z * value / scale
                terms.append(InteractionTerm("C0", (cation, anion), value))

    # --- like-charge THETA, triple interactions PSI, electrostatic E_THETA ---
    for family in ("THETA",):
        for record in database.family(family):
            if len(record.species) < 2:
                rejected.append(f"{family} record without two species: {record.species}")
                continue
            if len(record.species) > 2:
                rejected.append(
                    "THETA record carries "
                    f"{len(record.species)} species tokens {record.species}; the reference "
                    "implementation reads exactly two species and discards the record, so it is "
                    "not applied here (see the database-anomaly note in the case report)"
                )
                continue
            first, second = record.species
            if first not in concentrations or second not in concentrations:
                continue
            value = value_of(family, record)
            m_first, m_second = concentrations[first], concentrations[second]
            ln_gamma[first] += 2.0 * m_second * value
            ln_gamma[second] += 2.0 * m_first * value
            osmot += m_first * m_second * value
            terms.append(InteractionTerm(family, (first, second), value))

    for record in database.family("PSI"):
        if len(record.species) != 3:
            rejected.append(f"PSI record does not name three species: {record.species}")
            continue
        first, second, third = record.species
        if not {first, second, third} <= set(concentrations):
            continue
        value = value_of("PSI", record)
        amounts = [concentrations[first], concentrations[second], concentrations[third]]
        ln_gamma[first] += amounts[1] * amounts[2] * value
        ln_gamma[second] += amounts[0] * amounts[2] * value
        ln_gamma[third] += amounts[0] * amounts[1] * value
        osmot += amounts[0] * amounts[1] * amounts[2] * value
        # The family is the one the record belongs to, not the loop variable left
        # behind by the preceding THETA block: the ledger must name each record.
        terms.append(InteractionTerm("PSI", (first, second, third), value))

    etheta_pairs: dict[tuple[str, str], tuple[float, float]] = {}
    if include_etheta:
        for group in (cations, anions):
            for index, first in enumerate(group):
                for second in group[index + 1 :]:
                    etheta, ethetap = etheta_values(charges[first], charges[second], ionic_strength, a_phi)
                    if etheta == 0.0 and ethetap == 0.0:
                        continue
                    m_first, m_second = concentrations[first], concentrations[second]
                    ln_gamma[first] += 2.0 * m_second * etheta
                    ln_gamma[second] += 2.0 * m_first * etheta
                    f_term += m_first * m_second * ethetap
                    osmot += m_first * m_second * (etheta + ionic_strength * ethetap)
                    etheta_pairs[(first, second)] = (etheta, ethetap)

    # --- long-range term and the c-sum contribution -------------------------
    for name in concentrations:
        charge = charges[name]
        ln_gamma[name] += charge * charge * f_term + abs(charge) * csum

    cosmot = 1.0 + 2.0 * osmot / total if total > 0.0 else 1.0
    water_activity = math.exp(-total * cosmot / WATER_MOLAR_MASS)

    return ActivityResult(
        temperature_k=temperature_k,
        pressure_atm=pressure_atm,
        ionic_strength=ionic_strength,
        sum_molality=total,
        big_z=big_z,
        a_phi=a_phi,
        a_phi_source=a_phi_source,
        osmotic_coefficient=cosmot,
        water_activity=water_activity,
        ln_gamma=ln_gamma,
        terms=terms,
        rejected_records=tuple(rejected),
        etheta_pairs=etheta_pairs,
    )


def mean_activity_coefficient(result: ActivityResult, stoich: Mapping[str, float]) -> float:
    """Stoichiometric mean activity coefficient from per-species ``ln gamma``.

    ``ln gamma_+- = (1/sum nu) * sum nu_i ln gamma_i``.
    """

    total = sum(abs(value) for value in stoich.values())
    if total <= 0.0:
        raise ActivityModelError("stoichiometry must contain at least one non-zero entry")
    accumulated = 0.0
    for name, nu in stoich.items():
        if name not in result.ln_gamma:
            raise ActivityModelError(f"species {name!r} is not part of the evaluated solution")
        accumulated += abs(nu) * result.ln_gamma[name]
    return math.exp(accumulated / total)
