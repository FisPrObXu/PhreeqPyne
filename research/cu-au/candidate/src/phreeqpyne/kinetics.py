"""Reaction-rate semantics shared by the PHREEQC RATES templates and the ICDR kernel.

The original PhreeqPyne templates encoded the temperature dependence as
``10^(PARM(5) - PARM(6)/TK)``.  With ``e_H = 66.2`` that expression treats the
activation energy as an *exponent divisor* and does not reproduce an Arrhenius
law relative to a reference temperature.

Two laws are supported and the choice is always explicit:

``legacy_v1``
    ``k(T) = 10^(logk - E/T)``.  Kept byte-for-byte for historical cases so that
    existing results are not silently changed.

``arrhenius_ref25c_v2``
    ``k(T) = 10^logk25 * exp(-1000*E_kJ/(R) * (1/T - 1/298.15))``.

At 240 degC (513.15 K) with ``E = 66.2 kJ/mol`` the temperature factors are
about ``0.743`` (legacy) and ``7.23e4`` (Arrhenius) -- a difference of five
orders of magnitude that is invisible unless the law is declared.

Area is equally explicit: ``area_m2`` is a total reactive area and
``specific_area_m2_per_kg`` must be multiplied by a mass.  The legacy ``sp_area``
field is interpreted as a total initial area (m2) and is flagged as such.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

RATE_LAW_LEGACY_V1: Final = "legacy_v1"
RATE_LAW_ARRHENIUS_V2: Final = "arrhenius_ref25c_v2"
SUPPORTED_RATE_LAWS: Final = (RATE_LAW_LEGACY_V1, RATE_LAW_ARRHENIUS_V2)
DEFAULT_RATE_LAW: Final = RATE_LAW_LEGACY_V1
"""Default for pre-existing transport/titration configurations.

New ICDR configurations must opt into :data:`RATE_LAW_ARRHENIUS_V2`; the default
only preserves the physics of already-published project cases.
"""

REFERENCE_TEMPERATURE_K: Final = 298.15
GAS_CONSTANT_J_PER_MOL_K: Final = 8.314462618


class KineticsConfigError(ValueError):
    """Raised when a kinetics configuration mixes incompatible units or semantics."""


def resolve_rate_law(value: str | None) -> str:
    """Return a validated rate-law identifier.

    ``None`` means the legacy law and is reported by
    :func:`audit_kinetics_config` so that callers can migrate deliberately.
    """

    if value is None or not str(value).strip():
        return DEFAULT_RATE_LAW
    key = str(value).strip().lower()
    if key not in SUPPORTED_RATE_LAWS:
        raise KineticsConfigError(
            f"Unknown rate_law {value!r}; supported values: {', '.join(SUPPORTED_RATE_LAWS)}"
        )
    return key


def temperature_factor(
    rate_law: str,
    activation_energy_kj_per_mol: float,
    temperature_k: float,
) -> float:
    """Return the temperature-dependent factor of the chosen rate law.

    For ``legacy_v1`` the factor is ``10^(-E/T)`` (i.e. what multiplies
    ``10^logk`` in the historical template).  For ``arrhenius_ref25c_v2`` it is
    ``exp(-1000*E/R * (1/T - 1/298.15))``.
    """

    law = resolve_rate_law(rate_law)
    temperature = float(temperature_k)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise KineticsConfigError(f"Temperature must be positive and finite, got {temperature_k!r}")
    energy = float(activation_energy_kj_per_mol)
    if not math.isfinite(energy):
        raise KineticsConfigError(f"Activation energy must be finite, got {activation_energy_kj_per_mol!r}")
    if law == RATE_LAW_LEGACY_V1:
        return 10.0 ** (-energy / temperature)
    return math.exp(-1000.0 * energy / GAS_CONSTANT_J_PER_MOL_K * (1.0 / temperature - 1.0 / REFERENCE_TEMPERATURE_K))


def rate_constant(
    rate_law: str,
    log_k_reference: float,
    activation_energy_kj_per_mol: float,
    temperature_k: float,
) -> float:
    """Return ``k(T)`` including the reference rate constant."""

    return 10.0 ** float(log_k_reference) * temperature_factor(
        rate_law, activation_energy_kj_per_mol, temperature_k
    )


def reactive_area_m2(
    *,
    area_m2: float | None = None,
    specific_area_m2_per_kg: float | None = None,
    solid_mass_kg: float | None = None,
    roughness_factor: float = 1.0,
) -> float:
    """Return the reactive area in m2 from exactly one area definition.

    Either a total area or a specific area plus the solid mass must be supplied.
    Supplying both, or neither, is an error: the previous templates multiplied a
    dimensionless roughness by an unspecified ``sp_area`` and could not be
    checked dimensionally.
    """

    if roughness_factor <= 0.0 or not math.isfinite(roughness_factor):
        raise KineticsConfigError(f"roughness_factor must be positive, got {roughness_factor!r}")
    if area_m2 is not None and specific_area_m2_per_kg is not None:
        raise KineticsConfigError(
            "Provide either area_m2 or specific_area_m2_per_kg, not both"
        )
    if area_m2 is not None:
        area = float(area_m2)
    elif specific_area_m2_per_kg is not None:
        if solid_mass_kg is None:
            raise KineticsConfigError(
                "specific_area_m2_per_kg requires solid_mass_kg to obtain an absolute area"
            )
        area = float(specific_area_m2_per_kg) * float(solid_mass_kg)
    else:
        raise KineticsConfigError("an area definition is required")
    if area < 0.0 or not math.isfinite(area):
        raise KineticsConfigError(f"Reactive area must be finite and non-negative, got {area!r}")
    return area * float(roughness_factor)


def affinity_term(
    saturation_index: float,
    *,
    exponent: float = 1.0,
    tolerance: float = 1.0e-12,
) -> float:
    """Return the dissolution affinity factor ``(1 - 10^SI)^exponent``.

    The historical template evaluated ``(1 - 10^SI)`` and clipped negative rates
    to zero with a BASIC ``if``.  Here the same expression is evaluated with an
    explicit exponent so that ``affinity_factor`` (PARM(1)) finally has a
    documented meaning: it is this exponent, not a multiplier.
    """

    if exponent <= 0.0 or not math.isfinite(exponent):
        raise KineticsConfigError(f"affinity exponent must be positive, got {exponent!r}")
    ratio = 10.0 ** float(saturation_index)
    driving_force = 1.0 - ratio
    if driving_force <= tolerance:
        return 0.0
    return driving_force**exponent


def rate_moles_per_second(
    *,
    rate_law: str,
    log_k_reference: float,
    activation_energy_kj_per_mol: float,
    temperature_k: float,
    area_m2: float,
    saturation_index: float,
    affinity_exponent: float = 1.0,
) -> float:
    """Return an acid-independent dissolution rate in mol/s (pure reference)."""

    return (
        rate_constant(rate_law, log_k_reference, activation_energy_kj_per_mol, temperature_k)
        * float(area_m2)
        * affinity_term(saturation_index, exponent=affinity_exponent)
    )


def audit_kinetics_config(kinetics: Mapping[str, Any]) -> list[str]:
    """Return explicit warnings about legacy kinetics fields.

    Nothing is silently reinterpreted.  Each warning names the field, the
    assumption applied, and the migration action.
    """

    warnings: list[str] = []
    if "rate_law" not in kinetics:
        warnings.append(
            "kinetics.rate_law is not set; the legacy 10^(logk - E/TK) temperature law is "
            "used. Set rate_law='arrhenius_ref25c_v2' for reference-temperature Arrhenius "
            "semantics in new models."
        )
    elif resolve_rate_law(str(kinetics["rate_law"])) == RATE_LAW_LEGACY_V1:
        warnings.append(
            "kinetics.rate_law='legacy_v1' keeps historical results; it is not an Arrhenius "
            "law and must not be used for new predictions."
        )

    legacy_affinity = float(kinetics.get("affinity_factor", 0.0) or 0.0)
    law = resolve_rate_law(kinetics.get("rate_law"))
    if "affinity_factor" in kinetics and law == RATE_LAW_LEGACY_V1:
        warnings.append(
            "kinetics.affinity_factor is present but the legacy RATES template never reads "
            f"PARM(1) (value {legacy_affinity!r}); it has no physical effect under legacy_v1. "
            "Use affinity_exponent with rate_law='arrhenius_ref25c_v2' instead."
        )
    elif legacy_affinity != 0.0:
        warnings.append(
            "kinetics.affinity_factor is a legacy field that PARM(1) never used; under "
            "rate_law='arrhenius_ref25c_v2' the affinity exponent comes from "
            "affinity_exponent, and a non-zero affinity_factor is rejected."
        )

    if "specific_area_m2_per_kg" in kinetics and "sp_area" in kinetics:
        raise KineticsConfigError(
            "kinetics.sp_area (total area, legacy) and specific_area_m2_per_kg are both "
            "present; keep exactly one area definition"
        )

    if "m" in kinetics and float(kinetics.get("m", 0.0) or 0.0) <= 0.0:
        warnings.append(
            "kinetics.m is zero; both RATES templates exit immediately (no dissolution) and "
            "the run records zero reacted moles rather than failing."
        )

    if "m0" in kinetics and float(kinetics.get("m0", 0.0) or 0.0) <= 0.0:
        raise KineticsConfigError("kinetics.m0 must be positive to normalise (M/M0)")

    return warnings
