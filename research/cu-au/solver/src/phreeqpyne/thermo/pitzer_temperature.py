"""The PhreeSCALE (2016) Pitzer interaction-parameter temperature function.

PhreeSCALE evaluates every Pitzer interaction parameter with a nine-coefficient
function of absolute temperature (Lach et al., 2016, Computers & Geosciences 92,
58-69, doi:10.1016/j.cageo.2016.03.016):

    Y(T) = a1 + a2*T + a3*T^2 + a4*T^3 + a5/T + a6*ln(T)
             + a7/(T-263) + a8/(680-T) + a9/(T-227)

with T in kelvin.  This is *not* the function implemented by standard PHREEQC,
which expands each coefficient as

    p(T) = a0 + a1*(1/T - 1/TR) + a2*ln(T/TR) + a3*(T - TR)
             + a4*(T^2 - TR^2) + a5*(1/T^2 - 1/TR^2),   TR = 298.15 K

(see ``Phreeqc::calc_pitz_param`` in the pinned official source).  The same
``-B0`` keyword therefore carries different parameter meanings in the two
dialects.  Never reinterpret one as the other.

The analytic derivative below is the exact derivative of the same expression and
is used by tests against central finite differences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

COEFFICIENT_COUNT = 9

_SINGULARITIES_K = (227.0, 263.0, 680.0)
PHREESCALE_T_MIN_K = 263.0
PHREESCALE_T_MAX_K = 680.0
"""Range in which the published parameterization is applied.

These bounds are a *guard*, not a thermodynamic claim: the model is undefined at
the analytic singularity T = 263 K and has no published support outside the
263-680 K interval.
"""

_MIN_ALLOWED_T_K = 263.0 + 1.0e-6
_MAX_ALLOWED_T_K = 680.0 - 1.0e-6


def validate_temperature(temperature_k: float) -> float:
    """Return ``temperature_k`` after checking it is inside the supported range.

    Raises
    ------
    ValueError
        If the temperature is non-finite, at/below a singularity, or outside the
        published support interval.  The guard is deliberately strict: silently
        extrapolating a Pitzer parameterization is a scientific error, not a
        numerical convenience.
    """

    value = float(temperature_k)
    if not math.isfinite(value):
        raise ValueError(f"Temperature must be finite, got {temperature_k!r}")
    if value < _MIN_ALLOWED_T_K or value > _MAX_ALLOWED_T_K:
        raise ValueError(
            "Temperature {:.6f} K is outside the supported PhreeSCALE range "
            "({:.1f} K, {:.1f} K); singularities at {} K define the boundaries.".format(
                value, PHREESCALE_T_MIN_K, PHREESCALE_T_MAX_K, _SINGULARITIES_K
            )
        )
    return value


def _coefficients(coefficients: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    values = tuple(float(item) for item in coefficients)
    if len(values) != COEFFICIENT_COUNT:
        raise ValueError(
            f"PhreeSCALE temperature coefficients require exactly {COEFFICIENT_COUNT} "
            f"values, got {len(values)}"
        )
    for index, value in enumerate(values, start=1):
        if not math.isfinite(value):
            raise ValueError(f"Coefficient a{index} is not finite: {value!r}")
    return values


def temperature_value(coefficients: tuple[float, ...] | list[float], temperature_k: float) -> float:
    """Evaluate the nine-coefficient PhreeSCALE temperature function."""

    a1, a2, a3, a4, a5, a6, a7, a8, a9 = _coefficients(coefficients)
    temperature = validate_temperature(temperature_k)
    return (
        a1
        + a2 * temperature
        + a3 * temperature**2
        + a4 * temperature**3
        + a5 / temperature
        + a6 * math.log(temperature)
        + a7 / (temperature - 263.0)
        + a8 / (680.0 - temperature)
        + a9 / (temperature - 227.0)
    )


def temperature_derivative(coefficients: tuple[float, ...] | list[float], temperature_k: float) -> float:
    """Evaluate dY/dT of the same PhreeSCALE temperature function."""

    a1, a2, a3, a4, a5, a6, a7, a8, a9 = _coefficients(coefficients)
    del a1  # constant term has zero derivative
    temperature = validate_temperature(temperature_k)
    return (
        a2
        + 2.0 * a3 * temperature
        + 3.0 * a4 * temperature**2
        - a5 / temperature**2
        + a6 / temperature
        - a7 / (temperature - 263.0) ** 2
        + a8 / (680.0 - temperature) ** 2
        - a9 / (temperature - 227.0) ** 2
    )


def temperature_second_derivative(
    coefficients: tuple[float, ...] | list[float], temperature_k: float
) -> float:
    """Evaluate d2Y/dT2 of the nine-coefficient PhreeSCALE temperature function.

    Differentiating Eq. (5) term by term::

        d2Y/dT2 = 2a3 + 6a4 T + 2a5/T^3 - a6/T^2
                  + 2a7/(T-263)^3 + 2a8/(680-T)^3 + 2a9/(T-227)^3

    The signs of the two ``(680 - T)`` terms are positive because the inner
    derivative is ``-1`` and the second one brings it back; both are checked against
    central differences in the acceptance tests.
    """

    a1, a2, a3, a4, a5, a6, a7, a8, a9 = _coefficients(coefficients)
    del a1, a2  # linear and constant terms have no second derivative
    temperature = validate_temperature(temperature_k)
    return (
        2.0 * a3
        + 6.0 * a4 * temperature
        + 2.0 * a5 / temperature**3
        - a6 / temperature**2
        + 2.0 * a7 / (temperature - 263.0) ** 3
        + 2.0 * a8 / (680.0 - temperature) ** 3
        + 2.0 * a9 / (temperature - 227.0) ** 3
    )


@dataclass(frozen=True, slots=True)
class TemperatureFunction:
    """A validated nine-coefficient PhreeSCALE interaction-parameter function."""

    coefficients: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "coefficients", _coefficients(self.coefficients))

    def value(self, temperature_k: float) -> float:
        """Evaluate the parameter at ``temperature_k`` kelvin."""

        return temperature_value(self.coefficients, temperature_k)

    def derivative(self, temperature_k: float) -> float:
        """Evaluate the analytic temperature derivative."""

        return temperature_derivative(self.coefficients, temperature_k)

    def second_derivative(self, temperature_k: float) -> float:
        """Evaluate the analytic second temperature derivative."""

        return temperature_second_derivative(self.coefficients, temperature_k)


# --------------------------------------------------------------------------
# Standard PHREEQC dialect
# --------------------------------------------------------------------------

STANDARD_COEFFICIENT_COUNT = 6
"""Number of coefficients of the standard PHREEQC Pitzer temperature function."""

STANDARD_REFERENCE_TEMPERATURE_K = 298.15
"""``TR`` of the deviation expansion in ``Phreeqc::calc_pitz_param``."""


class DialectMismatchError(ValueError):
    """Raised when coefficients are evaluated with the wrong dialect function."""


def _coerce(coefficients: tuple[float, ...] | list[float], count: int, dialect: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in coefficients)
    if len(values) > count:
        raise DialectMismatchError(
            f"{dialect} Pitzer parameters take at most {count} coefficients, got {len(values)}"
        )
    padded = values + (0.0,) * (count - len(values))
    for index, value in enumerate(padded, start=1):
        if not math.isfinite(value):
            raise ValueError(f"Coefficient a{index} is not finite: {value!r}")
    return padded


def standard_value(coefficients: tuple[float, ...] | list[float], temperature_k: float) -> float:
    """Standard-PHREEQC Pitzer parameter at ``temperature_k``.

    ``p(T) = a0 + a1(1/T - 1/TR) + a2 ln(T/TR) + a3(T - TR) + a4(T^2 - TR^2)
              + a5(1/T^2 - 1/TR^2)``,  ``TR = 298.15 K``

    The reference implementation returns ``a0`` unchanged when ``|T - TR| < 0.001``
    to avoid the cancellation of the two ``1/T`` terms; that branch is reproduced
    here because it is part of the observable behaviour of the pinned engine.
    """

    a0, a1, a2, a3, a4, a5 = _coerce(coefficients, STANDARD_COEFFICIENT_COUNT, "standard PHREEQC")
    temperature = float(temperature_k)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be a positive finite value in kelvin, got {temperature_k!r}")
    tr = STANDARD_REFERENCE_TEMPERATURE_K
    if abs(temperature - tr) < 0.001:
        return a0
    return (
        a0
        + a1 * (1.0 / temperature - 1.0 / tr)
        + a2 * math.log(temperature / tr)
        + a3 * (temperature - tr)
        + a4 * (temperature * temperature - tr * tr)
        + a5 * (1.0 / (temperature * temperature) - 1.0 / (tr * tr))
    )


def standard_derivative(coefficients: tuple[float, ...] | list[float], temperature_k: float) -> float:
    """Analytic dY/dT of :func:`standard_value`."""

    a0, a1, a2, a3, a4, a5 = _coerce(coefficients, STANDARD_COEFFICIENT_COUNT, "standard PHREEQC")
    del a0
    temperature = float(temperature_k)
    tr = STANDARD_REFERENCE_TEMPERATURE_K
    return (
        -a1 / (temperature * temperature)
        + a2 / temperature
        + a3
        + 2.0 * a4 * temperature
        - 2.0 * a5 / (temperature**3)
    )


# --------------------------------------------------------------------------
# Volumetric interaction parameters (PhreeSCALE 2016, Eq. 30)
# --------------------------------------------------------------------------

VOLUMETRIC_COEFFICIENT_COUNT = 6
"""Number of coefficients of the PhreeSCALE volumetric temperature function."""


def volumetric_value(
    coefficients: tuple[float, ...] | list[float],
    temperature_k: float,
    pressure_bar: float = 1.0,
) -> float:
    """Volumetric interaction parameter ``Y_V`` of Lach et al. (2016), Eq. (30).

    ``Y_V = b0/T + b1 + b2 T + b3 T^2 + b4 T^3 + b5 P``

    with ``T`` in kelvin and ``P`` in bar.  This is the printed form of Eq. (30)
    (p. 62) after Phutela and Pitzer (1986b); the Nomenclature of the paper states
    that ``T`` is in kelvin and ``P`` in bar, so neither a Celsius temperature nor
    an atm/MPa pressure may be substituted.

    ``Y_V`` is the pressure derivative of an interaction parameter (Eq. 29), so this
    is a separate parameter set from the nine-coefficient thermal function of
    Eq. (5).  The paper also states that the pressure parameterization of the
    interaction parameters is not formally self-consistent with Eq. (5) (Eq. 31
    cannot be satisfied at both 1 bar and saturation pressure), so the values are
    used as published, without extrapolation beyond the fitted pressure range.

    Raises
    ------
    DialectMismatchError
        If more than six coefficients are supplied.
    ValueError
        If the temperature is not finite and positive.
    """

    b0, b1, b2, b3, b4, b5 = _coerce(coefficients, VOLUMETRIC_COEFFICIENT_COUNT, "PhreeSCALE volumetric")
    temperature = float(temperature_k)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be a positive finite value in kelvin, got {temperature_k!r}")
    return (
        b0 / temperature
        + b1
        + b2 * temperature
        + b3 * temperature**2
        + b4 * temperature**3
        + b5 * float(pressure_bar)
    )


def volumetric_derivative_temperature(
    coefficients: tuple[float, ...] | list[float],
    temperature_k: float,
    pressure_bar: float = 1.0,
) -> float:
    """Analytic ``dY_V/dT`` of :func:`volumetric_value` (``K^-1`` times ``Y_V``)."""

    b0, b1, b2, b3, b4, b5 = _coerce(coefficients, VOLUMETRIC_COEFFICIENT_COUNT, "PhreeSCALE volumetric")
    del b1, b5  # a constant and the pressure term have no temperature derivative
    temperature = float(temperature_k)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be a positive finite value in kelvin, got {temperature_k!r}")
    return (
        -b0 / (temperature * temperature)
        + b2
        + 2.0 * b3 * temperature
        + 3.0 * b4 * temperature**2
    )


def volumetric_derivative_pressure(
    coefficients: tuple[float, ...] | list[float],
) -> float:
    """Analytic ``dY_V/dP`` of :func:`volumetric_value` (``bar^-1``), i.e. ``b5``."""

    b0, b1, b2, b3, b4, b5 = _coerce(coefficients, VOLUMETRIC_COEFFICIENT_COUNT, "PhreeSCALE volumetric")
    del b0, b1, b2, b3, b4
    return b5
