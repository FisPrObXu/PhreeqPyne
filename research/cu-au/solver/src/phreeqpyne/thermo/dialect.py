"""Explicit thermodynamic dialects.

Two dialects are supported and they are *not* interchangeable:

``standard_phreeqc``
    The pinned official PHREEQC 3.8.6-17100 behaviour.  Pitzer parameters use the
    deviation expansion around TR = 298.15 K implemented by
    ``Phreeqc::calc_pitz_param``; ``SOLUTION_SPECIES`` has no ``-HKF`` keyword.

``phreescale_2016``
    The published PhreeSCALE extension (Lach et al., 2016).  Every Pitzer
    parameter uses the nine-coefficient absolute-temperature function in
    :mod:`phreeqpyne.thermo.pitzer_temperature`, and ``SOLUTION_SPECIES`` accepts
    eight-parameter ``-HKF`` rows.

A dialect is never inferred from data.  Coefficient counts, keyword spelling and
file provenance are all treated as insufficient evidence, because a database
that loads successfully under the wrong dialect produces silently different
thermodynamics.
"""

from __future__ import annotations

from enum import Enum


class ThermodynamicDialect(str, Enum):
    """Identifier for a set of thermodynamic parameter semantics."""

    STANDARD_PHREEQC = "standard_phreeqc"
    PHREESCALE_2016 = "phreescale_2016"


DIALECT_MARKERS: dict[str, ThermodynamicDialect] = {
    "standard-phreeqc": ThermodynamicDialect.STANDARD_PHREEQC,
    "standard_phreeqc": ThermodynamicDialect.STANDARD_PHREEQC,
    "phreescale-2016": ThermodynamicDialect.PHREESCALE_2016,
    "phreescale_2016": ThermodynamicDialect.PHREESCALE_2016,
}
"""Accepted spellings of an explicit dialect declaration."""

DEFAULT_MARKER = "standard-phreeqc"


class DialectError(ValueError):
    """Raised when a dialect cannot be resolved unambiguously."""


def resolve_dialect(marker: str | None = None) -> ThermodynamicDialect:
    """Resolve an explicit dialect marker.

    ``None`` selects the standard PHREEQC dialect, which is the only safe default
    for a database that carries no declaration (the official databases have no
    declaration).  An unknown non-empty marker is an error: silently falling back
    to standard semantics could reinterpret PhreeSCALE parameters.
    """

    if marker is None or not str(marker).strip():
        return DIALECT_MARKERS[DEFAULT_MARKER]
    key = str(marker).strip().lower()
    try:
        return DIALECT_MARKERS[key]
    except KeyError:
        raise DialectError(
            f"Unknown thermodynamic dialect marker {marker!r}. "
            f"Accepted markers: {', '.join(sorted(DIALECT_MARKERS))}"
        ) from None


def supported_keywords(dialect: ThermodynamicDialect) -> frozenset[str]:
    """Return the keyword extensions available in ``dialect`` beyond the standard set."""

    if dialect is ThermodynamicDialect.PHREESCALE_2016:
        return frozenset({"solution_species:-hkf"})
    return frozenset()
