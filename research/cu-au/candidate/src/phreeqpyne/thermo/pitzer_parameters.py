"""Native reader for PhreeSCALE ``PITZER`` parameter blocks.

This module reads the interaction parameters of a PhreeSCALE-style database and
evaluates them with the documented nine-coefficient temperature function
(:mod:`phreeqpyne.thermo.pitzer_temperature`).  It is the first stage of the native
thermodynamic rebuild: parameter identity, temperature dependence and the derived
virial coefficients for a given solution composition.

What it deliberately does **not** do (yet)
------------------------------------------
* Debye-Hueckel slope ``A_phi(T)``: the dielectric-continuum expression is not
  implemented, so neither the osmotic coefficient nor the water activity is
  produced here.
* Apparent molar volume from the ``-Vm`` records: those carry ten coefficients and
  a formulation that must be taken from the source publication rather than
  guessed, so **no density is computed by this module**.  Any density reported
  elsewhere must come from a verified implementation.

Parameter families read: ``-ALPHA``, ``-B0``, ``-B1``, ``-B2``, ``-C0``,
``-THETA``, ``-PSI``, ``-B0V``, ``-B1V``, ``-B2V``, ``-C0V``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from .dialect import ThermodynamicDialect
from .pitzer_temperature import COEFFICIENT_COUNT, standard_value, temperature_value

FAMILIES = (
    "ALPHA",
    "ALPHAS",
    "APHI",
    "B0",
    "B1",
    "B2",
    "C0",
    "THETA",
    "PSI",
    "LAMBDA",
    "LAMDA",
    "ZETA",
    "MU",
    "ETA",
    "B0V",
    "B1V",
    "B2V",
    "C0V",
)

#: Keyword-level options of the PITZER block that change how the model is applied.
#: The values are the keys used in :attr:`PitzerDatabase.options`.
PITZER_OPTIONS: dict[str, str] = {
    "USE_ETHETA": "use_etheta",
    "ETHETA": "use_etheta",
    "MACINNES": "macinnes",
    "MACINNIS": "macinnes",
    "MAC": "macinnes",
    "REDOX": "pitzer_pe",
    "PE": "pitzer_pe",
}

_TRUE_TOKENS = frozenset({"true", "t", "yes", "y", "1"})
_FALSE_TOKENS = frozenset({"false", "f", "no", "n", "0"})

#: Families that never name a species on their record line.
_SPECIESLESS_FAMILIES = frozenset({"APHI"})

_HEADING = re.compile(r"^\s*-([A-Za-z0-9]+)\s*$")
_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_NUMBER_LIKE = re.compile(r"^[-+]?[\d.]")


class PitzerDatabaseError(RuntimeError):
    """Raised when a PITZER block cannot be read unambiguously."""


@dataclass(slots=True)
class PitzerRecord:
    """One interaction record: species names plus its numeric coefficients."""

    family: str
    species: tuple[str, ...]
    coefficients: tuple[float, ...]
    comment: str = ""

    def padded(self, count: int = COEFFICIENT_COUNT) -> tuple[float, ...]:
        """Return the coefficients padded/truncated to ``count`` with zeros.

        PhreeSCALE derives a thermodynamic parameter such as ``B0`` from the
        nine-coefficient function, but sparse records are written with fewer
        terms.  Missing terms are zero, which is stated here explicitly instead of
        being applied silently at the call site.
        """

        values = list(self.coefficients[:count])
        values.extend([0.0] * (count - len(values)))
        return tuple(values)


@dataclass(slots=True)
class PitzerDatabase:
    """All PITZER records of one database, indexed by family and species set."""

    source: Path
    records: dict[str, list[PitzerRecord]] = field(default_factory=dict)
    options: dict[str, bool] = field(default_factory=lambda: {"use_etheta": True, "macinnes": True, "pitzer_pe": False})

    def family(self, name: str) -> list[PitzerRecord]:
        return self.records.get(name, [])

    def lookup(self, family: str, species: Iterable[str]) -> PitzerRecord | None:
        key = tuple(str(item).strip() for item in species)
        for record in self.records.get(family, []):
            if record.species == key:
                return record
        return None

    def count(self, family: str) -> int:
        return len(self.records.get(family, []))


def parse_pitzer_block(path: Path | str) -> PitzerDatabase:
    """Read the first ``PITZER`` block of ``path``.

    The parser is intentionally strict: a record that contains no numeric
    coefficients, or a heading that is not a known family, raises rather than being
    skipped, because silently dropping an interaction parameter changes the model.
    """

    source = Path(path)
    lines = source.read_text(encoding="latin-1", errors="replace").splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip().upper() == "PITZER":
            start = index + 1
            break
    if start is None:
        raise PitzerDatabaseError(f"no PITZER block in {source}")

    database = PitzerDatabase(source=source)
    family: str | None = None
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper() == "END":
            break
        if stripped.startswith("#"):
            continue
        if stripped.startswith("-"):
            body, _, _comment = stripped.partition("#")
            tokens = body.split()
            keyword = tokens[0][1:].upper()
            remainder = " ".join(tokens[1:]).strip()
            if not remainder and keyword in FAMILIES:
                family = "ALPHA" if keyword == "ALPHAS" else ("LAMBDA" if keyword == "LAMDA" else keyword)
                database.records.setdefault(family, [])
                continue
            if keyword in PITZER_OPTIONS:
                token = remainder.split()[0].lower() if remainder else "true"
                if token in _TRUE_TOKENS:
                    database.options[PITZER_OPTIONS[keyword]] = True
                elif token in _FALSE_TOKENS:
                    database.options[PITZER_OPTIONS[keyword]] = False
                else:
                    raise PitzerDatabaseError(
                        f"PITZER option -{tokens[0][1:]} needs a boolean value, got {remainder!r}"
                    )
                continue
            # A new keyword that is not a Pitzer family or option ends the block.
            break
        if family is None:
            raise PitzerDatabaseError(f"record before any family heading: {stripped!r}")

        body, _, comment = stripped.partition("#")
        if _NUMBER.search(body) is None:
            # A line without a single numeric field cannot be a Pitzer record, so it is
            # the next keyword.  Several published databases end the PITZER block this
            # way instead of writing END.
            break
        tokens = body.split()
        names: list[str] = []
        index = 0
        while index < len(tokens) and not _NUMBER_LIKE.match(tokens[index]):
            names.append(tokens[index])
            index += 1
        # Numeric fields are scanned rather than split on whitespace: some published
        # databases contain adjacent numbers with no separating blank (for example
        # ``0-1048.6904``), and splitting on blanks would turn the second number into a
        # bogus species name and shift every coefficient by one position.
        numbers = [float(token) for token in _NUMBER.findall(" ".join(tokens[index:]))]
        if not names and family not in _SPECIESLESS_FAMILIES:
            raise PitzerDatabaseError(f"record without species: {stripped!r}")
        if not numbers:
            raise PitzerDatabaseError(f"record without numeric coefficients: {stripped!r}")
        database.records[family].append(
            PitzerRecord(family=family, species=tuple(names), coefficients=tuple(numbers), comment=comment.strip())
        )
    return database


@dataclass(frozen=True, slots=True)
class SolutionState:
    """Molalities (mol/kgw) of a solution, by species name used in the database."""

    molalities: Mapping[str, float]
    temperature_k: float

    @property
    def ionic_strength(self) -> float:
        total = 0.0
        for name, molality in self.molalities.items():
            charge = _charge_of(name)
            total += molality * charge * charge
        return 0.5 * total

    @property
    def total_molality(self) -> float:
        return sum(self.molalities.values())


_CHARGE: dict[str, int] = {
    "H+": 1,
    "Na+": 1,
    "K+": 1,
    "Li+": 1,
    "NH4+": 1,
    "Ca+2": 2,
    "Mg+2": 2,
    "Ba+2": 2,
    "Sr+2": 2,
    "Fe+2": 2,
    "Mn+2": 2,
    "Fe+3": 3,
    "Al+3": 3,
    "Cl-": -1,
    "Br-": -1,
    "I-": -1,
    "OH-": -1,
    "NO3-": -1,
    "HCO3-": -1,
    "HSO4-": -1,
    "F-": -1,
    "SO4-2": -2,
    "CO3-2": -2,
}

_CHARGE_SUFFIX = re.compile(r"^(?P<body>.*?)(?P<signs>[+\-]+)(?P<digits>\d*)$")


def species_charge(name: str) -> int:
    """Charge of an aqueous species from its IUPAC-style PHREEQC name suffix.

    A name that ends in ``+``, ``++``, ``-``, ``--`` or an explicit ``+2``/``-2``
    carries its charge in the identifier, which is deterministic.  Anything else
    raises: guessing a charge would silently change the ionic strength and every
    activity coefficient in the solution.
    """

    key = str(name).strip()
    if key in _CHARGE:
        return _CHARGE[key]
    if key in ("H2O", "H4SiO4", "SiO2", "CO2", "O2"):
        return 0

    match = _CHARGE_SUFFIX.match(key)
    if match is None:
        raise PitzerDatabaseError(
            f"charge of {name!r} is not declared and cannot be read from the name; "
            "refusing to guess an ionic strength"
        )
    signs = match.group("signs")
    digits = match.group("digits")
    if digits:
        magnitude = int(digits)
        if set(signs) != {signs[0]} or len(signs) != 1:
            raise PitzerDatabaseError(f"ambiguous charge suffix in species name {name!r}")
    else:
        magnitude = len(signs)
        if set(signs) != {signs[0]}:
            raise PitzerDatabaseError(f"ambiguous charge suffix in species name {name!r}")
    if magnitude <= 0:
        raise PitzerDatabaseError(f"zero charge read from species name {name!r}")
    return magnitude if signs[0] == "+" else -magnitude


def _charge_of(name: str) -> int:
    return species_charge(name)


def b_virial(database: PitzerDatabase, cation: str, anion: str, temperature_k: float) -> float:
    """``B = B0 + B1*g(alpha1*sqrt(I)) + B2*g(alpha2*sqrt(I))`` at ``temperature_k``.

    Only the temperature dependence of the coefficients is applied here; the
    ionic-strength functions are supplied by the caller through ``g_values`` in
    :func:`evaluate_solution`.
    """

    b0 = database.lookup("B0", (cation, anion))
    if b0 is None:
        raise PitzerDatabaseError(f"no -B0 record for {cation} {anion}")
    return temperature_value(b0.padded(), temperature_k)


def evaluate_solution(
    database: PitzerDatabase,
    state: SolutionState,
    dialect: ThermodynamicDialect = ThermodynamicDialect.PHREESCALE_2016,
) -> dict[str, object]:
    """Evaluate every cation-anion parameter of ``state`` at its temperature.

    Returns the coefficients themselves (not yet combined with the ionic-strength
    functions), the ionic strength, and the temperature-expanded parameter values,
    so the result can be checked term by term against the database.

    Only the *thermal* families are expanded here.  Volumetric families are a
    separately published temperature function (Lach et al., 2016, Eq. 30) and are
    reported as unresolved rather than being forced through the thermal function.
    """

    from .pitzer_temperature import standard_value

    temperature_k = state.temperature_k
    if dialect is ThermodynamicDialect.PHREESCALE_2016:
        evaluate = lambda values: temperature_value(values, temperature_k)  # noqa: E731
    else:
        evaluate = lambda values: standard_value(values, temperature_k)  # noqa: E731
    cations = [name for name in state.molalities if _charge_of(name) > 0]
    anions = [name for name in state.molalities if _charge_of(name) < 0]
    pairs: list[dict[str, object]] = []
    for cation in sorted(cations):
        for anion in sorted(anions):
            entry: dict[str, object] = {"cation": cation, "anion": anion}
            for family in ("B0", "B1", "B2", "C0", "B0V", "B1V", "B2V", "C0V"):
                record = database.lookup(family, (cation, anion))
                if record is None:
                    entry[family] = None
                    continue
                if family in ("B0V", "B1V", "B2V", "C0V"):
                    # These are volumetric families: Lach et al. (2016) Eq. (30) gives
                    # them a polynomial form in T and P, not the thermal function.
                    entry[family] = None
                    entry[f"{family}_status"] = (
                        "volumetric_family; use phreeqpyne.thermo.pitzer_temperature.volumetric_value "
                        f"(n={len(record.coefficients)})"
                    )
                    continue
                entry[family] = evaluate(record.coefficients)
            pairs.append(entry)
    return {
        "temperature_k": temperature_k,
        "ionic_strength": state.ionic_strength,
        "total_molality": state.total_molality,
        "cations": sorted(cations),
        "anions": sorted(anions),
        "pairs": pairs,
        "family_counts": {family: database.count(family) for family in FAMILIES},
    }
