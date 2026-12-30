"""Reader for the per-species standard-state parameters of a PhreeSCALE database.

Two different parameter sets describe the same physical quantity, and they are
*not* interchangeable:

``-HKF``
    Eight numbers: ``a1 a2 a3 a4 c1 c2 w z`` -- the four HKF/Supercrit92
    volumetric coefficients, the two heat-capacity coefficients, the Born
    coefficient ``w`` (cal/mol) and the charge ``z`` used to build the Born
    function.  These give the **standard partial molar volume and heat capacity at
    infinite dilution** (Lach et al., 2016, Table 1: ``VSTAN``/``CPSTAN``, "HKF
    model"; Section 3.2, printed page 64).

``-Vm``
    Ten numbers: ``a1 a2 a3 a4 W a0 i1 i2 i3 i4``.  This is the standard PHREEQC
    Redlich-type specific volume of a species (USGS PHREEQC 3 documentation,
    SOLUTION_SPECIES line 7), which already contains the Debye-Hueckel and
    ionic-strength terms.  It is the parameter set that standard PHREEQC uses for
    its own density calculation; PhreeSCALE keeps the values in its database but
    computes the volume from ``-HKF`` plus the Pitzer excess volume.

The reader records both, and nothing here decides which one a caller must use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_OPTION = re.compile(r"^\s*-?([A-Za-z_][A-Za-z0-9_]*)\b\s*(.*)$")
_REACTION = re.compile(r"^\s*(\S.*?)\s*=\s*(.+?)\s*$")
_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

HKF_COEFFICIENT_COUNT = 8
"""``a1 a2 a3 a4 c1 c2 w z``."""

VM_COEFFICIENT_COUNT = 10
"""``a1 a2 a3 a4 W a0 i1 i2 i3 i4`` -- the documented PHREEQC order."""


class SpeciesParameterError(RuntimeError):
    """Raised when a species definition cannot be read unambiguously."""


@dataclass(frozen=True, slots=True)
class HkfParameters:
    """The eight numbers of a PhreeSCALE ``-HKF`` record.

    ``a1``-``a4`` are the Supercrit92 volumetric coefficients, ``c1``/``c2`` the
    heat-capacity coefficients, ``w`` the Born coefficient in cal/mol and ``z`` the
    charge magnitude that enters the Born function.
    """

    a1: float
    a2: float
    a3: float
    a4: float
    c1: float
    c2: float
    w: float
    z: float

    @classmethod
    def from_coefficients(cls, coefficients: tuple[float, ...]) -> "HkfParameters":
        if len(coefficients) != HKF_COEFFICIENT_COUNT:
            raise SpeciesParameterError(
                f"-HKF needs exactly {HKF_COEFFICIENT_COUNT} values (a1 a2 a3 a4 c1 c2 w z), "
                f"got {len(coefficients)}"
            )
        return cls(*coefficients)


@dataclass(frozen=True, slots=True)
class MolarVolumeParameters:
    """The ten numbers of a PHREEQC ``-Vm`` record, in the documented order."""

    a1: float
    a2: float
    a3: float
    a4: float
    born_w: float
    ion_size: float
    i1: float
    i2: float
    i3: float
    i4: float

    @classmethod
    def from_coefficients(cls, coefficients: tuple[float, ...]) -> "MolarVolumeParameters":
        if len(coefficients) != VM_COEFFICIENT_COUNT:
            raise SpeciesParameterError(
                f"-Vm needs exactly {VM_COEFFICIENT_COUNT} values (a1 a2 a3 a4 W a0 i1 i2 i3 i4), "
                f"got {len(coefficients)}"
            )
        return cls(*coefficients)


@dataclass(slots=True)
class SpeciesEntry:
    """One ``SOLUTION_SPECIES`` entry: the species it defines and its options."""

    name: str
    hkf: HkfParameters | None = None
    molar_volume: MolarVolumeParameters | None = None
    phase_volume: float | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"name": self.name}
        if self.hkf is not None:
            payload["hkf"] = {
                "a1": self.hkf.a1,
                "a2": self.hkf.a2,
                "a3": self.hkf.a3,
                "a4": self.hkf.a4,
                "c1": self.hkf.c1,
                "c2": self.hkf.c2,
                "w": self.hkf.w,
                "z": self.hkf.z,
            }
        if self.molar_volume is not None:
            payload["vm"] = {
                "a1": self.molar_volume.a1,
                "a2": self.molar_volume.a2,
                "a3": self.molar_volume.a3,
                "a4": self.molar_volume.a4,
                "W": self.molar_volume.born_w,
                "a0": self.molar_volume.ion_size,
                "i1": self.molar_volume.i1,
                "i2": self.molar_volume.i2,
                "i3": self.molar_volume.i3,
                "i4": self.molar_volume.i4,
            }
        return payload


def _section_bounds(lines: list[str], keyword: str) -> tuple[int, int]:
    start = None
    for index, line in enumerate(lines):
        if line.strip().upper() == keyword:
            start = index + 1
            break
    if start is None:
        return 0, 0
    end = len(lines)
    for index in range(start, len(lines)):
        token = lines[index].strip()
        if not token or token.startswith("#"):
            continue
        if token[0].isalpha() and token.upper() == token and " " not in token:
            end = index
            break
    return start, end


def parse_species_parameters(path: Path | str) -> dict[str, SpeciesEntry]:
    """Read ``SOLUTION_SPECIES`` and return the standard-state parameters per species.

    Only species that define ``-HKF`` or ``-Vm`` are returned.  The defined species
    is the first species to the right of the equal sign in the reaction line, which
    is the convention the PHREEQC documentation states.
    """

    source = Path(path)
    lines = source.read_text(encoding="latin-1", errors="replace").splitlines()
    start, end = _section_bounds(lines, "SOLUTION_SPECIES")
    if start == 0:
        raise SpeciesParameterError(f"no SOLUTION_SPECIES section in {source}")

    entries: dict[str, SpeciesEntry] = {}
    current: SpeciesEntry | None = None
    for line in lines[start:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-") or _OPTION.match(stripped) and stripped.split()[0].lower() in (
            "log_k",
            "logk",
            "delta_h",
            "deltah",
            "gamma",
            "dw",
            "millero",
        ):
            match = _OPTION.match(stripped.lstrip("-"))
            option = (match.group(1) if match else "").lower()
            remainder = match.group(2) if match else ""
            if option in ("hkf",):
                if current is None:
                    raise SpeciesParameterError(f"-HKF outside a species definition: {stripped!r}")
                values = tuple(float(token) for token in _NUMBER.findall(remainder))
                current.hkf = HkfParameters.from_coefficients(values)
            elif option in ("vm",):
                if current is None:
                    raise SpeciesParameterError(f"-Vm outside a species definition: {stripped!r}")
                values = tuple(float(token) for token in _NUMBER.findall(remainder))
                if len(values) == 1:
                    current.phase_volume = values[0]
                else:
                    current.molar_volume = MolarVolumeParameters.from_coefficients(values)
            continue
        reaction = _REACTION.match(stripped)
        if reaction is None:
            continue
        products = reaction.group(2)
        first = products.split()[0]
        current = SpeciesEntry(name=first)
        entries[first] = current
    return {name: entry for name, entry in entries.items() if entry.hkf or entry.molar_volume or entry.phase_volume}


_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
_CHARGE_SUFFIX = re.compile(r"[+\-]+\d*$")


def parse_element_molar_masses(path: Path | str) -> dict[str, float]:
    """Element molar masses (g/mol) as declared by ``SOLUTION_MASTER_SPECIES``.

    The database carries the atomic weights that the reference program itself uses,
    so a density computed here is not silently shifted by a different table.
    """

    source = Path(path)
    lines = source.read_text(encoding="latin-1", errors="replace").splitlines()
    start, end = _section_bounds(lines, "SOLUTION_MASTER_SPECIES")
    if start == 0:
        raise SpeciesParameterError(f"no SOLUTION_MASTER_SPECIES section in {source}")
    masses: dict[str, float] = {}
    for line in lines[start:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens = stripped.partition("#")[0].split()
        if len(tokens) < 4:
            continue
        element = tokens[0]
        # Only primary element names carry a weight; redox states and Alkalinity do not.
        if not _ELEMENT.fullmatch(element):
            continue
        for token in reversed(tokens[1:]):
            try:
                value = float(token)
            except ValueError:
                continue
            if value > 0.0:
                masses.setdefault(element, value)
            break
    return masses


def species_molar_mass(name: str, element_masses: dict[str, float]) -> float:
    """Molar mass (g/mol) of a species from its name and the declared element weights."""

    body = _CHARGE_SUFFIX.sub("", name.strip())
    if not body:
        raise SpeciesParameterError(f"cannot parse species name {name!r}")
    total = 0.0
    position = 0
    for match in _ELEMENT.finditer(body):
        if match.start() != position:
            raise SpeciesParameterError(f"cannot parse the formula of species {name!r} at {body[position:]!r}")
        symbol = match.group(1)
        count = int(match.group(2)) if match.group(2) else 1
        if symbol not in element_masses:
            raise SpeciesParameterError(f"element {symbol!r} of species {name!r} has no declared molar mass")
        total += count * element_masses[symbol]
        position = match.end()
    if position != len(body) or total <= 0.0:
        raise SpeciesParameterError(f"cannot parse the formula of species {name!r}")
    return total
