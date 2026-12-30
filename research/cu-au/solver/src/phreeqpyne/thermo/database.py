"""Read-only structural reader for PHREEQC / PhreeSCALE thermodynamic databases.

The reader is deliberately strict: it never guesses a dialect, never repairs a
malformed row, and never rewrites the source file.  Anything it cannot interpret
under the declared dialect raises :class:`DatabaseFormatError` with the offending
line number, so that a database cannot appear to load while its parameters mean
something different from what the caller assumes.

Only the first ``END`` is used as the structural counting boundary, matching the
documented preflight: later content (for example ``MEAN GAM`` and reference
blocks in HyPiT-style files) is preserved and reported, not parsed.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from .dialect import ThermodynamicDialect, resolve_dialect
from .units import CM3_PER_MOL_TO_M3_PER_MOL

PITZER_ARITY: dict[ThermodynamicDialect, dict[str, int]] = {
    ThermodynamicDialect.STANDARD_PHREEQC: {
        "B0": 2, "B1": 2, "B2": 2, "C0": 2, "THETA": 2, "LAMBDA": 2, "ALPHAS": 2,
        "PSI": 3, "ZETA": 3, "MU": 3, "ETA": 3,
    },
    ThermodynamicDialect.PHREESCALE_2016: {
        "B0": 2, "B1": 2, "B2": 2, "C0": 2, "THETA": 2, "LAMBDA": 2, "ALPHAS": 2,
        "PSI": 3, "ZETA": 3, "MU": 3, "ETA": 3,
        # Volumetric interaction parameters follow the same species arity.
        # Both LAMBDAV and LAMDAV spellings occur in published files.
        "B0V": 2, "B1V": 2, "B2V": 2, "C0V": 2, "THETAV": 2, "LAMBDAV": 2, "LAMDAV": 2,
        "PSIV": 3, "ZETAV": 3, "MUV": 3, "ETAV": 3,
    },
}
"""Number of leading species tokens on a Pitzer parameter row, per dialect.

The PhreeSCALE section list here mirrors the sections actually observed in the
HyPiT structural audit (B0, B1, B2, C0, THETA, LAMBDA, ALPHAS, PSI, ZETA, MU,
ETA plus the volumetric B0V/B1V/B2V/C0V/LAMDAV/ZETAV blocks).

This table is an explicit, reviewable assumption: a row whose token count does
not leave at least one numeric coefficient is rejected rather than reinterpreted.
"""

PHREESCALE_COEFFICIENT_COUNT = 9
"""Full length of the published nine-coefficient temperature function."""

ZERO_PADDING_ASSUMPTION = (
    "Rows with fewer than nine coefficients are zero-padded to the published "
    "nine-coefficient form. This is an explicit, counted assumption: it is not "
    "validated against a solver run on the source database."
)

PRIMARY_SECTIONS = frozenset({
    "SOLUTION_MASTER_SPECIES",
    "SOLUTION_SPECIES",
    "PHASES",
    "EXCHANGE_MASTER_SPECIES",
    "EXCHANGE_SPECIES",
    "SURFACE_MASTER_SPECIES",
    "SURFACE_SPECIES",
    "RATES",
    "END",
    "PITZER",
    "SIT",
    "LLNL_AQUEOUS_MODEL_PARAMETERS",
    "NAMED_EXPRESSIONS",
    "ISOTOPES",
    "CALCULATE_VALUES",
})

HKF_VALUE_COUNT = 8
"""Number of numeric fields on a PhreeSCALE ``-HKF`` row."""

_END_OF_SECTION_MARKERS = {"END"}


class DatabaseFormatError(ValueError):
    """Raised when a database row cannot be interpreted under its dialect."""

    def __init__(self, message: str, line_number: int | None = None, text: str | None = None) -> None:
        location = f"line {line_number}: " if line_number is not None else ""
        detail = f" [{text.strip()}]" if text else ""
        super().__init__(f"{location}{message}{detail}")
        self.line_number = line_number
        self.text = text


@dataclass(frozen=True, slots=True)
class PitzerParameter:
    """One Pitzer interaction parameter row."""

    kind: str
    species: tuple[str, ...]
    coefficients: tuple[float, ...]
    line_number: int


@dataclass(frozen=True, slots=True)
class HkfRow:
    """One ``-HKF`` row attached to an aqueous reaction."""

    coefficients: tuple[float, ...]
    line_number: int


@dataclass(frozen=True, slots=True)
class AqueousSpeciesEntry:
    """One aqueous reaction equation and its optional HKF parameters."""

    equation: str
    line_number: int
    hkf: HkfRow | None = None


@dataclass(frozen=True, slots=True)
class PhaseEntry:
    """One ``PHASES`` entry."""

    name: str
    line_number: int
    reaction: str | None = None
    molar_volume_cm3_per_mol: float | None = None
    molar_volume_unit_as_written: str | None = None

    @property
    def molar_volume_m3_per_mol(self) -> float | None:
        """Molar volume in SI units, or ``None`` when the phase has no ``-Vm``."""

        if self.molar_volume_cm3_per_mol is None:
            return None
        return self.molar_volume_cm3_per_mol * CM3_PER_MOL_TO_M3_PER_MOL


@dataclass(slots=True)
class DatabaseStructure:
    """Structural summary of the first database block."""

    dialect: ThermodynamicDialect
    sha256: str
    byte_count: int
    total_line_count: int
    first_end_line: int | None
    post_end_line_count: int
    encoding: str = "utf-8"
    section_counts: Counter[str] = field(default_factory=Counter)
    pitzer_counts: Counter[str] = field(default_factory=Counter)
    aqueous_species: list[AqueousSpeciesEntry] = field(default_factory=list)
    phases: dict[str, PhaseEntry] = field(default_factory=dict)
    pitzer_parameters: list[PitzerParameter] = field(default_factory=list)
    duplicate_pitzer_rows: list[PitzerParameter] = field(default_factory=list)
    pitzer_coefficient_counts: dict[str, Counter[int]] = field(default_factory=dict)
    zero_padded_rows: Counter[str] = field(default_factory=Counter)
    post_end_sections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def aqueous_reaction_count(self) -> int:
        """Number of reaction equations in ``SOLUTION_SPECIES``."""

        return len(self.aqueous_species)

    @property
    def hkf_row_count(self) -> int:
        """Number of ``-HKF`` rows."""

        return sum(1 for entry in self.aqueous_species if entry.hkf is not None)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary (no solver claims)."""

        return {
            "dialect": self.dialect.value,
            "sha256": self.sha256,
            "bytes": self.byte_count,
            "lines": self.total_line_count,
            "encoding": self.encoding,
            "first_END_line": self.first_end_line,
            "post_END_line_count": self.post_end_line_count,
            "aqueous_reactions": self.aqueous_reaction_count,
            "hkf_rows": self.hkf_row_count,
            "pitzer_rows": dict(sorted(self.pitzer_counts.items())),
            "pitzer_coefficient_counts": {
                kind: dict(sorted(counts.items()))
                for kind, counts in sorted(self.pitzer_coefficient_counts.items())
            },
            "zero_padded_rows": dict(sorted(self.zero_padded_rows.items())),
            "phases": {name: {
                "line": entry.line_number,
                "reaction": entry.reaction,
                "Vm_cm3_per_mol": entry.molar_volume_cm3_per_mol,
                "Vm_unit_as_written": entry.molar_volume_unit_as_written,
                "Vm_m3_per_mol": entry.molar_volume_m3_per_mol,
            } for name, entry in sorted(self.phases.items())},
            "duplicate_pitzer_rows": [
                {"kind": row.kind, "species": list(row.species), "line": row.line_number}
                for row in self.duplicate_pitzer_rows
            ],
            "post_END_sections": list(self.post_end_sections),
            "warnings": list(self.warnings),
        }


def _numeric(token: str) -> float:
    """Parse a PHREEQC numeric token, accepting Fortran ``D`` exponents."""

    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise DatabaseFormatError(f"invalid numeric token {token!r}") from exc


def _iter_meaningful_lines(lines: Iterable[str]) -> Iterator[tuple[int, str]]:
    for index, raw in enumerate(lines, start=1):
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        yield index, stripped


def _decode_payload(payload: bytes) -> tuple[str, str]:
    """Decode database bytes with an explicit, recorded encoding.

    Official PHREEQC databases are byte-oriented and predate Unicode: they mix
    ASCII with ANSI code-page bytes.  UTF-8 is tried first (PhreeqSCALE/HyPiT
    exports); CP1252 and then Latin-1 are used as documented fallbacks so that a
    legacy file is never silently mis-decoded as UTF-8.
    """

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return payload.decode(encoding), encoding.replace("-sig", "")
        except UnicodeDecodeError:
            continue
    raise DatabaseFormatError("unable to decode database bytes")


def read_database(path: Path | str, *, dialect: str | ThermodynamicDialect | None = None,
                  allow_zero_padded: bool = False) -> DatabaseStructure:
    """Read ``path`` and return its structural summary under ``dialect``.

    The file is opened read-only; its bytes are hashed before decoding so the
    identity of the reviewed file is preserved even when the text is decoded with
    a declared fallback encoding.
    """

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = source.read_bytes()
    resolved = dialect if isinstance(dialect, ThermodynamicDialect) else resolve_dialect(dialect)
    text, encoding = _decode_payload(payload)
    return parse_database_text(text, dialect=resolved, encoding=encoding,
                               allow_zero_padded=allow_zero_padded,
                               sha256=hashlib.sha256(payload).hexdigest(), byte_count=len(payload))


def parse_database_text(
    text: str,
    *,
    dialect: ThermodynamicDialect | str | None = None,
    sha256: str | None = None,
    byte_count: int | None = None,
    encoding: str = "utf-8",
    allow_zero_padded: bool = False,
) -> DatabaseStructure:
    """Parse database ``text``; see :func:`read_database`."""

    resolved = dialect if isinstance(dialect, ThermodynamicDialect) else resolve_dialect(dialect)
    arity_table = PITZER_ARITY[resolved]
    lines = text.splitlines()
    structure = DatabaseStructure(
        dialect=resolved,
        sha256=sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest(),
        byte_count=byte_count if byte_count is not None else len(text.encode("utf-8")),
        total_line_count=len(lines),
        first_end_line=None,
        post_end_line_count=0,
        encoding=encoding,
    )

    section: str | None = None
    pitzer_subsection: str | None = None
    current_species: AqueousSpeciesEntry | None = None
    current_phase: PhaseEntry | None = None
    seen_pitzer_keys: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    block_lines: list[tuple[int, str]] = []

    for line_number, raw in _iter_meaningful_lines(lines):
        stripped = raw.strip()
        upper = stripped.upper()
        if upper in _END_OF_SECTION_MARKERS:
            structure.first_end_line = line_number
            break
        block_lines.append((line_number, stripped))

    if structure.first_end_line is not None:
        post_end = lines[structure.first_end_line:]
        structure.post_end_line_count = len(post_end)
        structure.post_end_sections = _scan_post_end_sections(post_end)
        if structure.post_end_sections:
            structure.warnings.append(
                "Content after the first END is preserved but not parsed: "
                + ", ".join(structure.post_end_sections)
            )
    else:
        structure.warnings.append("No END keyword found; the whole file was treated as one block.")

    for line_number, stripped in block_lines:
        upper = stripped.upper()
        if upper in PRIMARY_SECTIONS and not stripped.startswith("-"):
            section = upper
            pitzer_subsection = None
            current_species = None
            current_phase = None
            structure.section_counts[section] += 1
            continue

        if section is None:
            continue

        if section == "SOLUTION_SPECIES":
            if stripped.startswith("-"):
                keyword, _, rest = stripped.partition(" ")
                if keyword.upper() == "-HKF":
                    if resolved is not ThermodynamicDialect.PHREESCALE_2016:
                        raise DatabaseFormatError(
                            "-HKF is a PhreeSCALE extension and is not defined by standard PHREEQC",
                            line_number, stripped,
                        )
                    if current_species is None:
                        raise DatabaseFormatError("-HKF row without a preceding reaction equation",
                                                  line_number, stripped)
                    if current_species.hkf is not None:
                        raise DatabaseFormatError("duplicate -HKF row for one aqueous reaction",
                                                  line_number, stripped)
                    fields = rest.split()
                    if len(fields) != HKF_VALUE_COUNT:
                        raise DatabaseFormatError(
                            f"-HKF requires exactly {HKF_VALUE_COUNT} numeric values, "
                            f"found {len(fields)}", line_number, stripped,
                        )
                    try:
                        coefficients = tuple(_numeric(item) for item in fields)
                    except DatabaseFormatError as exc:
                        raise DatabaseFormatError(str(exc), line_number, stripped) from None
                    entry = AqueousSpeciesEntry(
                        equation=current_species.equation,
                        line_number=current_species.line_number,
                        hkf=HkfRow(coefficients=coefficients, line_number=line_number),
                    )
                    structure.aqueous_species[-1] = entry
                    current_species = entry
                continue
            if "=" in stripped:
                current_species = AqueousSpeciesEntry(equation=stripped, line_number=line_number)
                structure.aqueous_species.append(current_species)
            continue

        if section == "PHASES":
            if stripped.startswith("-"):
                keyword, _, rest = stripped.partition(" ")
                if keyword.upper() in {"-VM", "-V"} and current_phase is not None:
                    fields = rest.split()
                    if not fields:
                        raise DatabaseFormatError("molar volume row without a value",
                                                  line_number, stripped)
                    if current_phase.molar_volume_cm3_per_mol is not None:
                        raise DatabaseFormatError("duplicate molar volume row for one phase",
                                                  line_number, stripped)
                    unit = " ".join(fields[1:]) if len(fields) > 1 else "cm3/mol"
                    value = _numeric(fields[0])
                    if unit.replace(" ", "").lower() not in {"cm3/mol", "cm³/mol"}:
                        raise DatabaseFormatError(
                            f"unsupported molar-volume unit {unit!r}; expected cm3/mol",
                            line_number, stripped,
                        )
                    structure.phases[current_phase.name] = PhaseEntry(
                        name=current_phase.name,
                        line_number=current_phase.line_number,
                        reaction=current_phase.reaction,
                        molar_volume_cm3_per_mol=value,
                        molar_volume_unit_as_written=unit,
                    )
                    current_phase = structure.phases[current_phase.name]
                continue
            if "=" in stripped:
                if current_phase is None:
                    raise DatabaseFormatError("reaction equation without a phase name",
                                              line_number, stripped)
                structure.phases[current_phase.name] = PhaseEntry(
                    name=current_phase.name,
                    line_number=current_phase.line_number,
                    reaction=stripped,
                    molar_volume_cm3_per_mol=current_phase.molar_volume_cm3_per_mol,
                    molar_volume_unit_as_written=current_phase.molar_volume_unit_as_written,
                )
                current_phase = structure.phases[current_phase.name]
                continue
            current_phase = PhaseEntry(name=stripped, line_number=line_number)
            continue

        if section == "PITZER":
            if stripped.startswith("-"):
                pitzer_subsection = stripped.split()[0][1:].upper()
                if pitzer_subsection not in arity_table:
                    raise DatabaseFormatError(
                        f"Pitzer subsection -{pitzer_subsection} is not defined for dialect "
                        f"{resolved.value}", line_number, stripped,
                    )
                continue
            if pitzer_subsection is None:
                raise DatabaseFormatError("Pitzer parameter row outside a subsection",
                                          line_number, stripped)
            arity = arity_table[pitzer_subsection]
            fields = stripped.split()
            if resolved is ThermodynamicDialect.PHREESCALE_2016:
                coefficient_count = len(fields) - arity
                if coefficient_count < 1:
                    raise DatabaseFormatError(
                        f"PhreeSCALE Pitzer -{pitzer_subsection} row has no numeric coefficient",
                        line_number, stripped,
                    )
                if coefficient_count > PHREESCALE_COEFFICIENT_COUNT:
                    raise DatabaseFormatError(
                        f"PhreeSCALE Pitzer -{pitzer_subsection} row has {coefficient_count} "
                        f"coefficients, more than the {PHREESCALE_COEFFICIENT_COUNT} defined "
                        "by the published function",
                        line_number, stripped,
                    )
                if coefficient_count < PHREESCALE_COEFFICIENT_COUNT:
                    if not allow_zero_padded:
                        raise DatabaseFormatError(
                            f"PhreeSCALE Pitzer -{pitzer_subsection} row carries "
                            f"{coefficient_count} of {PHREESCALE_COEFFICIENT_COUNT} coefficients. "
                            + ZERO_PADDING_ASSUMPTION
                            + " Pass allow_zero_padded=True to accept and record this.",
                            line_number, stripped,
                        )
                    structure.zero_padded_rows[pitzer_subsection] += 1
                structure.pitzer_coefficient_counts.setdefault(
                    pitzer_subsection, Counter()
                )[coefficient_count] += 1
            elif not (arity + 1 <= len(fields) <= arity + 6):
                # Standard PHREEQC stores up to six deviation coefficients a[0..a5].
                raise DatabaseFormatError(
                    f"Standard PHREEQC Pitzer -{pitzer_subsection} row has {len(fields)} fields, "
                    f"expected {arity} species plus 1-6 coefficients",
                    line_number, stripped,
                )
            species = tuple(fields[:arity])
            try:
                raw_coefficients = tuple(_numeric(item) for item in fields[arity:])
            except DatabaseFormatError as exc:
                raise DatabaseFormatError(str(exc), line_number, stripped) from None
            coefficients = raw_coefficients
            if (resolved is ThermodynamicDialect.PHREESCALE_2016
                    and len(raw_coefficients) < PHREESCALE_COEFFICIENT_COUNT):
                coefficients = raw_coefficients + (0.0,) * (
                    PHREESCALE_COEFFICIENT_COUNT - len(raw_coefficients)
                )
            parameter = PitzerParameter(
                kind=pitzer_subsection,
                species=species,
                coefficients=coefficients,
                line_number=line_number,
            )
            key = tuple(sorted(species))
            if key in seen_pitzer_keys[pitzer_subsection]:
                structure.duplicate_pitzer_rows.append(parameter)
            seen_pitzer_keys[pitzer_subsection].add(key)
            structure.pitzer_parameters.append(parameter)
            structure.pitzer_counts[pitzer_subsection] += 1
            continue

    return structure


def _scan_post_end_sections(post_end_lines: list[str]) -> list[str]:
    names: list[str] = []
    for raw in post_end_lines:
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.isupper() or stripped.lower().startswith("references"):
            names.append(stripped)
    return names
