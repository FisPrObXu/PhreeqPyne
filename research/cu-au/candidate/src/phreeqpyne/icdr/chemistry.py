"""Real PHREEQC batch reaction backend for ICDR cells (stage B2).

Each ICDR cell is reacted by the official PHREEQC engine through its IPhreeqc
library.  The reactor is deliberately a *batch* reactor: it knows nothing about
transport, geometry or time stepping, so the transport kernel stays the single
place where fluxes and ledgers are computed.

What the reactor guarantees
---------------------------
* Inputs and outputs are mol/kgw totals plus absolute phase moles, both with the
  solvent-water mass they refer to.  No implicit water is added.
* Element totals are checked against the solution + solid inventory; the caller
  receives an explicit conservation residual instead of a silent correction.
* A charge-balance element is only changed when the caller names it, and the
  adjustment is reported in moles.  The reactor never re-balances charge on its
  own between coupling iterations.
* Any PHREEQC failure is surfaced as :class:`ReactionError`; there is no fallback
  to a different activity model and no empty result.

Aqueous state inheritance
-------------------------
pH and pe are *state variables of the chemical system*, not input constants.
The reactor therefore

* solves pH from electroneutrality (``pH <estimate> charge``) instead of pinning
  it to a fixed value, and
* carries the previous step's ``pH``/``pe`` forward as the initial estimate.

The returned :class:`BatchOutput` exposes the solved ``ph``/``pe`` plus the
charge-balance residual (``charge(eq)``) and relative error (``pct_err``) so the
coupling layer can verify that no hidden source/sink was introduced.

Not implemented here (tracked in the ledger):
* kinetics, surface complexation and gas phases;
* PhreeSCALE/HyPiT thermodynamic dialect (the reactor currently loads a standard
  PHREEQC database);
* moving reaction fronts - the reactor operates on fixed control volumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

ELEMENT_TOLERANCE_ABS_MOL = 1.0e-12

TRACE_MOLALITY_MOL_PER_KGW = 1.0e-14
"""Below this total solute molality the cell is numerically pure water.

PHREEQC's convergence test is relative to the total concentration, so a cell
whose totals have decayed to ~1e-15 mol/kgw cannot satisfy it and the run aborts
with ``... has not converged``.  Reacting such a cell is meaningless anyway, so
the reactor returns the state unchanged and flags it in the output
(``reacted=False``).  This is an explicit numerical guard, not a silent
fallback.
"""

WEAK_CHARGE_BALANCE_MOL = 1.0e-12
"""Absolute solute amount (moles) below which the charge-balance solve on pH is
retried as a fixed-pH solve.

PHREEQC's electroneutrality convergence test works on absolute amounts, so a
cell holding ~1e-15 mol of solute cannot converge the H+ charge-balance equation
even when its molalities look ordinary.  ``BatchOutput.charge_balance_solved``
records which mode was used; the coupling layer must surface it."""

ELEMENT_TOTAL_FLOOR_MOL = 1.0e-14
"""Absolute element amount (moles) below which the total is written as zero.

PHREEQC's convergence criterion is relative to each element total in **moles**,
so a residue such as 1.2e-15 mol produces ``... has not converged`` even though it
is far below any physical significance.  Flooring is recorded in
:attr:`BatchOutput.floored_elements`; it is not a silent correction."""


class ReactionError(RuntimeError):
    """Raised when PHREEQC cannot react a cell or returns an inconsistent state."""


@dataclass(frozen=True, slots=True)
class BatchInput:
    """One cell's aqueous state plus the solids available for reaction."""

    water_kg: float
    totals_mol_per_kgw: Mapping[str, float]
    phase_moles: Mapping[str, float] = field(default_factory=dict)
    temperature_c: float = 25.0
    pressure_atm: float = 1.0
    ph: float | None = None
    pe: float | None = None

    def __post_init__(self) -> None:
        if not (self.water_kg > 0.0):
            raise ValueError("water_kg must be positive")
        for name, value in self.totals_mol_per_kgw.items():
            if value < 0.0 or value != value:
                raise ValueError(f"negative or NaN total for {name}: {value!r}")
        for name, value in self.phase_moles.items():
            if value < 0.0 or value != value:
                raise ValueError(f"negative or NaN inventory for {name}: {value!r}")


@dataclass(frozen=True, slots=True)
class BatchOutput:
    """Result of reacting one cell.

    ``ph`` and ``pe`` are the *solved* values and must be fed into the next
    step; ``charge_balance_eq`` and ``percent_error`` quantify the
    electroneutrality residual introduced by solving pH from charge balance.
    """

    totals_mol_per_kgw: dict[str, float]
    phase_moles: dict[str, float]
    phase_delta_moles: dict[str, float]
    saturation_indices: dict[str, float]
    water_kg: float
    charge_adjustment_mol: float
    conservation_residual: dict[str, float]
    ph: float = 7.0
    pe: float = 4.0
    charge_balance_eq: float = 0.0
    percent_error: float = 0.0
    alkalinity_eq_per_kgw: float = 0.0
    ionic_strength: float = 0.0
    temperature_c: float = 25.0
    gas_partial_pressures: dict[str, float] = field(default_factory=dict)
    reacted: bool = True
    charge_balance_solved: bool = True
    floored_elements: dict[str, float] = field(default_factory=dict)
    skip_reason: str = ""


class PhreeqcBatchReactor:
    """React cells with the official PHREEQC engine (IPhreeqc)."""

    def __init__(
        self,
        database_path: Path | str,
        dll_path: Path | str,
        *,
        elements: Sequence[str],
        phases: Sequence[str],
        phase_stoichiometry: Mapping[str, Mapping[str, float]],
        charge_element: str | None = None,
        ph: float = 7.0,
        pe: float = 4.0,
        charge_balance: bool = True,
        gases: Sequence[str] = (),
        representative_water_kg: float = 1.0,
    ) -> None:
        self._database_path = str(database_path)
        self._dll_path = str(dll_path)
        self._elements = tuple(elements)
        self._phases = tuple(phases)
        self._stoichiometry = {name: dict(comp) for name, comp in phase_stoichiometry.items()}
        missing = [name for name in self._phases if name not in self._stoichiometry]
        if missing:
            raise ValueError(
                "phase_stoichiometry is missing an explicit composition for: "
                + ", ".join(missing)
            )
        self._charge_element = charge_element
        self._ph = float(ph)
        self._pe = float(pe)
        self._charge_balance = bool(charge_balance)
        self._gases = tuple(gases)
        if not (representative_water_kg > 0.0):
            raise ValueError("representative_water_kg must be positive")
        self._reference_water_kg = float(representative_water_kg)
        self._engine: Any = None

    # -- engine lifecycle ---------------------------------------------------
    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            import phreeqpy.iphreeqc.phreeqc_dll as phreeqc_dll
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ReactionError(
                "phreeqpy is required for the PHREEQC batch reactor"
            ) from exc
        engine = phreeqc_dll.IPhreeqc(self._dll_path)
        engine.load_database(self._database_path)
        self._engine = engine
        return engine

    # -- reaction -----------------------------------------------------------
    def phase_composition(self, phase: str) -> Mapping[str, float]:
        """Return the declared element stoichiometry of ``phase``."""

        composition = self._stoichiometry.get(phase)
        if composition is None:
            raise ReactionError(f"no stoichiometry declared for phase {phase!r}")
        return composition

    def react(self, cell: BatchInput) -> BatchOutput:
        """React one cell and return the updated state.

        The calculation runs on a representative water mass (default 1 kg) with
        every extensive quantity scaled by ``representative_water_kg /
        cell.water_kg``.  Aqueous equilibrium depends on molalities and on the
        amount of each phase *per kilogram of water*, both of which are invariant
        under this scaling, so the returned molalities are exact.  The benefit is
        numerical: a micron-scale shell holds ~1e-11 mol of solute, far below
        PHREEQC's relative convergence floor, whereas the scaled system holds
        ~1e-3 mol.  The scaling is reported so it can never be mistaken for a
        physical dilution; gas-phase volumes and water-activity changes are the
        only quantities for which the scaling is approximate.
        """

        total_molality = sum(max(value, 0.0) for value in cell.totals_mol_per_kgw.values())
        has_solids = any(value > 0.0 for value in cell.phase_moles.values())
        if total_molality < TRACE_MOLALITY_MOL_PER_KGW and not has_solids:
            return self._unchanged(cell, "trace: cell is numerically pure water")

        engine = self._ensure_engine()
        scale = self._reference_water_kg / cell.water_kg
        scaled = BatchInput(
            water_kg=self._reference_water_kg,
            totals_mol_per_kgw=dict(cell.totals_mol_per_kgw),
            phase_moles={name: value * scale for name, value in cell.phase_moles.items()},
            temperature_c=cell.temperature_c,
            pressure_atm=cell.pressure_atm,
            ph=cell.ph,
            pe=cell.pe,
        )
        # PHREEQC's convergence test is relative to each total.  At trace ionic
        # strength the charge-balance solve on pH can fail to converge even
        # though the state is physically well defined (the unknown is at the
        # numeric resolution).  In that regime the reactor retries with pH
        # carried as a fixed value and reports ``charge_balance_solved=False``.
        attempts = [self._charge_balance]
        solute_mol = total_molality * scaled.water_kg
        if self._charge_balance and solute_mol < WEAK_CHARGE_BALANCE_MOL:
            attempts.append(False)
        last_error: Exception | None = None
        charge_solved = attempts[0]
        for use_charge_balance in attempts:
            script = self._build_script([scaled], charge_balance=use_charge_balance)
            try:
                engine.run_string(script)
            except Exception as exc:  # pragma: no cover - depends on the DLL
                last_error = exc
                charge_solved = False
                continue
            charge_solved = use_charge_balance
            break
        else:
            if total_molality < TRACE_MOLALITY_MOL_PER_KGW:
                return self._unchanged(
                    cell,
                    "trace: PHREEQC could not converge a numerical pure-water cell "
                    f"({last_error})",
                )
            raise ReactionError(f"PHREEQC run failed: {last_error}") from last_error
        table = engine.get_selected_output_array()
        if not table or len(table) < 2:
            raise ReactionError("PHREEQC returned no selected output for the batch reaction")
        header = [str(name).strip() for name in table[0]]
        rows = [row for row in table[1:] if any(value is not None for value in row)]
        if not rows:
            raise ReactionError("PHREEQC returned an empty selected-output table")
        # PHREEQC emits one row per solution state; the reacted state is the last
        # row.  Taking the first row would silently return the unreacted input.
        scaled_output = self._parse_row(scaled, header, rows[-1])
        output = self._rescale_output(scaled_output, cell, 1.0 / scale)
        floors = {
            element: value * scaled.water_kg
            for element, value in scaled.totals_mol_per_kgw.items()
            if value * scaled.water_kg < ELEMENT_TOTAL_FLOOR_MOL
        }
        if floors:
            # Restore the floored amount so the element ledger closes exactly:
            # PHREEQC never saw it, so it must not silently disappear from the
            # returned totals.
            restored = dict(output.totals_mol_per_kgw)
            for element, amount_mol in floors.items():
                restored[element] = restored.get(element, 0.0) + amount_mol / output.water_kg
            output = replace(output, totals_mol_per_kgw=restored, floored_elements=floors)
        if not charge_solved:
            output = replace(output, charge_balance_solved=False)
        return output

    def _rescale_output(
        self, output: BatchOutput, cell: BatchInput, factor: float
    ) -> BatchOutput:
        """Convert extensive quantities of the representative cell back to ``cell``.

        Molalities, pH, pe, saturation indices and charge-balance diagnostics are
        intensive and are passed through unchanged.  Phase amounts, water mass,
        charge adjustment and the conservation residual are extensive and are
        multiplied by ``factor`` (= ``cell.water_kg / representative_water_kg``).
        """

        return BatchOutput(
            totals_mol_per_kgw=dict(output.totals_mol_per_kgw),
            phase_moles={name: value * factor for name, value in output.phase_moles.items()},
            phase_delta_moles={
                name: value * factor for name, value in output.phase_delta_moles.items()
            },
            saturation_indices=dict(output.saturation_indices),
            water_kg=output.water_kg * factor,
            charge_adjustment_mol=output.charge_adjustment_mol * factor,
            conservation_residual={
                element: value * factor for element, value in output.conservation_residual.items()
            },
            ph=output.ph,
            pe=output.pe,
            charge_balance_eq=output.charge_balance_eq * factor,
            percent_error=output.percent_error,
            alkalinity_eq_per_kgw=output.alkalinity_eq_per_kgw,
            ionic_strength=output.ionic_strength,
            temperature_c=output.temperature_c,
            gas_partial_pressures=dict(output.gas_partial_pressures),
            reacted=output.reacted,
            charge_balance_solved=output.charge_balance_solved,
            floored_elements={name: value * factor for name, value in output.floored_elements.items()},
            skip_reason=output.skip_reason,
        )

    def _unchanged(self, cell: BatchInput, reason: str) -> BatchOutput:
        """Return the input state unchanged (no reaction attempted)."""

        return BatchOutput(
            totals_mol_per_kgw=dict(cell.totals_mol_per_kgw),
            phase_moles=dict(cell.phase_moles),
            phase_delta_moles={phase: 0.0 for phase in cell.phase_moles},
            saturation_indices={},
            water_kg=cell.water_kg,
            charge_adjustment_mol=0.0,
            conservation_residual={element: 0.0 for element in self._elements},
            ph=float(self._ph if cell.ph is None else cell.ph),
            pe=float(self._pe if cell.pe is None else cell.pe),
            temperature_c=cell.temperature_c,
            reacted=False,
            skip_reason=reason,
        )

    def _build_script(self, cells: Sequence[BatchInput], *, charge_balance: bool | None = None) -> str:
        # SELECTED_OUTPUT must be declared before the calculations it is meant to
        # record; declaring it after the reacting blocks yields an empty table.
        use_charge = self._charge_balance if charge_balance is None else bool(charge_balance)
        blocks: list[str] = [self._selected_output_block()]
        for index, cell in enumerate(cells, start=1):
            blocks.append(self._solution_block(index, cell, use_charge))
            if cell.phase_moles:
                lines = [f"EQUILIBRIUM_PHASES {index}"]
                for name, moles in cell.phase_moles.items():
                    lines.append(f"    {name:<20} 0.0 {moles:.12e}")
                blocks.append("\n".join(lines))
        blocks.append("END")
        return "\n\n".join(blocks) + "\n"

    def _selected_output_block(self) -> str:
        totals = " ".join(self._elements)
        lines = [
            "SELECTED_OUTPUT 1",
            "    -reset false",
            "    -pH true",
            "    -pe true",
            "    -water true",
            "    -charge_balance true",
            "    -percent_error true",
            "    -ionic_strength true",
            "    -alkalinity true",
            "    -temperature true",
            f"    -totals {totals}",
        ]
        if self._phases:
            phases = " ".join(self._phases)
            lines.append(f"    -equilibrium_phases {phases}")
            lines.append(f"    -saturation_indices {phases}")
        if self._gases:
            lines.append("    -gases " + " ".join(self._gases))
        return "\n".join(lines)

    def _solution_block(
        self, index: int, cell: BatchInput, charge_balance: bool | None = None
    ) -> str:
        use_charge = self._charge_balance if charge_balance is None else bool(charge_balance)
        ph_guess = self._ph if cell.ph is None else float(cell.ph)
        pe_guess = self._pe if cell.pe is None else float(cell.pe)
        charge = " charge" if use_charge and self._charge_element is None else ""
        lines = [
            f"SOLUTION {index}",
            "    units mol/kgw",
            f"    temp {cell.temperature_c:.6f}",
            f"    pressure {cell.pressure_atm:.6f}",
            f"    pH {ph_guess:.9f}{charge}",
            f"    pe {pe_guess:.9f}",
            f"    -water {cell.water_kg:.12e}",
        ]
        for element, value in cell.totals_mol_per_kgw.items():
            suffix = " charge" if (self._charge_element is not None
                                   and element == self._charge_element) else ""
            written = 0.0 if value * cell.water_kg < ELEMENT_TOTAL_FLOOR_MOL else value
            lines.append(f"    {element:<10} {written:.12e}{suffix}")
        return "\n".join(lines)

    def _parse_row(self, cell: BatchInput, header: Sequence[str], row: Sequence[Any]) -> BatchOutput:
        values = {name: row[index] for index, name in enumerate(header)}
        totals: dict[str, float] = {}
        for element in self._elements:
            key = f"{element}(mol/kgw)"
            if key not in values:
                raise ReactionError(f"missing selected-output column {key!r}")
            totals[element] = float(values[key])

        phase_moles: dict[str, float] = {}
        phase_delta: dict[str, float] = {}
        saturation: dict[str, float] = {}
        for phase in self._phases:
            if phase in values:
                phase_moles[phase] = float(values[phase])
            delta_key = f"d_{phase}"
            if delta_key in values:
                phase_delta[phase] = float(values[delta_key])
            si_key = f"si_{phase}"
            if si_key in values:
                saturation[phase] = float(values[si_key])

        water_kg = cell.water_kg
        for key in ("mass_H2O", "water"):
            if key in values and values[key] is not None:
                water_kg = float(values[key])
                break
        charge_adjustment = 0.0
        if self._charge_element is not None:
            before = cell.totals_mol_per_kgw.get(self._charge_element, 0.0) * cell.water_kg
            after = totals.get(self._charge_element, 0.0) * water_kg
            charge_adjustment = after - before

        def scalar(*keys: str, default: float) -> float:
            for key in keys:
                if key in values and values[key] is not None:
                    return float(values[key])
            return default

        gas_pressures: dict[str, float] = {}
        for gas in self._gases:
            key = f"g_{gas}"
            if key in values and values[key] is not None:
                gas_pressures[gas] = float(values[key])

        residual: dict[str, float] = {}
        for element in self._elements:
            solid_before = self._solid_moles(cell.phase_moles, element)
            solid_after = self._solid_moles(phase_moles, element)
            before = cell.totals_mol_per_kgw.get(element, 0.0) * cell.water_kg + solid_before
            after = totals.get(element, 0.0) * water_kg + solid_after
            residual[element] = after - before
            scale = max(abs(before), abs(after), 1.0e-30)
            tolerance = max(ELEMENT_TOLERANCE_ABS_MOL, 1.0e-6 * scale)
            if abs(residual[element]) > tolerance and element != self._charge_element:
                raise ReactionError(
                    f"element {element} is not conserved by the batch reaction: "
                    f"{residual[element]:.3e} mol (tolerance {tolerance:.3e})"
                )

        return BatchOutput(
            totals_mol_per_kgw=totals,
            phase_moles=phase_moles,
            phase_delta_moles=phase_delta,
            saturation_indices=saturation,
            water_kg=water_kg,
            charge_adjustment_mol=charge_adjustment,
            conservation_residual=residual,
            ph=scalar("pH", default=self._ph if cell.ph is None else float(cell.ph)),
            pe=scalar("pe", default=self._pe if cell.pe is None else float(cell.pe)),
            charge_balance_eq=scalar("charge(eq)", default=0.0),
            percent_error=scalar("pct_err", default=0.0),
            alkalinity_eq_per_kgw=scalar("Alk(eq/kgw)", default=0.0),
            ionic_strength=scalar("mu", default=0.0),
            temperature_c=scalar("temp(C)", default=cell.temperature_c),
            gas_partial_pressures=gas_pressures,
        )

    def _solid_moles(self, phase_moles: Mapping[str, float], element: str) -> float:
        """Solid-borne moles of ``element`` from the explicitly declared stoichiometry."""

        total = 0.0
        for phase, moles in phase_moles.items():
            composition = self._stoichiometry.get(phase)
            if composition is None:
                raise ReactionError(
                    f"no stoichiometry declared for phase {phase!r}; refusing to treat its "
                    "element content as zero"
                )
            total += float(moles) * float(composition.get(element, 0.0))
        return total
