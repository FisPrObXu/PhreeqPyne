"""Coupled reactive-diffusion step for a single particle (stages B2/B3).

Operator splitting per accepted step, in this fixed order:

1. diffusion between shells and the *finite* boundary layer (native kernel, fully
   implicit, conservative);
2. local reaction of every shell with PHREEQC (batch reactor, finite inventories);
3. element and water ledger check over particle solution + solids + boundary layer;
4. accept, or restore the complete pre-step state and report the step as rejected.

Limitations that are deliberately explicit
------------------------------------------
* The reaction is *local equilibrium* in each control volume.  There is no
  moving interface inside a shell: the reaction extent is limited by the solid
  inventory present in that shell, and the front is only a post-processing
  diagnostic (parent fraction per shell).
* Coupling is sequential (transport then chemistry) for one pass per step; the
  fixed-point iteration that would re-solve transport with reacted compositions
  is not implemented yet.
* Porosity is constant: reaction does not yet feed back into pore volume,
  permeability or effective diffusivity (that is stage B4).
* Only the standard PHREEQC database is supported here; the PhreeSCALE/HyPiT
  dialect is not wired into the reactor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .chemistry import BatchInput, PhreeqcBatchReactor, ReactionError
from .native import SphericalDiffusion

LEDGER_RELATIVE_TOLERANCE = 1.0e-6
"""Relative ledger tolerance.

Bounded by PHREEQC's selected-output precision (~6 significant digits), not by
the transport kernel, whose own conservation gate is 1e-10.
"""


class CouplingError(RuntimeError):
    """Raised when a coupled step fails the ledger or chemistry gate."""


@dataclass(slots=True)
class ParticleState:
    """Complete, restorable state of the coupled model.

    ``ph`` holds the solved aqueous pH of every shell; it is a state variable
    that is carried into the next step, never re-pinned to a fixed value.
    ``pe`` is a declared control held at the value fixed by the model setup
    (see the ledger note on PHREEQC's reported ``pe`` on reacted rows).
    """

    totals: list[list[float]]
    phases: list[dict[str, float]]
    bath_totals: list[float]
    time_s: float = 0.0
    accepted_steps: int = 0
    rejected_steps: int = 0
    ph: list[float] = field(default_factory=list)
    pe: list[float] = field(default_factory=list)
    bath_ph: float = 7.0
    bath_pe: float = 4.0
    cumulative_export: list[float] = field(default_factory=list)
    """Net moles that have crossed the particle surface, per element.

    This is carried in the state because it closes the ledger when the external
    bath is a prescribed reservoir, and because a restart must not lose it.  The
    kernel reports the export of the *most recent accepted step* whenever
    ``capture_initial_state`` is re-armed for a step, so the running total has to
    live here rather than in the kernel.
    """

    def copy(self) -> "ParticleState":
        return ParticleState(
            totals=[list(row) for row in self.totals],
            phases=[dict(row) for row in self.phases],
            bath_totals=list(self.bath_totals),
            time_s=self.time_s,
            accepted_steps=self.accepted_steps,
            rejected_steps=self.rejected_steps,
            ph=list(self.ph),
            pe=list(self.pe),
            bath_ph=self.bath_ph,
            bath_pe=self.bath_pe,
            cumulative_export=list(self.cumulative_export),
        )


@dataclass(frozen=True, slots=True)
class StepReport:
    """Diagnostics for one attempted step.

    ``reacted_moles`` is what PHREEQC *reported* as the phase delta, while
    ``phase_residual`` is the difference between that report and the actual
    change of the stored solid inventory.  Keeping them apart is what allows a
    real reaction extent to be distinguished from a bookkeeping error.
    """

    accepted: bool
    time_s: float
    total_inventory_before: dict[str, float]
    total_inventory_after: dict[str, float]
    ledger_residual: dict[str, float]
    reacted_moles: dict[str, float]
    reason: str = ""
    ph: tuple[float, ...] = ()
    bath_ph: float = 7.0
    max_percent_error: float = 0.0
    iterations: int = 0
    solid_inventory_before: dict[str, float] = field(default_factory=dict)
    solid_inventory_after: dict[str, float] = field(default_factory=dict)
    phase_residual: dict[str, float] = field(default_factory=dict)


class ReactiveParticle:
    """Single spherical particle with a finite boundary layer and real chemistry."""

    def __init__(
        self,
        *,
        kernel: SphericalDiffusion,
        reactor: PhreeqcBatchReactor,
        elements: Sequence[str],
        phases: Sequence[str],
        water_mass_kg: Sequence[float],
        bath_water_kg: float,
        bath_volume_m3: float,
        boundary: str = "finite",
        react: bool = True,
    ) -> None:
        if boundary not in ("finite", "fixed"):
            raise ValueError("boundary must be 'finite' or 'fixed'")
        self._kernel = kernel
        self._reactor = reactor
        self._elements = tuple(elements)
        self._phases = tuple(phases)
        self._water = list(water_mass_kg)
        self._bath_water = float(bath_water_kg)
        self._bath_volume = float(bath_volume_m3)
        self._boundary = boundary
        self._react = bool(react)

    @property
    def boundary(self) -> str:
        return self._boundary

    @property
    def reacts(self) -> bool:
        return self._react

    # -- state -------------------------------------------------------------
    @property
    def n_shells(self) -> int:
        return len(self._water)

    def initial_state(
        self,
        totals: Sequence[Sequence[float]],
        phases: Sequence[Mapping[str, float]],
        bath_totals: Sequence[float],
        *,
        ph: float = 7.0,
        pe: float = 4.0,
        bath_ph: float | None = None,
        bath_pe: float | None = None,
    ) -> ParticleState:
        state = ParticleState(
            totals=[list(map(float, row)) for row in totals],
            phases=[{name: float(value) for name, value in row.items()} for row in phases],
            bath_totals=[float(value) for value in bath_totals],
            ph=[float(ph)] * self.n_shells,
            pe=[float(pe)] * self.n_shells,
            bath_ph=float(ph if bath_ph is None else bath_ph),
            bath_pe=float(pe if bath_pe is None else bath_pe),
            cumulative_export=[0.0] * len(self._elements),
        )
        self._push(state)
        self._kernel.capture_initial_state()
        return state

    def _push(self, state: ParticleState) -> None:
        self._kernel.set_totals(state.totals)
        if self._boundary == "finite":
            self._kernel.set_boundary_finite_bath(
                state.bath_totals, self._bath_water, self._bath_volume
            )
        else:
            self._kernel.set_boundary_fixed_bath(
                state.bath_totals, self._bath_water, self._bath_volume
            )

    def restore(self, state: ParticleState) -> None:
        """Load a previously saved state into a fresh kernel (restart path)."""

        self._push(state)
        self._kernel.capture_initial_state()

    def _pull(self) -> tuple[list[list[float]], list[float]]:
        return self._kernel.totals(), self._kernel.bath_totals()

    # -- inventory ---------------------------------------------------------
    def element_inventory(self, state: ParticleState) -> dict[str, float]:
        """Closed-system inventory of the fluid, the solids and the bath.

        With a finite boundary layer the bath is part of the closed system and is
        counted directly.  With a fixed external composition the reservoir is
        open, so the accumulated surface export carried by the state closes the
        ledger instead.
        """

        inventory: dict[str, float] = {element: 0.0 for element in self._elements}
        for cell, water in enumerate(self._water):
            for index, element in enumerate(self._elements):
                inventory[element] += water * state.totals[cell][index]
            for phase, moles in state.phases[cell].items():
                for element, coefficient in self._reactor.phase_composition(phase).items():
                    if element in inventory:
                        inventory[element] += moles * coefficient
        if self._boundary == "finite":
            for index, element in enumerate(self._elements):
                inventory[element] += self._bath_water * state.bath_totals[index]
        else:
            exported = state.cumulative_export or [0.0] * len(self._elements)
            for index, element in enumerate(self._elements):
                inventory[element] += exported[index]
        return inventory

    def solid_inventory(self, state: ParticleState) -> dict[str, float]:
        """Total moles of every tracked solid phase over all shells."""

        return {
            phase: sum(row.get(phase, 0.0) for row in state.phases) for phase in self._phases
        }

    # -- step --------------------------------------------------------------
    def step(
        self,
        state: ParticleState,
        dt_s: float,
    ) -> tuple[ParticleState, StepReport]:
        """Attempt one step: implicit transport, then local equilibrium reaction.

        Coupling is **first-order sequential splitting**, and that limitation is
        measured rather than hidden.  With instantaneous local equilibrium the
        near-surface shell can export at most one pore volume of excess solute per
        step, so the exported amount scales with the *number of steps* whenever
        ``dt`` exceeds the cell exchange time ``tau = porosity * L^2 / D``.
        ``tools/run_time_step_study.py`` quantifies this: the dissolution rate is
        dt-dependent and therefore **not converged** for the micron-scale shells of
        Case A.  A reaction source term exists in the native kernel
        (``icdr_set_source_mol``) for the fully coupled solver, but the source
        iteration implemented here did not converge for this stiff system, so the
        stable split is used and its error is reported instead.

        Every step starts from the accepted state and restores it completely on
        failure; nothing advances time except an accepted step.
        """

        if not (dt_s > 0.0):
            raise ValueError("dt_s must be positive")
        before = state.copy()
        inventory_before = self.element_inventory(before)
        solids_before = self.solid_inventory(before)
        reacted: dict[str, float] = {name: 0.0 for name in self._phases}
        max_percent_error = 0.0

        try:
            self._push(before)
            self._kernel.clear_source_mol()
            self._kernel.capture_initial_state()
            self._kernel.step(dt_s)
            totals, bath_totals = self._pull()
            step_export = [self._kernel.cumulative_out_mol(index) for index in range(len(self._elements))]
            carried = before.cumulative_export or [0.0] * len(self._elements)
            candidate = ParticleState(
                totals=totals,
                phases=[dict(row) for row in before.phases],
                bath_totals=bath_totals,
                time_s=before.time_s + dt_s,
                accepted_steps=before.accepted_steps + 1,
                rejected_steps=before.rejected_steps,
                ph=list(before.ph),
                pe=list(before.pe),
                bath_ph=before.bath_ph,
                bath_pe=before.bath_pe,
                cumulative_export=[
                    carried[index] + step_export[index]
                    for index in range(len(self._elements))
                ],
            )
            if self._react:
                for cell in range(self.n_shells):
                    # Every shell is reacted, including those without solids: aqueous
                    # speciation (and therefore pH) must follow the transported totals.
                    result = self._reactor.react(
                        BatchInput(
                            water_kg=self._water[cell],
                            totals_mol_per_kgw={
                                element: candidate.totals[cell][index]
                                for index, element in enumerate(self._elements)
                            },
                            phase_moles=candidate.phases[cell],
                            ph=candidate.ph[cell],
                            pe=candidate.pe[cell],
                        )
                    )
                    for index, element in enumerate(self._elements):
                        candidate.totals[cell][index] = result.totals_mol_per_kgw[element]
                    for phase in self._phases:
                        if phase in result.phase_moles:
                            candidate.phases[cell][phase] = result.phase_moles[phase]
                            reacted[phase] += result.phase_delta_moles.get(phase, 0.0)
                    # pH is inherited from the solved state, not re-pinned.
                    candidate.ph[cell] = result.ph
                    max_percent_error = max(max_percent_error, abs(result.percent_error))

                # The finite boundary layer is a real fluid cell: equilibrate it too
                # so that the feedback direction is physical.  With a fixed external
                # composition the reservoir is prescribed and must not be modified.
                if self._boundary == "finite":
                    bath = self._reactor.react(
                        BatchInput(
                            water_kg=self._bath_water,
                            totals_mol_per_kgw={
                                element: candidate.bath_totals[index]
                                for index, element in enumerate(self._elements)
                            },
                            phase_moles={},
                            ph=candidate.bath_ph,
                            pe=candidate.bath_pe,
                        )
                    )
                    for index, element in enumerate(self._elements):
                        candidate.bath_totals[index] = bath.totals_mol_per_kgw[element]
                    candidate.bath_ph = bath.ph
                    max_percent_error = max(max_percent_error, abs(bath.percent_error))
        except (ReactionError, ValueError, RuntimeError) as exc:
            self._push(before)
            self._kernel.capture_initial_state()
            rejected = before.copy()
            rejected.rejected_steps += 1
            return rejected, StepReport(
                accepted=False,
                time_s=before.time_s,
                total_inventory_before=inventory_before,
                total_inventory_after=inventory_before,
                ledger_residual={element: 0.0 for element in self._elements},
                reacted_moles={},
                reason=str(exc),
                ph=tuple(before.ph),
                bath_ph=before.bath_ph,
                max_percent_error=max_percent_error,
                iterations=1,
            )
        inventory_after = self.element_inventory(candidate)
        solids_after = self.solid_inventory(candidate)
        phase_residual = {
            phase: (solids_after[phase] - solids_before[phase]) - reacted[phase]
            for phase in self._phases
        }
        residual = {
            element: inventory_after[element] - inventory_before[element]
            for element in self._elements
        }
        failed = []
        for element, value in residual.items():
            scale = max(abs(inventory_before[element]), abs(inventory_after[element]), 1.0e-30)
            if abs(value) > LEDGER_RELATIVE_TOLERANCE * scale:
                failed.append(element)
        if failed:
            self._push(before)
            rejected = before.copy()
            rejected.rejected_steps += 1
            return rejected, StepReport(
                accepted=False,
                time_s=before.time_s,
                total_inventory_before=inventory_before,
                total_inventory_after=inventory_after,
                ledger_residual=residual,
                reacted_moles=reacted,
                reason="element ledger failed for: " + ", ".join(failed),
                ph=tuple(before.ph),
                bath_ph=before.bath_ph,
                max_percent_error=max_percent_error,
                iterations=1,
                solid_inventory_before=solids_before,
                solid_inventory_after=solids_after,
                phase_residual=phase_residual,
            )

        # Push the reacted state back so the next step starts from it.
        self._push(candidate)
        return candidate, StepReport(
            accepted=True,
            time_s=candidate.time_s,
            total_inventory_before=inventory_before,
            total_inventory_after=inventory_after,
            ledger_residual=residual,
            reacted_moles=reacted,
            ph=tuple(candidate.ph),
            bath_ph=candidate.bath_ph,
            max_percent_error=max_percent_error,
            iterations=1,
            solid_inventory_before=solids_before,
            solid_inventory_after=solids_after,
            phase_residual=phase_residual,
        )

    # -- diagnostics -------------------------------------------------------
    def parent_fraction(self, state: ParticleState, phase: str, initial_moles: float) -> float:
        """Fraction of the initial parent inventory left in each shell (front proxy)."""

        if initial_moles <= 0.0:
            raise ValueError("initial_moles must be positive")
        return [
            state.phases[cell].get(phase, 0.0) / initial_moles for cell in range(self.n_shells)
        ]
