"""V22 staged active-set equilibrium resolution for repeated PHREEQC solves.

V22 keeps the V21 parsing, active-set order, complementarity, diagnostics and
conservation tolerances unchanged.  The only difference is where the final
conservation check of a cell-domain trial result is enforced.  In V21 a
roundoff-level Au residual on the last staged transition raised inside a
chemistry worker before the frozen root mass gate could reject that line-search
trial.  The worker then aborted the whole MPI world instead of letting the
existing total-Newton line search continue.

When installed for staged startup, V22 still checks every intermediate
transition that adds another phase, but returns the final no-violator merged
result without repeating the final conservation check for ``cell_*`` domains.
The unchanged ``ValidatedStartupModel.equilibrium`` gate immediately performs
the same mass-equation check against the original request state and rejects an
invalid trial through ``ChemicalMassTrialFailure`` and the existing line
search.  Direct calls default to the strict V21 final checks, and non-cell
domains (bulk, surface, shared) always keep the strict final checks.
"""
from __future__ import annotations

import copy

from . import startup_phase_active_set_v2 as _v2
from .linked import STOICH, split_phase_blocks
from .startup_phase_active_set_v2 import (
    ACTIVE_SI_TOLERANCE,
    MAX_ACTIVE_SETS,
    PHASE_ELEMENTS,
    SI_TOLERANCE,
    STOICH_ORDER,
    _active_state,
    _block_moles,
    _check_conservation,
    _merge_result,
    _phase_moles,
    _validate_phase_diagnostics,
    _validate_result,
)

PhaseEquilibriumError = _v2.PhaseEquilibriumError


def _defer_final_conservation(state, defer_final_conservation: bool) -> bool:
    return bool(defer_final_conservation) and str(state.domain).startswith("cell_")


def active_set_react(
    react,
    state,
    *,
    si_tolerance=SI_TOLERANCE,
    max_active_sets=MAX_ACTIVE_SETS,
    defer_final_conservation=False,
):
    """React through ``react`` with staged active-set complementarity."""
    if "EQUILIBRIUM_PHASES_RAW" not in state.raw:
        return react(state)
    try:
        fluid, header, blocks, footer = split_phase_blocks(state.raw)
    except (IndexError, ValueError) as error:
        raise PhaseEquilibriumError("Malformed equilibrium phase section") from error
    if not header:
        raise PhaseEquilibriumError("Malformed equilibrium phase section")
    if not blocks:
        raise PhaseEquilibriumError("Equilibrium phase section has no phase blocks")
    unknown = set(blocks) - set(STOICH)
    if unknown:
        raise PhaseEquilibriumError(f"Unknown stored phases: {sorted(unknown)}")
    present = list(blocks)
    moles = _phase_moles(blocks)
    active = {p for p in present if moles[p] > 0.0}
    defer = _defer_final_conservation(state, defer_final_conservation)
    seen = set()
    current = state
    for _ in range(max_active_sets):
        key = frozenset(active)
        if key in seen:
            raise PhaseEquilibriumError("Active-set cycle detected")
        seen.add(key)
        current_blocks = split_phase_blocks(current.raw)[2]
        if active:
            work = _active_state(current, active, header, current_blocks)
            result = react(work)
            _validate_phase_diagnostics(result.diagnostics, STOICH, "active result")
        else:
            work = copy.deepcopy(state)
            work.raw = fluid
            result = react(work)
            for p in present:
                result.diagnostics[f"phase_{p}_mol_per_reference_kg"] = 0.0
        excluded = [p for p in present if p not in active]
        _validate_phase_diagnostics(result.diagnostics, excluded, "active result")
        violators = [p for p in excluded if float(result.diagnostics[f"SI_{p}"]) > si_tolerance]
        merged = _merge_result(result, active, present, header, blocks, footer)
        if violators or not defer:
            _check_conservation(current, merged, current_blocks)
        if not violators:
            _validate_result(merged, active, excluded)
            if not defer:
                _check_conservation(state, merged, blocks)
            return merged
        chosen = max(
            violators,
            key=lambda p: (float(result.diagnostics[f"SI_{p}"]), -STOICH_ORDER.index(p)),
        )
        active.add(chosen)
        current = merged
    raise PhaseEquilibriumError("Active-set iteration limit reached")


def install_active_phase_equilibrium(
    chemistry, *, si_tolerance=SI_TOLERANCE, defer_final_conservation=True
):
    """Wrap ``chemistry.react`` with the V22 staged active-set adapter."""
    if getattr(chemistry, "_active_phase_equilibrium", False):
        raise RuntimeError("Active phase equilibrium adapter already installed")
    original_react = chemistry.react

    def react(state):
        return active_set_react(
            original_react,
            state,
            si_tolerance=si_tolerance,
            defer_final_conservation=defer_final_conservation,
        )

    chemistry.react = react
    chemistry._active_phase_equilibrium = True
    chemistry._active_phase_si_tolerance = si_tolerance
    chemistry._active_phase_version = 3
    chemistry._active_phase_defer_final_conservation = defer_final_conservation
    return chemistry
