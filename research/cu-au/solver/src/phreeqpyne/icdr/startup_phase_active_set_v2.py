"""V21 staged active-set equilibrium resolution for repeated PHREEQC solves.

The frozen V20 adapter always restarted an enlarged active set from the
unchanged input state.  In official PHREEQC 3.8.6, a roundoff-positive
residual on an otherwise saturated phase can cross the engine's zero-threshold
unstable-phase removal branch during such a restart and dissolve that phase
wholesale alongside a genuinely unstable phase, drifting element totals.

This version preserves the V20 phase parsing, active-set selection order,
complementarity and conservation tolerances but carries the last conserved
equilibrium state forward when adding the next supersaturated phase.  The total
element inventory is unchanged; every transition is checked against its
immediate input and the final result against the original request state.
The PHREEQC executable, database, output options, effective solver tolerances
and acceptance limits are unchanged.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np

from .linked import CHANNELS, STOICH, split_phase_blocks

SI_TOLERANCE = 1e-10
ACTIVE_SI_TOLERANCE = 1e-8
MAX_ACTIVE_SETS = len(STOICH) + 1
PHASE_ELEMENTS = ("Au", "Cu", "Fe", "O", "S")
STOICH_ORDER = tuple(STOICH)


class PhaseEquilibriumError(RuntimeError):
    """Explicit runtime failure of the V21 staged active-set adapter."""


def _block_moles(block: str, phase: str) -> float:
    matches = list(re.finditer(r"(?m)^\s*-moles\s+(\S+)\s*$", block))
    if len(matches) != 1:
        raise PhaseEquilibriumError(f"Incomplete stored phase block: {phase}")
    try:
        value = float(matches[0].group(1))
    except ValueError as error:
        raise PhaseEquilibriumError(f"Non-numeric stored phase stock: {phase}") from error
    if not math.isfinite(value) or value < 0.0:
        raise PhaseEquilibriumError(f"Invalid stored phase stock: {phase}={value!r}")
    return value


def _phase_moles(blocks: dict[str, str]) -> dict[str, float]:
    return {phase: _block_moles(block, phase) for phase, block in blocks.items()}


def _element_footer(active) -> str:
    elements = {e: sum(STOICH[p].get(e, 0) for p in active) for e in PHASE_ELEMENTS}
    for e in sorted({e for p in active for e in STOICH[p]} - set(elements)):
        elements[e] = sum(STOICH[p].get(e, 0) for p in active)
    lines = ["  -eltList\n"]
    lines.extend(f"    {e} {n}\n" for e, n in elements.items() if n)
    lines.append(
        "  -assemblage_totals\nUSE mix none\nUSE reaction none\n"
        "USE reaction_temperature none\nUSE reaction_pressure none\n"
    )
    return "".join(lines)


def _validate_phase_diagnostics(diagnostics: dict, phases, context: str) -> None:
    for phase in phases:
        for key in (f"SI_{phase}", f"phase_{phase}_mol_per_reference_kg"):
            if key not in diagnostics:
                raise PhaseEquilibriumError(f"Missing {context} diagnostic: {key}")
            value = diagnostics[key]
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                raise PhaseEquilibriumError(f"Invalid {context} diagnostic: {key}={value!r}")
            if not math.isfinite(float(value)):
                raise PhaseEquilibriumError(f"Non-finite {context} diagnostic: {key}={value!r}")
        if float(diagnostics[f"phase_{phase}_mol_per_reference_kg"]) < 0.0:
            raise PhaseEquilibriumError(
                f"Negative {context} phase diagnostic: {phase}="
                f"{diagnostics[f'phase_{phase}_mol_per_reference_kg']!r}"
            )


def _check_conservation(state, result, present) -> None:
    input_moles = _phase_moles(present)
    result_parts = split_phase_blocks(result.raw)
    if not result_parts[1]:
        raise PhaseEquilibriumError("Merged equilibrium result lost its phase marker")
    result_blocks = result_parts[2]
    if list(result_blocks) != list(present):
        raise PhaseEquilibriumError("Merged equilibrium result changed the stored phase block set")
    output_moles = _phase_moles(result_blocks)
    measured = np.asarray(result.amounts[:10], dtype=float)
    if measured.shape != (10,) or not np.all(np.isfinite(measured)):
        raise PhaseEquilibriumError("Non-finite aqueous result inventory")
    input_aqueous = np.asarray(state.amounts[:10], dtype=float)
    if input_aqueous.shape != (10,) or not np.all(np.isfinite(input_aqueous)):
        raise PhaseEquilibriumError("Non-finite aqueous input inventory")
    solid_in = np.zeros(10)
    solid_out = np.zeros(10)
    for phase in present:
        coeff = np.asarray([STOICH[phase].get(e, 0.0) for e in CHANNELS[:10]], dtype=float)
        solid_in += input_moles[phase] * coeff
        solid_out += output_moles[phase] * coeff
    total_input = input_aqueous + solid_in
    target = total_input - solid_out
    error = measured - target
    denominator = np.maximum(np.maximum(np.abs(total_input), np.abs(target)), 1e-99)
    limit = np.maximum(1e-12 * denominator, np.sqrt(denominator * 1e-28))
    failed = (np.abs(error) > limit) & (denominator > 1e-28)
    if np.any(failed):
        index = int(np.argmax(np.abs(error) / denominator))
        raise PhaseEquilibriumError(
            f"Active-set element conservation failed: element={CHANNELS[index]}, "
            f"error={error[index]:.17g}, limit={limit[index]:.17g}"
        )


def _validate_result(result, active, excluded) -> None:
    if not isinstance(result.amounts, list) or len(result.amounts) < 13:
        raise PhaseEquilibriumError("Incomplete chemical result state")
    amounts = np.asarray(result.amounts, dtype=float)
    if not np.all(np.isfinite(amounts)):
        raise PhaseEquilibriumError("Non-finite chemical result amounts")
    diagnostics = result.diagnostics
    if not isinstance(diagnostics, dict):
        raise PhaseEquilibriumError("Missing chemical result diagnostics")
    _validate_phase_diagnostics(diagnostics, STOICH, "result")
    for phase in active:
        mole = float(diagnostics[f"phase_{phase}_mol_per_reference_kg"])
        si = float(diagnostics[f"SI_{phase}"])
        if mole > 0.0 and abs(si) > ACTIVE_SI_TOLERANCE:
            raise PhaseEquilibriumError(
                f"Active phase is not at equilibrium: {phase}, moles={mole:.17g}, SI={si:.17g}"
            )
        if mole == 0.0 and si > SI_TOLERANCE:
            raise PhaseEquilibriumError(
                f"Active zero-stock phase remains supersaturated: {phase}, SI={si:.17g}"
            )
    for phase in excluded:
        si = float(diagnostics[f"SI_{phase}"])
        if si > SI_TOLERANCE:
            raise PhaseEquilibriumError(
                f"Excluded phase remains supersaturated: {phase}, SI={si:.17g}"
            )


def _active_state(state, active, header, blocks):
    work = copy.deepcopy(state)
    work.raw = (
        state.raw.partition("EQUILIBRIUM_PHASES_RAW")[0]
        + header
        + "".join(blocks[p] for p in STOICH_ORDER if p in active)
        + _element_footer(active)
    )
    return work


def _merge_result(result, active, present, header, blocks, footer):
    fluid = result.raw.partition("EQUILIBRIUM_PHASES_RAW")[0]
    if active:
        new_parts = split_phase_blocks(result.raw)
        if not new_parts[1]:
            raise PhaseEquilibriumError("Active equilibrium result lost its phase marker")
        _, new_header, new_blocks, _ = new_parts
        missing = set(active) - set(new_blocks)
        if missing:
            raise PhaseEquilibriumError(f"Active result omitted phase blocks: {sorted(missing)}")
        combined = {
            p: (new_blocks[p] if p in active else blocks[p])
            for p in present
        }
    else:
        new_header = header
        combined = dict(blocks)
    merged = copy.deepcopy(result)
    merged.raw = fluid + new_header + "".join(combined.values()) + footer
    for p in present:
        if p not in active:
            merged.diagnostics[f"phase_{p}_mol_per_reference_kg"] = 0.0
    return merged


def active_set_react(react, state, *, si_tolerance=SI_TOLERANCE, max_active_sets=MAX_ACTIVE_SETS):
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
        _check_conservation(current, merged, current_blocks)
        if not violators:
            _validate_result(merged, active, excluded)
            _check_conservation(state, merged, blocks)
            return merged
        chosen = max(
            violators,
            key=lambda p: (float(result.diagnostics[f"SI_{p}"]), -STOICH_ORDER.index(p)),
        )
        active.add(chosen)
        current = merged
    raise PhaseEquilibriumError("Active-set iteration limit reached")


def install_active_phase_equilibrium(chemistry, *, si_tolerance=SI_TOLERANCE):
    """Wrap an instance chemistry.react with the V21 staged active-set adapter."""
    if getattr(chemistry, "_active_phase_equilibrium", False):
        raise RuntimeError("Active phase equilibrium adapter already installed")
    original_react = chemistry.react

    def react(state):
        return active_set_react(
            original_react, state, si_tolerance=si_tolerance
        )

    chemistry.react = react
    chemistry._active_phase_equilibrium = True
    chemistry._active_phase_si_tolerance = si_tolerance
    chemistry._active_phase_version = 2
    return chemistry
