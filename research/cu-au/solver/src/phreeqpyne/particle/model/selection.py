"""Pyneral stage-10 P3 phase-selection chemistry (scenario mechanism, not calibrated).

Nucleation suppression of selected product phases: a suppressed phase is
removed from the local equilibrium assemblage (``react_accessible`` inactive
semantics).  Its RAW block is kept in every state with zero moles; any trial
guess the NNLS phase seeder allots to it is returned to the aqueous part
before the equilibrium map, so the active-element mass balance of the coupled
step is unchanged.  Equilibrium constants, the activity model and the database
are untouched.

``shell_scope``:
  * ``all``              -- suppress in every domain;
  * ``except_outermost`` -- suppress in every domain except the outermost
                            shell (``..._shell{n_shells-1}``), an
                            interface-coupled scenario (nucleation allowed
                            only at the fluid-facing rim).

The chemistry is attached to a model built by ``build_stage10_model`` through
``build_phase_selective_model``; nothing in ``stage10_chemistry.py`` or the
shared ``src/`` is modified.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any


import numpy as np  # noqa: E402

from . import chemistry as stage10_chemistry  # noqa: F401  (installs the 15-channel layout first)
from .chemistry import Stage10Chemistry, build_stage10_model  # noqa: E402
from phreeqpyne.icdr.linked import (  # noqa: E402
    CHANNELS, STOICH, phase_amounts, split_phase_blocks,
)
from phreeqpyne.icdr.targeted_coupling import trial_phase_state  # noqa: E402
from phreeqpyne.particle.coupled_vessel import PHASES, phase_vector  # noqa: E402

SHELL_SCOPES = ("all", "except_outermost")
_NON_TARGET_PHASES = {
    "Hematite": "Hematite dissolution belongs to the P2 rate-control domain",
    "Au(element)": "Au(element) is the gold tracer phase, not a P3 phase-selection target",
}


def parse_phase_selection(phase_selection: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(phase_selection or {})
    if not cfg:
        raise ValueError("phase_selection block is required")
    suppressed: list[str] = []
    for phase in cfg.get("suppressed_phases", []) or []:
        name = str(phase)
        if name not in STOICH:
            raise ValueError(f"unknown suppressed phase: {name!r}")
        if name in _NON_TARGET_PHASES:
            raise ValueError(f"{name}: {_NON_TARGET_PHASES[name]}")
        if name not in suppressed:
            suppressed.append(name)
    shell_scope = str(cfg.get("shell_scope", "all"))
    if shell_scope not in SHELL_SCOPES:
        raise ValueError(
            f"unknown shell_scope {shell_scope!r}; expected one of {SHELL_SCOPES}")
    n_shells = cfg.get("n_shells")
    if n_shells is not None:
        n_shells = int(n_shells)
        if n_shells < 2:
            raise ValueError(f"n_shells must be >= 2, got {n_shells}")
    return {
        "suppressed_phases": tuple(suppressed),
        "shell_scope": shell_scope,
        "n_shells": n_shells,
        "label": cfg.get("label"),
        "note": cfg.get("note"),
        "raw": cfg,
    }


class Stage10PhaseSelectiveChemistry(Stage10Chemistry):
    """Stage10Chemistry with per-domain nucleation suppression of product phases."""

    suppressed_phases: tuple[str, ...] = ()
    shell_scope: str = "all"
    n_shells: int | None = None
    phase_selection: dict[str, Any] | None = None

    def _ps_inactive(self, domain: str) -> tuple[str, ...]:
        suppressed = getattr(self, "suppressed_phases", ())
        if not suppressed:
            return ()
        if getattr(self, "shell_scope", "all") == "except_outermost":
            n_shells = getattr(self, "n_shells", None)
            if n_shells is None:
                raise RuntimeError(
                    "shell_scope=except_outermost requires n_shells")
            if domain.endswith(f"_shell{int(n_shells) - 1}"):
                return ()
        return tuple(suppressed)

    def react(self, state):
        inactive = self._ps_inactive(state.domain)
        if not inactive:
            return super().react(state)
        _, _, blocks, _ = split_phase_blocks(state.raw)
        if set(blocks) != set(PHASES):
            # Fluid-only state (diagnose/bulk) or the nested react_accessible
            # call on the already-filtered active-only raw: plain equilibrium
            # map on the assemblage the state actually carries.
            return super().react(state)
        guesses = phase_amounts(state.raw)
        amounts = np.asarray(state.amounts, dtype=float).copy()
        moved = 0.0
        for phase in inactive:
            amount = float(guesses.get(phase, 0.0))
            if not (math.isfinite(amount) and amount >= 0.0):
                raise RuntimeError(
                    f"invalid trial amount for suppressed phase {phase}: {amount}")
            if amount <= 0.0:
                continue
            moved += amount
            for element, count in STOICH[phase].items():
                amounts[CHANNELS.index(element)] += amount * float(count)
        if moved > 0.0:
            pv = phase_vector(state).copy()
            for phase in inactive:
                pv[PHASES.index(phase)] = 0.0
            state = trial_phase_state(state, pv, amounts)
        return self.react_accessible(state, inactive=inactive)

    def phase_selection_metadata(self) -> dict[str, Any] | None:
        ps = getattr(self, "phase_selection", None)
        if not ps:
            return None
        return {
            "type": "stage10_p3_phase_selection_v1",
            "mechanism": "nucleation_suppression_via_react_accessible_inactive_blocks",
            "suppressed_phases": list(self.suppressed_phases),
            "shell_scope": self.shell_scope,
            "n_shells": self.n_shells,
            "label": ps.get("label"),
            "note": ps.get("note"),
            "calibrated": False,
        }


def enable_phase_selection(chemistry: Stage10Chemistry,
                           phase_selection: dict[str, Any],
                           n_shells: int | None = None) -> dict[str, Any]:
    """Attach the phase-selective ``react`` to an existing Stage10Chemistry."""
    ps = parse_phase_selection(phase_selection)
    if not isinstance(chemistry, Stage10Chemistry):
        raise TypeError("phase selection requires a Stage10Chemistry instance")
    if ps["n_shells"] is not None and n_shells is not None:
        if int(ps["n_shells"]) != int(n_shells):
            raise ValueError(
                f"phase_selection n_shells {ps['n_shells']} != model n_shells {n_shells}")
    n_shells = ps["n_shells"] if ps["n_shells"] is not None else n_shells
    if ps["shell_scope"] == "except_outermost" and n_shells is None:
        raise ValueError("shell_scope=except_outermost requires n_shells")
    # The rank-0 MPI proxy (Stage10MpiRmChemistry) marks itself with
    # _keep_class_on_phase_selection: its react() forwards the selection
    # payload to the workers, whose class is Stage10RmPhaseSelectiveChemistry.
    # A local PhreeqcRM chemistry (Stage10RmChemistry) names its
    # phase-selective subclass in _phase_selective_class so the RM engine
    # hosting is kept.
    if (chemistry.__class__ is not Stage10PhaseSelectiveChemistry
            and not getattr(chemistry, "_keep_class_on_phase_selection", False)):
        ps_class = getattr(chemistry, "_phase_selective_class", None)
        chemistry.__class__ = (ps_class if ps_class is not None
                               else Stage10PhaseSelectiveChemistry)
    chemistry.suppressed_phases = ps["suppressed_phases"]
    chemistry.shell_scope = ps["shell_scope"]
    chemistry.n_shells = (None if n_shells is None else int(n_shells))
    chemistry.phase_selection = ps
    return ps


def build_phase_selective_model(series: str, *,
                                phase_selection: dict[str, Any],
                                **kwargs):
    """``stage10_chemistry.build_stage10_model`` with phase selection attached."""
    model, chemistry, paths = build_stage10_model(series, **kwargs)
    try:
        enable_phase_selection(
            chemistry, phase_selection,
            n_shells=int(kwargs.get("n_shells", 4)))
    except Exception:
        model.close()
        chemistry.close()
        raise
    return model, chemistry, paths


__all__ = [
    "SHELL_SCOPES", "parse_phase_selection", "Stage10PhaseSelectiveChemistry",
    "enable_phase_selection", "build_phase_selective_model",
]
