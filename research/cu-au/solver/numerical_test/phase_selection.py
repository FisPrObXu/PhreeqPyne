"""Pyneral Stage-10 Stage B phase-selection chemistry (v2; synthetic scenario).

Extends the frozen Stage A ``stage10_phase_selection.py`` module with the
``outermost_only`` shell scope required by the Stage B pre-registration while
preserving the existing ``all`` and ``except_outermost`` scopes:

  * ``all``              -- suppress in every domain;
  * ``except_outermost`` -- suppress in every domain except the outermost shell;
  * ``outermost_only``   -- suppress only in the outermost shell
                            (``..._shell{n_shells-1}``).

Hematite and Au(element) remain protected and cannot be suppressed. MPI RM
proxies are rejected explicitly because their copied worker-side class is the
frozen Stage A v1 selector; Stage B uses the local serial RM or IPhreeqc
backend (rm_threads=1, mpi_ranks=1).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any


import numpy as np  # noqa: E402

from . import chemistry as stage10_chemistry  # noqa: F401  (installs the 15-channel layout first)
from .chemistry import Stage10Chemistry, build_stage10_model  # noqa: E402
from .selection import (  # noqa: E402
    Stage10PhaseSelectiveChemistry,
    _NON_TARGET_PHASES,
)
from .rm_chemistry import Stage10RmChemistry  # noqa: E402
from phreeqpyne.icdr.linked import (  # noqa: E402
    CHANNELS, STOICH, phase_amounts, split_phase_blocks,
)
from phreeqpyne.icdr.targeted_coupling import trial_phase_state  # noqa: E402
from phreeqpyne.particle.coupled_vessel import PHASES, phase_vector  # noqa: E402

SHELL_SCOPES = ("all", "except_outermost", "outermost_only")
METADATA_TYPE = "stage10_p3_phase_selection_v2"
_MECHANISM = "nucleation_suppression_via_react_accessible_inactive_blocks"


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


class Stage10PhaseSelectiveChemistryV2(Stage10PhaseSelectiveChemistry):
    """Stage A phase selector with the additional ``outermost_only`` scope."""

    suppressed_phases: tuple[str, ...] = ()
    shell_scope: str = "all"
    n_shells: int | None = None
    phase_selection: dict[str, Any] | None = None

    def _is_outermost(self, domain: str) -> bool:
        n_shells = getattr(self, "n_shells", None)
        if n_shells is None:
            raise RuntimeError(
                f"shell_scope={getattr(self, 'shell_scope', None)!r} requires n_shells")
        return domain.endswith(f"_shell{int(n_shells) - 1}")

    def _ps_inactive(self, domain: str) -> tuple[str, ...]:
        suppressed = getattr(self, "suppressed_phases", ())
        if not suppressed:
            return ()
        scope = getattr(self, "shell_scope", "all")
        if scope == "all":
            return tuple(suppressed)
        if scope == "except_outermost":
            return () if self._is_outermost(domain) else tuple(suppressed)
        if scope == "outermost_only":
            return tuple(suppressed) if self._is_outermost(domain) else ()
        raise RuntimeError(f"unsupported shell_scope: {scope!r}")

    def react(self, state):
        inactive = self._ps_inactive(state.domain)
        if not inactive:
            return super().react(state)
        _, _, blocks, _ = split_phase_blocks(state.raw)
        if set(blocks) != set(PHASES):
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
            "type": METADATA_TYPE,
            "mechanism": _MECHANISM,
            "suppressed_phases": list(self.suppressed_phases),
            "shell_scope": self.shell_scope,
            "n_shells": self.n_shells,
            "label": ps.get("label"),
            "note": ps.get("note"),
            "protects_hematite": True,
            "protects_au_element": True,
            "calibrated": False,
            "synthetic": True,
        }


class Stage10RmPhaseSelectiveChemistryV2(Stage10PhaseSelectiveChemistryV2,
                                          Stage10RmChemistry):
    """Local PhreeqcRM hosting with the v2 phase-selection reactor.

    MRO keeps the v2 ``react``/``_ps_inactive`` in front of
    ``Stage10RmChemistry.react`` so persistent/replay RM engines and the
    15-channel layout remain intact.
    """


def enable_phase_selection(chemistry: Stage10Chemistry,
                           phase_selection: dict[str, Any],
                           n_shells: int | None = None) -> dict[str, Any]:
    """Attach the v2 phase-selective ``react`` to an existing chemistry."""
    ps = parse_phase_selection(phase_selection)
    if not isinstance(chemistry, Stage10Chemistry):
        raise TypeError("phase selection requires a Stage10Chemistry instance")
    if ps["n_shells"] is not None and n_shells is not None:
        if int(ps["n_shells"]) != int(n_shells):
            raise ValueError(
                f"phase_selection n_shells {ps['n_shells']} != model n_shells {n_shells}")
    n_shells = ps["n_shells"] if ps["n_shells"] is not None else n_shells
    if ps["shell_scope"] in ("except_outermost", "outermost_only") and n_shells is None:
        raise ValueError(f"shell_scope={ps['shell_scope']} requires n_shells")
    if getattr(chemistry, "_keep_class_on_phase_selection", False):
        raise ValueError(
            "stage10_phase_selection_v2 does not support the MPI RM proxy; "
            "use the local serial RM backend (rm_threads=1, mpi_ranks=1) or IPhreeqc")
    if not isinstance(chemistry, Stage10PhaseSelectiveChemistryV2):
        if isinstance(chemistry, Stage10RmChemistry):
            chemistry.__class__ = Stage10RmPhaseSelectiveChemistryV2
        else:
            chemistry.__class__ = Stage10PhaseSelectiveChemistryV2
    chemistry.suppressed_phases = ps["suppressed_phases"]
    chemistry.shell_scope = ps["shell_scope"]
    chemistry.n_shells = (None if n_shells is None else int(n_shells))
    chemistry.phase_selection = ps
    return ps


def build_phase_selective_model(series: str, *,
                                phase_selection: dict[str, Any],
                                **kwargs):
    """``stage10_chemistry.build_stage10_model`` with v2 phase selection."""
    initial = kwargs.pop("initial_equilibrium", None)
    if initial is None:
        initial = True  # candidate is v6_stepcons only
    model, chemistry, paths = build_stage10_model(series, initial_equilibrium=False, **kwargs)
    try:
        enable_phase_selection(
            chemistry, phase_selection,
            n_shells=int(kwargs.get("n_shells", 4)))
        if initial:
            from .initial_equilibrium import apply_initial_equilibrium
            apply_initial_equilibrium(model)
    except Exception:
        model.close()
        chemistry.close()
        raise
    return model, chemistry, paths


__all__ = [
    "SHELL_SCOPES", "METADATA_TYPE", "parse_phase_selection",
    "Stage10PhaseSelectiveChemistryV2",
    "Stage10RmPhaseSelectiveChemistryV2",
    "enable_phase_selection", "build_phase_selective_model",
]
