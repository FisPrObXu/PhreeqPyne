"""PHREEQC adapter for the engine-neutral chemical state interface."""
from __future__ import annotations

from .contract import Basis
from .engine_state_interface import (
    STATE_INTERFACE_CAVEAT,
    STATE_SCHEMA,
    state_to_payload,
    validate_payload,
)
from .equilibrium import LocalState

PHREEQC_ENGINE = "IPhreeqc"
PHREEQC_UNMAPPED_CONSTRAINTS = (
    "solid_solutions",
    "gas_phase",
    "kinetics",
    "surface",
)


class PhreeqcStateAdapter:
    """Export verified IPhreeqc local states as portable inventory payloads."""

    def __init__(self, basis: Basis) -> None:
        if not isinstance(basis, Basis) or basis.engine != PHREEQC_ENGINE:
            raise ValueError("PHREEQC adapter requires an IPhreeqc Basis")
        self._basis = basis

    @property
    def basis(self) -> Basis:
        return self._basis

    def to_payload(self, state: LocalState) -> dict:
        if not isinstance(state, LocalState) or state.basis != self._basis:
            raise ValueError("state basis does not match PHREEQC adapter basis")
        payload = state_to_payload(state)
        validate_payload(payload)
        return payload

    def capabilities(self) -> dict:
        return {
            "engine": self._basis.engine,
            "engine_sha256": self._basis.engine_sha256,
            "database_sha256": self._basis.database_sha256,
            "interface_schema": STATE_SCHEMA,
            "fixed_stoichiometry_solids": sorted(self._basis.solids),
            "unmapped_constraints": list(PHREEQC_UNMAPPED_CONSTRAINTS),
            "portable_inventory_view": True,
            "native_state_portable": False,
            "production_entry_replaced": False,
            "caveat": STATE_INTERFACE_CAVEAT,
        }
