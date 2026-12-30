"""Isolated, closed local equilibrium proposal. No transport or commit authority."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import fsum, isclose, isfinite
from pathlib import Path
from typing import Protocol

from phreeqpyne.icdr.linked import CHANNELS, ELEMENTS, STOICH, ChemicalState, SavedStateChemistry
from .archive import _region, raw_solution_total_elements
from .contract import Basis, Region


@dataclass(frozen=True)
class LocalState:
    basis: Basis
    region: Region
    # Opaque to callers. This token cannot be passed between engines.
    native_state: bytes
    reference_kg: float

    def __post_init__(self):
        if not isinstance(self.native_state, bytes) or not self.native_state:
            raise ValueError('missing native state')
        if not isfinite(self.reference_kg) or self.reference_kg <= 0:
            raise ValueError('invalid reference mass')
        if self.region.phases_mol.keys() != self.basis.solids.keys() or any(
                not v.keys() <= self.region.aqueous_mol.keys() for v in self.basis.solids.values()):
            raise ValueError('invalid closed system basis')

    def total(self, e):
        return fsum([self.region.aqueous_mol[e], *(
            self.basis.solids[p].get(e, 0.) * n for p,n in self.region.phases_mol.items())])


class EquilibriumBackend(Protocol):
    basis: Basis
    def propose(self, state: LocalState) -> LocalState: ...


def checked_proposal(backend: EquilibriumBackend, old: LocalState) -> LocalState:
    """Check one closed call in isolation. No absolute relaxation for trace elements."""
    if old.basis != backend.basis:
        raise ValueError('wrong engine, database or phase mapping')
    new = backend.propose(old)
    a, b = old.region, new.region
    if (new.basis != old.basis or new.reference_kg != old.reference_kg or
            a.aqueous_mol.keys() != b.aqueous_mol.keys() or
            (a.name,a.radii_m,a.temperature_K,a.pressure_Pa,a.charge_eq) !=
            (b.name,b.radii_m,b.temperature_K,b.pressure_Pa,b.charge_eq)):
        raise ValueError('changed local constraints')
    for e in a.aqueous_mol:
        if not isclose(new.total(e), old.total(e), rel_tol=1e-7, abs_tol=0.):
            raise ValueError(f'element imbalance {e}')
    return new


class PhreeqcLocal:
    """Borrow an already configured SavedStateChemistry with a declared solid basis."""
    def __init__(self, engine: SavedStateChemistry, solids=None,
                 trace_policy: str = 'verbatim'):
        if trace_policy not in ('verbatim', 'preserve_absent_raw'):
            raise ValueError('unknown trace policy')
        self.engine = engine
        self._default_solids = solids is None
        self.trace_policy = trace_policy
        self.basis = Basis('IPhreeqc', sha256(Path(engine._dll).read_bytes()).hexdigest(),
                           sha256(Path(engine._database).read_bytes()).hexdigest(),
                           STOICH if solids is None else solids)

    def propose(self, state: LocalState) -> LocalState:
        if state.basis != self.basis:
            raise ValueError('incompatible native state')
        r, kg = state.region, state.reference_kg
        raw_elements = (raw_solution_total_elements(state.native_state.decode('utf-8'))
                        if self.trace_policy == 'preserve_absent_raw' else set(ELEMENTS))
        preserved = {e: r.aqueous_mol[e] for e in ELEMENTS
                     if e not in raw_elements and r.aqueous_mol[e] > 0.0}
        aqueous = dict(r.aqueous_mol)
        for e in preserved:
            aqueous[e] = 0.0
        values = dict(aqueous, water=r.water_kg, charge_positive=max(r.charge_eq,0.),
                      charge_negative=max(-r.charge_eq,0.))
        if values.keys() != set(CHANNELS):
            raise ValueError('unsupported component mapping')
        inp = ChemicalState(state.native_state.decode('utf-8'),
                            [values[k]/kg for k in CHANNELS], dict(r.diagnostics), r.name)
        # None keeps the CFAS bulk convention; explicit mappings require every listed phase.
        mapping = None if self._default_solids else self.basis.solids
        # This adapter only accepts the CFAS archived solution/assemblage format.
        original = _region(asdict(inp), kg, r.name, r.radii_m, solids=mapping)
        if (original.phases_mol != r.phases_mol or original.temperature_K != r.temperature_K
                or original.pressure_Pa != r.pressure_Pa):
            raise ValueError('native phase or T/P mismatch')
        try:
            result = self.engine.react(inp)
        except Exception:
            self.engine.reset_engine(r.name)
            raise
        proposed = _region(asdict(result), kg, r.name, r.radii_m, solids=mapping)
        if preserved:
            proposed = replace(proposed, aqueous_mol={
                **proposed.aqueous_mol, **preserved})
        return LocalState(self.basis, proposed, result.raw.encode('utf-8'), kg)
