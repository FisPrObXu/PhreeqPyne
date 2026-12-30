"""Read closed CFAS saved-state archives. No live engine, MPI or numerical driver."""
from dataclasses import dataclass
from math import isclose
from collections.abc import Mapping

from phreeqpyne.icdr.linked import CHANNELS, CHANNEL_UNITS, ELEMENTS, STOICH, phase_amounts
from .contract import Basis, Particle, Region


def raw_solution_total_elements(raw: str) -> set[str]:
    """Elements present in SOLUTION_RAW -totals; ignores phase blocks."""
    solution = raw.split('EQUILIBRIUM_PHASES_RAW', 1)[0]
    elements = set()
    in_totals = False
    for line in solution.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == '-totals':
            in_totals = True
            continue
        if words[0].startswith('-'):
            in_totals = False
            continue
        if in_totals and len(words) == 2:
            try:
                float(words[1])
            except ValueError:
                continue
            base = words[0].split('(')[0]
            if base in ELEMENTS:
                elements.add(base)
    return elements


def _region(s, capacity, name, radii=None, solids=None):
    if s['domain'] != name or capacity <= 0:
        raise ValueError("region/capacity mismatch")
    fields = {}
    components = []
    for line in s['raw'].splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] in ('-temp', '-pressure'):
            if words[0] in fields:
                raise ValueError("multiple solutions")
            fields[words[0]] = float(words[1])
        if words[0] == '-component':
            components.append(words[1])
        if words[0].endswith('_RAW') and words[0] not in ('SOLUTION_RAW', 'EQUILIBRIUM_PHASES_RAW'):
            raise ValueError("unmapped storage phase")
    phases = phase_amounts(s['raw'])
    basis_solids = STOICH if solids is None else solids
    expected = (set() if name == 'bulk' else set(STOICH)) if solids is None else set(solids)
    if set(components) != expected or len(components) != len(expected) or phases.keys() != expected:
        raise ValueError("unmapped or missing phase in RAW")
    amounts = dict(zip(CHANNELS, s['amounts'], strict=True))
    positive = amounts.pop('charge_positive')
    negative = amounts.pop('charge_negative')
    if not (0 <= positive < float('inf') and 0 <= negative < float('inf')):
        raise ValueError("invalid split charge")
    water = amounts.pop('water')
    d = s['diagnostics']
    diag = {k: d[k] for k in ('pH', 'pe', 'la_AuHS', 'la_Au(HS)2-')
            if k in d and not (k.startswith('la_') and d[k] == -99.99)}
    return Region(name, fields['-temp'] + 273.15, fields['-pressure'] * 101325.,
                  water * capacity, (positive - negative) * capacity,
                  {e: v * capacity for e, v in amounts.items()},
                  {p: phases.get(p, 0.) * capacity for p in basis_solids}, diag, radii)


@dataclass(frozen=True)
class CfasArchive:
    data: Mapping
    dll_sha256: str
    database_sha256: str

    def snapshot(self) -> Particle:
        c = self.data['checkpoint']
        if (c['fixed_bulk'] or c['bulk_minerals'] or c['bulk_gold'] or any(c['export'])
                or len(c['export']) != len(CHANNELS) or c['channel_units'] != CHANNEL_UNITS):
            raise ValueError("requires closed CFAS with aqueous bulk and recognized units")
        faces = c['radial_faces_m']
        if len(faces) != len(c['cells']) + 1 or c['time_s'] != self.data['metrics']['end_time_s']:
            raise ValueError("inconsistent grid or time")
        cells = []
        for i, (s, kg, row) in enumerate(zip(c['cells'], c['capacity_kg'],
                                             self.data['profiles'], strict=True)):
            edges = tuple(faces[i:i+2])
            if (row['cell'] != i or row['capacity_kg'] != kg or
                    edges != (row['inner_radius_m'], row['outer_radius_m'])):
                raise ValueError("profile/checkpoint mismatch")
            cell = _region(s, kg, f'cell_{i}', edges)
            # Serialization cross-check, independent of physical acceptance tolerances.
            for e in ELEMENTS:
                if not isclose(cell.aqueous_mol[e], row[f'aq_{e}_mol'], rel_tol=1e-12):
                    raise ValueError(f"aqueous/profile mismatch {i} {e}")
            for p, n in cell.phases_mol.items():
                if not isclose(n, row[f'phase_{p}_mol'], rel_tol=1e-12):
                    raise ValueError(f"RAW/profile mismatch {i} {p}")
            cells.append(cell)
        return Particle(Basis('IPhreeqc', self.dll_sha256, self.database_sha256, STOICH),
                        c['time_s'], _region(c['bulk'], c['bulk_capacity_kg'], 'bulk'),
                        _region(c['surface'], c['surface_capacity_kg'], 'surface'), tuple(cells))
