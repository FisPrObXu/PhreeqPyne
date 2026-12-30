"""Read-only radial replacement histories for Pyneral particle CSV exports.

The tracked object is a material shell index in a single representative grain.
The driver already multiplied intensive amounts by current capacity. Never
apply capacity again, or take an arithmetic average of local weight fractions.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby, zip_longest
from math import fsum, isclose, isfinite
from typing import Iterable, Mapping

PHASES = ("Hematite", "Chalcopyrite_alpha", "Bornite_alpha", "Pyrite",
          "Magnetite", "Chalcocite_alpha", "Cu_element", "Au_element")
CODES = ("Hem", "Ccp", "Bn", "Py", "Mag", "Cc", "Cu", "Au")
# Stoichiometric atoms per formula unit in the archived pure-phase model.
ATOMS = {"Cu": (0, 1, 5, 0, 0, 2, 1, 0), "Fe": (2, 1, 1, 1, 3, 0, 0, 0),
         "S": (0, 2, 4, 2, 0, 1, 0, 0)}
Row = Mapping[str, str]


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _match(a, b, label, atol=1e-23):
    _check(isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=1e-10, abs_tol=atol),
           f"{label}: {a} vs {b}")


@dataclass(frozen=True)
class Inventory:
    """Extensive quantities per grain in one radial interval, in PHASES order."""
    mol: tuple[float, ...]
    grams: tuple[float, ...]

    def __post_init__(self):
        _check(len(self.mol) == len(self.grams) == len(PHASES), "phase count")
        for n, g in zip(self.mol, self.grams):
            _check(isfinite(n) and n >= 0 and isfinite(g) and g >= 0
                   and (n == 0) == (g == 0), "invalid phase inventory")

    def element_mol(self, element: str) -> float:
        return fsum(n * c for n, c in zip(self.mol, ATOMS[element]))

    def wt_pct(self) -> tuple[float | None, ...]:
        """Five-phase denominator only. No solid mass gives undefined fractions."""
        total = fsum(self.grams[:5])
        return tuple(100 * g / total if total else None for g in self.grams[:5])

    def check_equal(self, other: Inventory):
        for i, phase in enumerate(PHASES):
            _match(self.mol[i], other.mol[i], phase + " mol")
            _match(self.grams[i], other.grams[i], phase + " g", 1e-21)

    @classmethod
    def from_row(cls, row: Row) -> Inventory:
        def amounts(field):
            return tuple(float(row[f"phase_{p}_{field}"]) for p in PHASES)

        inv = cls(amounts("mol"), amounts("mass_g"))
        _match(fsum(inv.grams[:5]), float(row["five_phase_mass_g"]), "five phase mass", 1e-21)
        for phase, pct in zip(PHASES, inv.wt_pct()):
            stored = row[f"mass_frac_{phase}"]
            if pct is None:
                _check(stored in ("", None), "fraction for empty solid")
            else:
                _check(abs(pct - 100 * float(stored)) <= 1e-8, phase + " wt%")
        return inv


def _pool(items, weights=None):
    weights = (1.,) * len(items) if weights is None else weights
    def combine(field):
        return tuple(fsum(w * q for w, q in zip(weights, values))
                     for values in zip(*(getattr(s, field) for s in items)))
    return Inventory(combine("mol"), combine("grams"))


@dataclass(frozen=True)
class Frame:
    """One accepted snapshot, faces in micrometres, ordered from centre to rim."""
    time_s: float
    faces_um: tuple[float, ...]
    shells: tuple[Inventory, ...]

    def __post_init__(self):
        _check(isfinite(self.time_s) and self.time_s >= 0, "time")
        f = self.faces_um
        _check(self.shells and len(f) == len(self.shells) + 1 and f[0] == 0 and
               all(isfinite(b) and a < b for a, b in zip(f, f[1:])), "radial faces")

    @property
    def grain(self):
        return _pool(self.shells)

    def rebin(self, edges=(0., .25, .5, .75, 1.)) -> Frame:
        """Eulerian r/R bins. Assume uniform inventories per shell envelope volume.

        Rebin amounts, then form ratios. Never use these moving windows as
        material labels or infer sub-cell reaction fronts from the overlap.
        """
        _check(len(edges) >= 2 and edges[0] == 0 and edges[-1] == 1
               and all(a < b for a, b in zip(edges, edges[1:])), "r/R bounds")
        faces = tuple(r * self.faces_um[-1] for r in edges)
        bins = []
        for left, right in zip(faces, faces[1:]):
            fractions = tuple(max(0., min(b, right)**3 - max(a, left)**3) / (b**3 - a**3)
                              for a, b in zip(self.faces_um, self.faces_um[1:]))
            bins.append(_pool(self.shells, fractions))
        result = Frame(self.time_s, faces, tuple(bins))
        self.grain.check_equal(result.grain)
        return result


def frames(trajectory: Iterable[Row], timeline: Iterable[Row], n_shells: int,
           *, reset_after_s: tuple[float, ...] = ()):
    """Stream matching shell and grain records from zero, with explicit restarts.

    For stitched historical archives specify the end time of every non-final
    segment. Only the very next step may restart at index one.
    """
    groups = groupby(trajectory, key=lambda r: (int(r["step_index"]), float(r["time_s"])))
    last = -1.
    expected = 0
    resets = iter(reset_after_s)
    reset = next(resets, None)
    identity = None
    for step, (group, total) in enumerate(zip_longest(groups, timeline)):
        _check(group is not None and total is not None, "missing frame")
        (index, shell_t), records = group
        records = tuple(records)
        t = float(total["time_s"])
        if reset is not None and last == reset and step:
            expected = 1
            reset = next(resets, None)
        _check(index == int(total["step_index"]) == expected and t == shell_t and
               t > last and (step > 0 or t == 0), "step order")
        expected += 1
        last = t
        if identity is None:
            identity = (total["series"], total["particle_id"])
        _check((total["series"], total["particle_id"]) == identity, "grain changed")
        _check(len(records) == n_shells, "missing or duplicate shell")
        faces = [0.]
        shells = []
        for k, row in enumerate(records):
            _check(row["scope"] == "shell" and row["basis"] == "per_particle" and
                   int(row["shell_index"]) == k and float(row["time_s"]) == t and
                   (row["series"], row["particle_id"]) == identity, "shell identity")
            _match(float(row["faces_um_low"]), faces[-1], "disconnected shell")
            faces.append(float(row["faces_um_high"]))
            inv = Inventory.from_row(row)
            for e in ATOMS:
                _match(inv.element_mol(e), float(row[f"solid_{e}_mol"]), e)
            shells.append(inv)
        _match(faces[-1], float(total["current_boundary_R_um"]), "outer radius")
        frame = Frame(t, tuple(faces), tuple(shells))
        frame.grain.check_equal(Inventory.from_row(total))
        yield frame
    _check(identity is not None, "empty history")
    _check(reset is None, "unmatched segment boundary")


def progress(initial: Inventory, current: Inventory) -> float | None:
    """Fraction of initial Hem depleted. May be negative on net accumulation."""
    return 1 - current.mol[0] / initial.mol[0] if initial.mol[0] else None


def crossings(series: Iterable[tuple[float, Inventory]], fractions=(.1, .5, .9, 1.)):
    """First observed crossings in seconds, without assuming monotone depletion.

    For right censoring the lower bound is the last sample. A later reversal
    is flagged separately. Exhaustion uses exact stored zero, never rounding.
    """
    trace = [(t, inv.mol[0]) for t, inv in series]
    _check(trace and trace[0][0] == 0 and trace[0][1] > 0, "initial Hem")
    _check(all(isfinite(b) and a < b for (a, _), (b, _) in zip(trace, trace[1:])), "time")
    for q in fractions:
        _check(0 < q <= 1, "threshold")
        below = [n == 0 if q == 1 else 1 - n / trace[0][1] >= q for t, n in trace]
        i = next((i for i, flag in enumerate(below) if flag), None)
        yield dict(fraction=q, lower_s=trace[i-1 if i is not None else -1][0],
                   upper_s=None if i is None else trace[i][0],
                   right_censored=i is None, recrossed=i is not None and not all(below[i:]))
