"""Single-solve Jacobian experiment. No cross-solve, cross-cell or approximate matches."""
from __future__ import annotations

from math import isfinite

import numpy as np


def _arrays(values):
    return tuple((a.shape, a.dtype.str, a.tobytes()) for a in values)


class MatrixTrial:
    """Compare repeated builds before permitting a finite number of reuses.

    The evaluator owns the fixed step, transport operators and initial states.
    Holding references avoids aliasing after Python object-id recycling.
    Nonlinear residuals and feasibility are always evaluated by the original solver.
    """
    def __init__(self, *, active):
        self.active = active
        self.stats = dict(requests=0, builds=0, eligible=0, reused=0,
                          refreshes=0, disagreements=0, unstable_pairs=0)
        self._clear()

    def _clear(self):
        self.owner = self.evaluation = self.key = self.matrix = None
        self.confirmed = False
        self.skipped = 0

    def request(self, owner, xs, ev, eps_rel, build):
        stats = self.stats
        stats["requests"] += 1
        if not (isfinite(eps_rel) and eps_rel > 0):
            self._clear()
            raise ValueError("invalid finite-difference step")
        key = (float(eps_rel), float(owner.dt), owner.warm_phase_seed,
               *(_arrays(rows) for rows in (xs, owner.scales, ev["residual"], ev["b_eq"], ev["p_eq"])))
        if owner is not self.owner or ev is not self.evaluation or key != self.key:
            self._clear()
        checking = self.confirmed
        if checking and self.skipped < 4:
            stats["eligible"] += 1
            self.skipped += 1
            if self.active:
                stats["reused"] += 1
                return self.matrix.copy()
        elif checking:
            self.skipped = 0
            stats["refreshes"] += 1
        stats["builds"] += 1
        try:
            fresh = build()
            if fresh.ndim != 2 or not np.isfinite(fresh).all():
                self._clear()
                return fresh
            same = self.matrix is not None and _arrays([fresh]) == _arrays([self.matrix])
            if not same:
                stats["unstable_pairs"] += int(self.matrix is not None)
                stats["disagreements"] += int(checking)
                self.skipped = 0
            self.confirmed = same
            self.owner, self.evaluation = owner, ev
            self.key = key
            self.matrix = fresh.copy()
            return fresh
        except Exception:
            self._clear()
            raise
