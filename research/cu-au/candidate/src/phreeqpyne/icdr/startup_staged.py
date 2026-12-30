"""V16 cold-start experiment, two V15 diagonal stages, never the default.

For the total atoms N and the integrated *transport* G of a native V15
step of length gamma*h, form B=N_n+beta*G_1 and solve the second diagonal
from B. Accumulate beta*Q_1 + Q_2 exactly once. Neither intermediate state
is a new physical checkpoint. With an unsplit BE map this is the stiffly
accurate SDIRK2 formula. Here outer exchange, inner BE and equilibrium
remain ordered, so no global order is assumed. No autonomous reaction
time or fixed boundary source is allowed in this experiment.
"""
import copy
import math

import numpy as np

from .fe_time import TotalNewtonFailure
from .linked import CHANNELS
from .startup import increment_state
from .startup_projected import SurfaceProjectedStartupModel


GAMMA = 1 - 1 / math.sqrt(2)
BETA = (1 - GAMMA) / GAMMA
OUTER = "bulk_to_surface_mol"
INNER = "surface_to_interior_mol"
CELLS = "cell_net_transport_mol"


def shifted(state, native_delta, capacity):
    """Build an uncommitted stage RHS, in mol, eq or kg per reference kg.

    Preserve original raw guesses and mineral inventory unless obtaining a
    nonnegative partition requires moving atoms from solid into solution.
    Free water has its own transport ledger. H and O are total atoms.
    """
    if not math.isfinite(capacity) or capacity <= 0 or len(native_delta) != len(CHANNELS):
        raise ValueError("Invalid reference water capacity or channel count")
    change = BETA * np.asarray(native_delta, dtype=float) / capacity
    a = [math.fsum((u, v)) for u, v in zip(state.amounts, change)]
    if not all(map(math.isfinite, a)) or min(a[10:]) < 0 or a[12] <= 0:
        raise TotalNewtonFailure("Infeasible V16 charge or solvent stage RHS")
    if min(a[:10]) < 0:
        if state.domain == "bulk":
            raise TotalNewtonFailure("Negative V16 bulk element, no clipping")
        try:
            return increment_state(state, change[:10], a[12], a[10:12])[0]
        except ValueError as exc:
            raise TotalNewtonFailure("No nonnegative V16 stage partition") from exc
    result = copy.deepcopy(state)
    result.amounts = a
    return result


def combine(first, second):
    """Weighted signed native amounts. No absolute values or inventory fit."""
    result = {}
    for name in (OUTER, INNER, CELLS):
        a, b = (np.asarray(r[name], dtype=float) for r in (first, second))
        if a.shape != b.shape or a.shape[-1] != len(CHANNELS):
            raise ValueError("Incompatible native transport reports")
        net = BETA * a + b
        if not np.isfinite(net).all():
            raise TotalNewtonFailure("Nonfinite V16 flux")
        result[name] = net.tolist()
    return result


class StagedStartupModel(SurfaceProjectedStartupModel):
    algorithm = "InteriorTotalNewton_V16_StagedSplitBE_EXPERIMENTAL"

    def _diagonal(self, stage, h):
        report = super().step(h)
        return dict(stage=stage, native_dt_s=h, report=report,
                    nonlinear_iterations=copy.deepcopy(self.iteration_log),
                    mapping=copy.deepcopy(self.pool.last_mapping))

    def step(self, dt):
        if not math.isfinite(dt) or dt <= 0 or self.time_s + dt <= self.time_s:
            raise ValueError("Positive representable physical interval required")
        source = self.snapshot()
        history = copy.deepcopy(self.pool.history)
        mapping = copy.deepcopy(self.pool.last_mapping)
        start = self.time_s
        h = GAMMA * dt
        self.last_staged_trial = dict(start_s=start, dt_s=dt, gamma=GAMMA, beta=BETA)
        self.last_nonlinear_trial = None
        try:
            first = self._diagonal(1, h)
            first["trial_checkpoint"] = self.checkpoint()
            self.last_staged_trial["first"] = first
            r = first["report"]
            net = np.asarray(r[CELLS])
            if net.shape != (len(self.cells), len(CHANNELS)):
                raise ValueError("Missing cell transport increments")
            # Return to N_n, including original mineral and solver state.
            # The only stage-one contribution is the signed transport RHS.
            self.restore(source)
            outer = np.asarray(r[OUTER])
            inner = np.asarray(r[INNER])
            self.bulk = shifted(self.bulk, -outer, self.bulk_capacity)
            self.surface = shifted(self.surface, outer-inner, self.surface_capacity)
            self.cells = [shifted(s, q, w) for s, q, w in zip(self.cells, net, self.capacity)]
            rhs_drift = {k: (v-self.initial[k])/max(abs(self.initial[k]), 1e-25)
                         for k, v in self.inventory().items()}
            self.last_staged_trial["rhs_relative_drift"] = rhs_drift
            if not all(math.isfinite(x) and abs(x) <= 1e-7 for x in rhs_drift.values()):
                raise TotalNewtonFailure("V16 uncommitted stage RHS violates conservation")
            # Stage time is a quadrature coordinate only. The public clock
            # advances once, after both V15 nonlinear checks have passed.
            self.time_s = start + (1-GAMMA)*dt
            second = self._diagonal(2, h)
            s = second["report"]
            self.last_staged_trial["second"] = second
            report = combine(r, s)
            self.time_s = start + dt
            self.iteration_log = [dict(row, stage=stage["stage"])
                                  for stage in (first, second) for row in stage["nonlinear_iterations"]]
            self.rejected_chemical_trials = r["rejected_chemical_trials"] + s["rejected_chemical_trials"]
            report.update(algorithm=self.algorithm, relative_drift=s["relative_drift"],
                          chemical_cell_calls=r["chemical_cell_calls"] + s["chemical_cell_calls"],
                          newton_iterations=r["newton_iterations"] + s["newton_iterations"],
                          work_times={k: r["work_times"][k]+s["work_times"][k] for k in s["work_times"]},
                          diagonal_stages=self.last_staged_trial)
            return report
        except BaseException:
            self.last_staged_trial["last_nonlinear_trial"] = self.last_nonlinear_trial
            self.last_nonlinear_trial = self.last_staged_trial
            self.inner.clear_source_mol()
            self.restore(source)
            self.pool.history, self.pool.last_mapping = history, mapping
            raise
