"""Exclusive wall times for one serial worker. Nested regions never double count."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter
from unittest.mock import patch

COMPONENTS = ("transport", "chemistry", "nonlinear_iteration", "newton_fallback",
              "conservation", "rollback", "morphology", "checkpoint", "logging",
              "serialization", "scheduler", "other")


class Clock:
    def __init__(self):
        self.seconds = dict.fromkeys(COMPONENTS, 0.0)
        self.calls = Counter()
        self.active = "other"
        self.start = self.last = perf_counter()

    def switch(self, key):
        now = perf_counter()
        self.seconds[self.active] += now - self.last
        self.last = now
        self.active = key

    def timed(self, key, func):
        @wraps(func)
        def measure(*args, **kwargs):
            previous = self.active
            self.switch(key)
            self.calls[key] += 1
            try:
                return func(*args, **kwargs)
            finally:
                self.switch(previous)
        return measure

    def report(self):
        self.switch("other")
        return dict(exclusive_s=self.seconds, calls=dict(self.calls),
                    covered_s=self.last-self.start, scope="serial worker integration and output")


@contextmanager
def measure(runner, rolling, clock):
    from .model import solver, rm_chemistry, conservation, moving_boundary, batch
    from .coupled_vessel import CoupledVessel
    from . import incremental_csv
    from .checkpoint import codec
    from .checkpoint.transaction import AcceptedChemistry

    def profile(scope, key, owner, *attributes):
        for attr in attributes:
            instrumented = clock.timed(key, getattr(owner, attr))
            scope.enter_context(patch.object(owner, attr, instrumented))

    with ExitStack() as scope:
        profile(scope, "transport", CoupledVessel, "_kernel_eval", "_transport_nonactive")
        profile(scope, "chemistry", rm_chemistry.RmDomainEngine, "run_string")
        profile(scope, "nonlinear_iteration", solver, "_solve_v3")
        profile(scope, "newton_fallback", batch._BatchEvaluator, "jacobian")
        profile(scope, "newton_fallback", solver, "_direction_lm", "_direction_newton")
        profile(scope, "conservation", conservation, "step_conservation_report")
        profile(scope, "conservation", conservation.StepConservationMixinV6,
                "_local_rows", "_build_cumulative_global_audit")
        profile(scope, "rollback", moving_boundary.MovingBoundaryVessel, "restore")
        profile(scope, "rollback", AcceptedChemistry, "capture", "restore")
        profile(scope, "morphology", moving_boundary.MovingBoundaryVessel, "_apply_morph")
        profile(scope, "checkpoint", rolling, "begin", "boundary")
        profile(scope, "checkpoint", runner.sd, "checkpoint_hash")
        profile(scope, "logging", incremental_csv.TableJournal, "commit")
        profile(scope, "serialization", incremental_csv, "_encode")
        profile(scope, "serialization", codec, "encode")
        profile(scope, "serialization", runner, "write_json")
        profile(scope, "scheduler", solver, "propose_next_dt")
        yield
