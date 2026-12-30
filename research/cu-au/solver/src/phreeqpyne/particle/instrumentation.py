"""Fingerprints of every evaluated nonlinear trial and issued chemistry command."""
import hashlib
import struct
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from time import perf_counter, process_time

class Meter:
    def __init__(self):
        self.full = hashlib.sha256()
        self.partial = hashlib.sha256()

    def update(self, data):
        self.full.update(data)
        self.partial.update(data)

    def hexdigest(self):
        return self.full.hexdigest()

    def split(self):
        digest = self.partial.hexdigest()
        self.partial = hashlib.sha256()
        return digest

@contextmanager
def observe(runner, meters, record, *, mode="legacy", case=None):
    from .model import solver
    from .model import rm_chemistry as rm
    from .progress import Monitor

    evaluator = solver._BatchEvaluator
    vessel = runner.s10sc3.Stage10StepConsRateControlledVesselV6V3
    original_solve, original_restore = solver._solve_v3, vessel.restore
    original_eval, original_jac = evaluator.evaluate_all, evaluator.jacobian
    engine = rm.RmDomainEngine
    run_string = engine.run_string
    trajectory, commands = meters
    calls = dict(evaluations=0, jacobians=0, commands=0, restores=0)
    solves = []
    restore_time = 0.0

    def absorb(array):
        trajectory.update(struct.pack("<Q", array.size))
        trajectory.update(array.tobytes())

    def command(self, text):
        data = text.encode("utf8")
        commands.update(struct.pack("<Q", len(data)))
        commands.update(data)
        calls["commands"] += 1
        return run_string(self, text)

    def evaluate(self, xs):
        calls["evaluations"] += 1
        trajectory.update(b"E")
        for x in xs:
            absorb(x)
        ev = original_eval(self, xs)
        for key in ("b_eq", "p_eq", "residual", "profiles_active", "source"):
            for row in ev[key]:
                absorb(row)
        absorb(ev["new_bulk_active"])
        return ev

    def jacobian(self, *values, **kwargs):
        calls["jacobians"] += 1
        trajectory.update(b"J")
        matrix = original_jac(self, *values, **kwargs)
        absorb(matrix)
        return matrix

    def solve(self, dt):
        start, cpu = perf_counter(), process_time()
        counts = calls.copy()
        result = dict(t=float(self.time_s), dt=float(dt), success=False,
                      presolve=bool(getattr(self, "_in_presolve", False)),
                      cached=self._v3_precomputed is not None)
        if mode != "legacy":
            self._progress_monitor = (Monitor(self.tol, repeat=True, prefix48=True)
                                      if mode == "repeat_prefix48_v1" else
                                      Monitor(self.tol, repeat=mode.endswith("repeat_v2")))
            self._reject_stalls = mode in ("guard_v1", "repeat_v2", "repeat_prefix48_v1")
        try:
            ev, n = original_solve(self, dt)
            result.update(success=True, iterations=int(n))
            return ev, n
        finally:
            result.update(wall_s=perf_counter()-start, cpu_s=process_time()-cpu)
            result.update({k: calls[k]-v for k,v in counts.items()})
            if mode != "legacy":
                self._progress_monitor.write(diagnostics, result)
                self._progress_monitor = None
            solves.append(result)

    def restore(self, snapshot):
        nonlocal restore_time
        start = perf_counter()
        try:
            return original_restore(self, snapshot)
        finally:
            restore_time += perf_counter()-start
            calls["restores"] += 1

    with ExitStack() as scope:
        if mode != "legacy":
            diagnostics = scope.enter_context((case / "nonlinear.jsonl").open("x", encoding="utf-8"))
        from .nonlinear import accelerate
        scope.enter_context(accelerate(runner, record))
        scope.enter_context(patch.object(engine, "run_string", command))
        scope.enter_context(patch.object(evaluator, "evaluate_all", evaluate))
        scope.enter_context(patch.object(evaluator, "jacobian", jacobian))
        scope.enter_context(patch.object(solver, "_solve_v3", solve))
        scope.enter_context(patch.object(vessel, "restore", restore))
        yield
    if not solves or not calls["evaluations"] or not calls["commands"]:
        raise RuntimeError("missing instrumentation")
    record.update(solves=solves, counts=calls, trajectory=trajectory.hexdigest(),
                  command_sha256=commands.hexdigest(), restore_s=restore_time)
