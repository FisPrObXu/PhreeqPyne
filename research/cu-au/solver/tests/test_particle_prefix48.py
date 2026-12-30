"""Synthetic solver diagnostics and reset/replay bookkeeping. No chemical engine required."""
from collections import deque
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from phreeqpyne.particle.configuration import validate
from phreeqpyne.particle.progress import Monitor, stalled_prefix

TOL = 1e-5
MODE = "repeat_prefix48_v1"


def prefix(n=48, value=1.):
    return [dict(jacobian=i < n - 1, feasible=False, nonnegative=False, residual=value)
            for i in range(n)]


@pytest.mark.parametrize("n, expected", [(47, False), (48, True), (49, False)])
def test_prefix_is_checked_once_before_current_jacobian(n, expected):
    assert stalled_prefix(prefix(n), TOL) is expected


@pytest.mark.parametrize("field,value", [
    ("feasible", True), ("jacobian", False), ("nonnegative", True), ("nonnegative", None),
    ("nonnegative", 0), ("residual", math.nan), ("residual", math.inf),
    ("residual", -math.inf), ("residual", math.nextafter(0.8, 0.)),
])
def test_a_single_counterexample_protects_trial(field, value):
    rows = prefix()
    rows[9][field] = value
    assert not stalled_prefix(rows, TOL)


def test_missing_and_boundary_values():
    rows = prefix()
    rows[-1]["residual"] = 0.8
    assert stalled_prefix(rows, TOL)
    del rows[-1]["nonnegative"]
    assert not stalled_prefix(rows, TOL)
    assert not stalled_prefix(prefix(value=10*TOL), TOL)
    assert stalled_prefix(prefix(value=math.nextafter(10*TOL, math.inf)), TOL)


@pytest.mark.parametrize("rollback", [None, "legacy"])
def test_prefix_requires_verified_rollback(rollback):
    execution = dict(nonlinear=MODE)
    if rollback:
        execution["rollback"] = rollback
    config = dict(schema_version="stage10_p4_taa_release_v2", series=["B"], execution=execution)
    with pytest.raises(ValueError, match="repeat_prefix48_v1 needs rm_cells_v1"):
        validate(config, Obj(series="B", audit="legacy"), None)


def advance(monitor, n, *, moving):
    for i in range(n):
        point = [np.array([1. + i if moving else 1.])]
        monitor.iterate(i, .5, False, False, {"nonnegative":False}, point)
        monitor.update("newton_step", {})
    return monitor.first


def test_repeat_has_priority_and_older_mode_does_not_gain_prefix():
    assert advance(Monitor(TOL, repeat=True), 48, moving=True) is None
    assert advance(Monitor(TOL, repeat=True, prefix48=True), 48, moving=True) == {
        "iteration":48, "reason":"infeasible_newton_prefix_48"}
    assert advance(Monitor(TOL, repeat=True, prefix48=True), 48, moving=False) == {
        "iteration":24, "reason":"repeated_newton_failure"}


def test_observer_and_replay_with_isolated_stage10_layout(tmp_path):
    # Like the worker, install the 15-channel layout in a fresh process. Other
    # regression files import the incompatible earlier channel layout at collection.
    script = Path(__file__).resolve()
    env = dict(os.environ, PYTHONPATH=str(script.parents[1] / "src"))
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script)],
                   cwd=tmp_path, check=True, env=env)


def check_observer_rebuilds_window_per_solve_and_after_resume(tmp_path, monkeypatch):
    from phreeqpyne.particle import instrumentation, nonlinear
    from phreeqpyne.particle.model import rm_chemistry as rm, solver

    # Exercise the real observe() wrapper, retaining the same model across contexts.
    # Stub just the expensive engine and evaluators that its counters require.
    model = Obj(tol=TOL, time_s=1800., _v3_precomputed=None)
    runner = Obj(s10sc3=Obj(Stage10StepConsRateControlledVesselV6V3=Obj(restore=None)))
    monkeypatch.setattr(nonlinear, "accelerate", lambda *args: nullcontext())
    monkeypatch.setattr(rm.RmDomainEngine, "run_string", lambda *args: None)
    monkeypatch.setattr(solver._BatchEvaluator, "evaluate_all",
                        lambda *args: dict(b_eq=[], p_eq=[], residual=[], profiles_active=[],
                                          source=[], new_bulk_active=np.array([])))

    def solve(self, count):
        assert self._reject_stalls and not self._progress_monitor.trace
        solver._BatchEvaluator.evaluate_all(None, [])
        rm.RmDomainEngine.run_string(None, "stub")
        return advance(self._progress_monitor, count, moving=True), count

    monkeypatch.setattr(solver, "_solve_v3", solve)
    for segment, lengths in (("run", (47, 1)), ("resume", (1, 48))):
        case = tmp_path / segment
        case.mkdir()
        meters = (instrumentation.Meter(), instrumentation.Meter())
        with instrumentation.observe(runner, meters, {}, mode=MODE, case=case):
            for n in lengths:
                flag, _ = solver._solve_v3(model, n)
                assert bool(flag) == (n == 48)
                assert model._progress_monitor is None
        records = [json.loads(line) for line in (case / "nonlinear.jsonl").read_text().splitlines()]
        assert [len(r["trace"]) for r in records] == list(lengths)


def check_known_domain_full_replay_saves_cell_before_equilibrium(monkeypatch, invalid):
    from phreeqpyne.particle.checkpoint.chemistry import RollingBasis
    from phreeqpyne.particle.model import rm_chemistry as rm

    calls = []
    engine = Obj(rm_id=22, domain="shell")

    def save(handle, buf, length):
        assert handle == engine.rm_id and length > 4
        calls.append("save")
        buf[:4] = b"seed"
        return 4

    def execute(self, text):
        calls.append(text)
        return "equilibrated"

    monkeypatch.setattr(rm.RmDomainEngine, "run_string", execute)
    cache = RollingBasis(Obj(save=save, lib=Obj(pyneral_basis=lambda *a: None)))
    cache.chem = Obj(_loaded=set(), _engines={"shell":engine}, _engine_knobs_block=lambda: "KNOBS")
    cache.signature = lambda _: "current"
    cache.recent["shell"] = deque([[11, "stale", None, None]], maxlen=1)
    prefix_text = "SOLUTION_RAW 1\n -temp 240\n -pressure 33\nEND\n"
    tail = ("SOLUTION_MODIFY 1\n -total_h 111\n -total_o 55\n -cb 0\n -mass_water 1\n -totals\n"
            + "".join(f"  {e} 0.1\n" for e in rm.STAGE10_ELEMENTS)
            + "RUN_CELLS\n -cells 1\nEND\n")
    with cache.watch():
        if invalid:
            with pytest.raises(ValueError, match="complete native RAW"):
                rm.RmDomainEngine.run_string(engine, prefix_text.removesuffix("END\n") + tail)
            assert calls == [] and cache.recent["shell"][-1][0] == 11
            return
        assert rm.RmDomainEngine.run_string(engine, prefix_text + tail) == "equilibrated"
    assert calls == [prefix_text, "save", tail]
    cache.chem._loaded.add("shell")
    anchor, = cache.capture()["shell"]
    assert anchor["signature"] == "current" and anchor["first"] == anchor["last"]
    assert anchor["first"]["parameters"]["props"] == [240, 33, 111, 55, 0, 1]
    assert anchor["first"]["parameters"]["amounts"] == [0.1] * len(rm.STAGE10_ELEMENTS)
    assert cache.recent["shell"][-1][2][0] == b"seed"


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patches:
        check_observer_rebuilds_window_per_solve_and_after_resume(Path.cwd(), patches)
    for malformed in (False, True):
        with pytest.MonkeyPatch.context() as patches:
            check_known_domain_full_replay_saves_cell_before_equilibrium(patches, malformed)
