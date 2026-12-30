"""Synthetic dimensionless norm sequences. A flag must never accept a state."""
import io
import json

import pytest
from phreeqpyne.particle.progress import Monitor, WINDOW


def run(residuals, *, jac=True, changed=(), feasible=()):
    monitor = Monitor(1e-6)
    for i, residual in enumerate(residuals):
        monitor.iterate(i, residual, i in feasible, i in changed, None)
        if jac:
            monitor.update("newton_step", {})
    return monitor


def test_repeatable_period_two_and_newton_stalls():
    oscillation = run([1., 1.4] * 12, jac=False)
    assert oscillation.first == {"iteration": WINDOW, "reason": "period_two"}
    plateau = run([10.] * 36)
    assert plateau.first == {"iteration": WINDOW, "reason": "newton_plateau"}
    buf = io.StringIO()
    plateau.write(buf, {"success": False})
    output = json.loads(buf.getvalue())
    assert output["first"] == plateau.first and len(output["trace"]) == 36


@pytest.mark.parametrize("norms, options", [
    ([1.] * 23, {}),
    ([0.997 ** i for i in range(36)], {}),
    ([1.] * 24, {"changed": (10,)}),
    ([1.] * 24, {"feasible": (10,)}),
    ([1.] * 24, {"jac": False}),
    ([1e-6] * 24, {}),
    ([1.] * 23 + [float("inf")], {}),
])
def test_guard_preserves_progress_and_ambiguous_candidates(norms, options):
    assert run(norms, **options).first is None


@pytest.mark.parametrize("change", ["same", "step", "phase", "point", "residual", "no_jacobian"])
def test_repeat_requires_identical_iterates_without_updates(change):
    import numpy as np
    probe = Monitor(1e-5, repeat=True)
    for i in range(WINDOW):
        x = np.array([1. if i != 5 or change != "point" else 1.0000000001])
        residual = .5 if i != 5 or change != "residual" else .50000000001
        probe.iterate(i, residual, False, change == "phase" and i == 5, None, [x])
        if i != 5 or change != "no_jacobian":
            probe.update("newton_step", {})
        if i == 5 and change == "step":
            probe.update("line_search_accept", {"kind":"newton", "alpha":1e-10, "ls_try":33})
    assert bool(probe.first) == (change == "same")
