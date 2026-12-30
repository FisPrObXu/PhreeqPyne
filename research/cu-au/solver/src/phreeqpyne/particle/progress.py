"""Opt-in, per-solve monitoring. A flag can only reject a trial."""
from collections import deque
import json
import math

WINDOW = 24


def stall_reason(window, tolerance):
    if len(window) < WINDOW:
        return None
    rows = list(window)[-WINDOW:]
    norms = [r["residual"] for r in rows]
    if any(r["feasible"] for r in rows) or not all(
            math.isfinite(x) and x > 10 * tolerance for x in norms):
        return None
    if min(norms[8:]) < 0.99 * min(norms[:8]):
        return None
    if (sum(r["jacobian"] for r in rows) >= 10
            and not any(r["phase_change"] for r in rows)):
        return "newton_plateau"
    if (all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(norms, norms[2:]))
            and abs(norms[-1] - norms[-2]) > 0.01 * max(norms[-2:])):
        return "period_two"
    return None


def repeated_failure(window, tolerance):
    """Identical failed iterates only. Small but successful updates are progress."""
    if len(window) != WINDOW:
        return None
    first = window[0]
    if not math.isfinite(first["residual"]) or first["residual"] <= 10 * tolerance:
        return None
    if not first.get("point"):
        return None
    for i, row in enumerate(window):
        if (row["feasible"] or row["phase_change"] or row["residual"] != first["residual"]
                or row.get("point") != first["point"] or "alpha" in row
                or (i < WINDOW - 1 and not row["jacobian"])):
            return None
    return "repeated_newton_failure"


def stalled_prefix(trace, tolerance):
    """Conservative experimental rejection flag. Never accepts a nonlinear solve."""
    if len(trace) != 48 or not all(row["jacobian"] for row in trace[:-1]):
        return False
    if any(row["feasible"] or row.get("nonnegative") is not False for row in trace):
        return False
    values = [row["residual"] for row in trace]
    return (all(math.isfinite(v) and v > 10 * tolerance for v in values)
            and min(values) >= 0.8 * max(values))


class Monitor:
    def __init__(self, tolerance, *, repeat=False, prefix48=False):
        self.tolerance = tolerance
        self.repeat = repeat
        self.prefix48 = bool(prefix48)
        self.window = deque(maxlen=WINDOW)
        self.trace = []
        self.first = None

    def iterate(self, i, residual, feasible, phase_change, diag, point=None):
        row = dict(iteration=i + 1, residual=float(residual), feasible=bool(feasible),
                   phase_change=bool(phase_change), jacobian=False)
        if self.repeat:
            from hashlib import sha256
            row["point"] = sha256(b"".join(x.tobytes() for x in point)).hexdigest()
        if diag is not None:
            for key in ("nonnegative", "mismatch_max_ratio", "interface_max_ratio"):
                if key in diag:
                    val = float(diag[key])
                    row[key] = math.isfinite(val) and bool(val) if key == "nonnegative" else (
                        val if math.isfinite(val) else None)
        self.trace.append(row)
        self.window.append(row)
        if not self.first:
            reason = (repeated_failure if self.repeat else stall_reason)(self.window, self.tolerance)
            if reason:
                self.first = dict(iteration=i + 1, reason=reason)
        if not self.first and self.prefix48 and stalled_prefix(self.trace, self.tolerance):
            self.first = dict(iteration=48, reason="infeasible_newton_prefix_48")
        return self.first

    def update(self, event, fields):
        if not self.trace:
            return
        row = self.trace[-1]
        if event == "newton_step":
            row["jacobian"] = True
        elif event == "line_search_accept":
            row.update(direction=fields["kind"], alpha=float(fields["alpha"]),
                       line_search_retries=int(fields["ls_try"]),
                       damped=bool(fields.get("anderson_damped")))
        elif event == "v3_direction":
            row["directions"] = row.get("directions", 0) + 1
            row["dx_scaled_max"] = float(fields["dx_scaled_max"])
            row["box_active"] = int(fields["box_active"])

    def write(self, stream, result):
        payload = dict(result, first=self.first, trace=self.trace)
        stream.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
