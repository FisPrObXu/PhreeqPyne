"""Unified adaptive stage-10 coupled solver (v3 numerics profile).

One Newton implementation serves the serial IPhreeqc backend, the threaded
PhreeqcRM backend and the MPI proxy because every equilibrium map goes through
``stage10_mpi_solver.equilibrate_items`` (serial fallback when
``chemistry.react_batch`` is absent).  The dynamics, nonlinear residual,
Jacobian perturbation and candidate feasibility diagnostics are identical to
the stage-05/07/10 chain; only the globalization and step-control layer are
new:

* initial-equilibrium warm start (base/states come from the t=0 pre-solve);
* linear extrapolation guess from the two previous accepted states;
* scaled residual convergence with non-monotone Armijo line search;
* trust-region/positive lower-bound active-set linear steps;
* Levenberg-Marquardt (pseudo-transient-like) regularization fallback when the
  pure Newton direction fails to produce an acceptable step;
* Anderson fixed-point acceleration with a positivity-damping progress
  guard that switches to the bounded Newton/LM path when damping stops
  making headway or the residual stops improving;
* active-phase change diagnostics for every iterate;
* dt memory/proportional controller helpers and a precomputed-solution cache
  so a dt/2 pre-solve can be committed as the accepted step without re-solving.

The existing legacy/v2 solvers remain untouched and are still selected by
their own installers.
"""
from __future__ import annotations

import copy
import types
from math import isfinite
from typing import Any, Callable, Optional

import numpy as np

from phreeqpyne.particle.coupled_vessel import (
    ACTIVE, ACTIVE_NAMES, CANDIDATE_VERSIONS, CHANNELS, MATRIX,
    PHASES as SOLVER_PHASES, phase_vector,
)
from phreeqpyne.particle.vessel import ELEMENT_CHANNELS, StepRejected

from .batch import (
    _BatchEvaluator,
    _emit as _emit_mpi,
    flattened_residual,
)

SOLVER_VERSION_V3 = "stage10_v6_anderson_newton_stepcons_r1_2026-12-23"
SOLVER_IMPL_V3 = "stage10_solver_v3.unified_batch_anderson_newton_v6_stepcons_r1"
SOLVER_STRATEGY_V3 = "v3_anderson_newton_globalized"


def _emit(self, event: str, **fields: Any) -> None:
    monitor = getattr(self, "_progress_monitor", None)
    if monitor is not None:
        monitor.update(event, fields)
    _emit_mpi(self, event, **fields)


def _pack(x_list) -> np.ndarray:
    return np.concatenate([np.asarray(x, dtype=float).ravel() for x in x_list])


def _unpack(vec: np.ndarray, shapes) -> list[np.ndarray]:
    out = []
    pos = 0
    for shape in shapes:
        n = int(np.prod(shape))
        out.append(np.asarray(vec[pos:pos + n], dtype=float).reshape(shape))
        pos += n
    return out


def _active_totals_by_class(model) -> list[np.ndarray]:
    mat_act = MATRIX[:, list(ACTIVE)]
    out = []
    for item in model.classes:
        rows = []
        for state in item["states"]:
            amounts = np.asarray(state.amounts, dtype=float)
            pv = phase_vector(state)
            rows.append(amounts[list(ACTIVE)] + pv @ mat_act)
        out.append(np.asarray(rows, dtype=float))
    return out


def hem_caps_signature(model) -> tuple | None:
    """Canonical per-domain signature of active ``hem_step_caps`` (or None)."""
    caps = getattr(model, "hem_step_caps", None)
    if caps is None:
        return None
    if not isinstance(caps, dict):
        raise ValueError(
            f"hem_step_caps must be a dict or None, got {type(caps).__name__}")
    parts: list[tuple[str, float, float]] = []
    for domain in sorted(caps, key=lambda d: str(d)):
        pair = caps[domain]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"hem_step_caps[{domain!r}] must be (stored, permitted), got {pair!r}")
        stored = float(pair[0])
        permitted = float(pair[1])
        if not (isfinite(stored) and isfinite(permitted)
                and stored >= 0.0 and permitted >= 0.0):
            raise ValueError(
                f"invalid hem_step_caps[{domain!r}] = ({stored!r}, {permitted!r})")
        parts.append((str(domain), stored, permitted))
    return tuple(parts)


def phase_kinetics_caps_signature(model) -> tuple | None:
    """Canonical per-domain signature of active ``phase_kinetics_step_caps``."""
    caps = getattr(model, "phase_kinetics_step_caps", None)
    if caps is None:
        return None
    if not isinstance(caps, dict):
        raise ValueError(
            "phase_kinetics_step_caps must be a dict or None, got "
            f"{type(caps).__name__}")
    parts: list[tuple[str, tuple[tuple[str, float], ...]]] = []
    for domain in sorted(caps, key=lambda d: str(d)):
        by_phase = caps[domain]
        if not isinstance(by_phase, dict):
            raise ValueError(
                f"phase_kinetics_step_caps[{domain!r}] must be a mapping, got "
                f"{by_phase!r}")
        phase_parts: list[tuple[str, float]] = []
        for phase in sorted(by_phase, key=lambda p: str(p)):
            cap = float(by_phase[phase])
            if not (isfinite(cap) and cap >= 0.0):
                raise ValueError(
                    f"invalid phase_kinetics_step_caps[{domain!r}][{phase!r}] = "
                    f"{by_phase[phase]!r}")
            phase_parts.append((str(phase), cap))
        parts.append((str(domain), tuple(phase_parts)))
    return tuple(parts)


def state_signature(model) -> tuple:
    """Exact structural signature used to validate a cached pre-solution."""
    parts: list[Any] = [float(model.time_s)]
    parts.append(tuple(float(v) for v in np.asarray(model.bulk.amounts, dtype=float)))
    for item in model.classes:
        parts.append(str(item["name"]))
        parts.append(float(item["count"]))
        for state, cap in zip(item["states"], item["capacities"]):
            parts.append(tuple(float(v) for v in np.asarray(state.amounts, dtype=float)))
            parts.append(tuple(float(v) for v in phase_vector(state)))
            parts.append(float(cap))
    parts.append(tuple(float(v) for v in np.asarray(model.channel_inventory(), dtype=float)))
    if hasattr(model, "initial_inventory"):
        parts.append(tuple(float(v) for v in np.asarray(model.initial_inventory, dtype=float)))
    if hasattr(model, "_released_mol"):
        parts.append(float(model._released_mol))
    parts.append(("hem_step_caps", hem_caps_signature(model)))
    parts.append(("phase_kinetics_step_caps", phase_kinetics_caps_signature(model)))
    return tuple(parts)


def validate_precomputed_cache(model, cache, dt: float) -> tuple[bool, str]:
    """Validate a cached pre-solution against dt, state and active phase caps."""
    if not isinstance(cache, dict):
        return False, "malformed_cache"
    try:
        cached_dt = float(cache["dt"])
        dt_f = float(dt)
    except (KeyError, TypeError, ValueError):
        return False, "dt_malformed"
    dt_ok = abs(cached_dt - dt_f) <= 1e-6 * max(1.0, abs(dt_f))
    sig_now = state_signature(model)
    caps_now = hem_caps_signature(model)
    pk_caps_now = phase_kinetics_caps_signature(model)
    sig_ok = cache.get("signature") == sig_now
    caps_present = "hem_caps_signature" in cache
    caps_cached = cache.get("hem_caps_signature")
    caps_ok = caps_present and caps_cached == caps_now
    pk_present = "phase_kinetics_caps_signature" in cache
    pk_cached = cache.get("phase_kinetics_caps_signature")
    pk_caps_ok = pk_present and pk_cached == pk_caps_now
    pk_events_ok = True
    if pk_caps_now is not None:
        events = cache.get("phase_kinetics_eval_events")
        pk_events_ok = isinstance(events, list)
    if dt_ok and sig_ok and caps_ok and pk_caps_ok and pk_events_ok:
        return True, "ok"
    reasons: list[str] = []
    if not dt_ok:
        reasons.append("dt_mismatch")
    if not caps_ok:
        reasons.append(
            "hem_step_caps_signature_missing" if not caps_present
            else "hem_step_caps_mismatch")
    if not pk_caps_ok:
        reasons.append(
            "phase_kinetics_caps_signature_missing" if not pk_present
            else "phase_kinetics_caps_mismatch")
    if not pk_events_ok:
        reasons.append("phase_kinetics_eval_events_missing")
    if not sig_ok:
        reasons.append("state_or_dt_mismatch")
    return False, "+".join(reasons)


def _projected_cumulative_global_drift(model, ev):
    """Signed cumulative ELEMENT_CHANNELS drift of the candidate state.

    Mirrors MovingBoundaryVessel._transport_inventory_from_amounts and the
    independent exploration gate, but uses the equilibrium states and bulk
    vector already computed by the coupled solver (pre-commit).
    """
    initial = np.asarray(model.initial_inventory, dtype=float)
    new_bulk = np.asarray(ev["new_bulk_nonactive"], dtype=float).copy()
    new_bulk[list(ACTIVE)] = np.asarray(ev["new_bulk_active"], dtype=float)
    base = model._state_copy(model.bulk)
    base.amounts = new_bulk.tolist()
    inv = np.asarray(
        model._region_totals(base, float(model.bulk_water_kg)), dtype=float)
    for j, item in enumerate(model.classes):
        caps = np.asarray(item["capacities"], dtype=float)
        count = float(item["count"])
        for state_j, cap in zip(ev["eq_states"][j], caps):
            inv = inv + np.asarray(
                model._region_totals(state_j, float(cap) * count), dtype=float)
        for shell_mol in item["inert_shell_mol"]:
            inv[CHANNELS.index("Fe")] += 2.0 * float(shell_mol)
            inv[CHANNELS.index("O")] += 3.0 * float(shell_mol)
    drift = {}
    max_abs = 0.0
    for element in ELEMENT_CHANNELS:
        idx = CHANNELS.index(element)
        denom = abs(float(initial[idx]))
        if denom <= 0.0:
            denom = 1.0
        value = (inv[idx] - initial[idx]) / denom
        drift[element] = float(value)
        max_abs = max(max_abs, abs(float(value)))
    return float(max_abs), drift


def _stepcons_audit_only(model) -> bool:
    if getattr(model, "numerics_profile", None) == "v6_stepcons":
        return True
    sc = getattr(model, "step_conservation_settings", None)
    return bool(isinstance(sc, dict) and sc.get("enabled"))


def _candidate_cumulative_guard(model, ev, diag, guard_factor: float) -> None:
    """Record projected cumulative global drift.

    v5_refbudget and earlier profiles enforced this as a hard candidate
    feasibility gate.  v6_stepcons demotes it to audit-only and never alters
    ``diag["feasible"]`` on this basis; single-step conservation is enforced
    separately in ``_local_rows``.
    """
    if not (guard_factor > 0.0 and diag is not None):
        return
    control = getattr(model, "control", None)
    if control is None or not hasattr(model, "initial_inventory"):
        return
    audit_only = _stepcons_audit_only(model)
    base_feasible = bool(diag.get("feasible", False))
    diag["base_feasible"] = base_feasible
    diag["cumulative_guard_factor"] = float(guard_factor)
    try:
        max_drift, drift_by = _projected_cumulative_global_drift(model, ev)
        limit = (float(control.global_element_residual_max)
                 * float(guard_factor))
        ok = bool(isfinite(max_drift) and isfinite(limit)
                  and limit > 0.0 and max_drift <= limit)
        diag["projected_cumulative_global_drift_max"] = float(max_drift)
        diag["projected_cumulative_global_drift_by_element"] = drift_by
        diag["cumulative_guard_limit"] = float(limit)
        diag["cumulative_guard_ok"] = ok
    except Exception as exc:
        diag["projected_cumulative_global_drift_max"] = float("inf")
        diag["projected_cumulative_global_drift_by_element"] = {}
        diag["cumulative_guard_limit"] = float("nan")
        diag["cumulative_guard_ok"] = False
        diag["cumulative_guard_error"] = f"{type(exc).__name__}: {exc}"
    if audit_only:
        diag["cumulative_guard_audit_ok"] = bool(diag.get("cumulative_guard_ok", False))
        diag["cumulative_guard_enforced"] = False
        diag["cumulative_guard_audit_only"] = True
        diag["cumulative_guard_mode"] = "audit_only_v6"
        if "global_budget_ok" in diag:
            diag["global_budget_audit_ok"] = bool(diag.get("global_budget_ok"))
            diag["global_budget_enforced"] = False
            diag["global_budget_audit_only"] = True
            diag["global_budget_mode"] = "audit_only_v6"
        diag["feasible"] = bool(
            diag.get("finite", False)
            and diag.get("nonnegative", False)
            and diag.get("mismatch_ok", False)
            and diag.get("interface_ok", False))
        diag["feasible_basis"] = (
            "single_step_candidate_checks_excluding_cumulative_global_budget_v6")
    else:
        diag["cumulative_guard_mode"] = "enforced_v5"
        diag["feasible"] = bool(base_feasible and diag["cumulative_guard_ok"])


def _phase_sets(p_eq) -> list[list[tuple[int, ...]]]:
    out = []
    for arr in p_eq:
        p = np.asarray(arr, dtype=float)
        shell_sets = []
        for row in p:
            shell_sets.append(tuple(int(i) for i, v in enumerate(row) if float(v) > 0.0))
        out.append(shell_sets)
    return out


def _fixed_point_active(ev) -> np.ndarray:
    """Scaled-space fixed-point map G(x)=P(x)+p_eq(x)@M for F=G-x."""
    mat_act = MATRIX[:, list(ACTIVE)]
    parts = []
    for j in range(len(ev["profiles_active"])):
        parts.append((np.asarray(ev["profiles_active"][j], dtype=float)
                      + np.asarray(ev["p_eq"][j], dtype=float) @ mat_act).ravel())
    return np.concatenate(parts)


def _solve_bounded_lstsq(A: np.ndarray, b: np.ndarray,
                         lower: np.ndarray, upper: np.ndarray,
                         max_active_iter: Optional[int] = None) -> np.ndarray:
    """Approximate bounded least squares min ||A d - b|| with box bounds."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = int(A.shape[1])
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    d = np.zeros(n, dtype=float)
    free = np.ones(n, dtype=bool)
    max_it = int(max_active_iter or (2 * n + 4))
    for _ in range(max_it):
        if np.any(free):
            A_f = A[:, free]
            rhs = b - A[:, ~free] @ d[~free] if np.any(~free) else b
            sol, *_ = np.linalg.lstsq(A_f, rhs, rcond=None)
            d[free] = sol
        d[~free] = np.clip(d[~free], lower[~free], upper[~free])
        lo_viol = free & (d < lower - 1e-6)
        hi_viol = free & (d > upper + 1e-6)
        if not (np.any(lo_viol) or np.any(hi_viol)):
            break
        scale = np.maximum(1.0, np.maximum(np.abs(lower), np.abs(upper)))
        viol = np.where(lo_viol, (lower - d) / scale, -np.inf)
        viol = np.where(hi_viol, (d - upper) / scale, viol)
        idx = int(np.argmax(viol))
        if lo_viol[idx]:
            d[idx] = lower[idx]
        else:
            d[idx] = upper[idx]
        free[idx] = False
    return np.clip(d, lower, upper)


def _direction_newton(J: np.ndarray, res: np.ndarray,
                      lower: np.ndarray, upper: np.ndarray):
    delta = _solve_bounded_lstsq(J, -res, lower, upper)
    lin_res = float(np.max(np.abs(J @ delta + res))) if res.size else 0.0
    return delta, lin_res


def _direction_lm(J: np.ndarray, res: np.ndarray, lam: float,
                  lower: np.ndarray, upper: np.ndarray):
    n = J.shape[1]
    diag = np.sum(J * J, axis=0)
    diag_scale = np.maximum(diag, 1e-12)
    lam_eff = float(lam) * diag_scale
    A_aug = np.vstack([J, np.diag(np.sqrt(lam_eff))])
    b_aug = np.concatenate([-res, np.zeros(n, dtype=float)])
    delta = _solve_bounded_lstsq(A_aug, b_aug, lower, upper)
    lin_res = float(np.max(np.abs(J @ delta + res))) if res.size else 0.0
    return delta, lin_res


def propose_next_dt(
    dt_accepted: float,
    iterations: int,
    *,
    max_dt: float,
    growth_factor: float = 2.0,
    iter_threshold: int = 100,
    last_rejected_dt: Optional[float] = None,
    cooldown_steps: int = 0,
    reject_ceiling_factor: float = 0.75,
) -> tuple[float, float, bool]:
    """Proportional growth from iteration cost plus rejection memory.

    Returns ``(next_dt, raw_growth_factor, ceiling_applied)``.  The accepted
    step is never shrunk here; the rejection ceiling only limits growth during
    the cooldown window after a failed step-size attempt.
    """
    dt_acc = float(dt_accepted)
    max_dt = float(max_dt)
    factor = 1.0
    if (int(iterations) >= 0 and int(iter_threshold) > 0
            and float(iterations) <= float(iter_threshold)):
        frac = max(0.0, 1.0 - float(iterations) / float(iter_threshold))
        factor = 1.0 + (float(growth_factor) - 1.0) * frac
    nxt = min(max_dt, dt_acc * factor)
    min_dt = max(0.0, min(dt_acc, max_dt))
    nxt = max(nxt, min_dt)
    ceiled = False
    if (int(cooldown_steps) > 0
            and last_rejected_dt is not None
            and float(last_rejected_dt) > 0.0
            and 0.0 < float(reject_ceiling_factor) < 1.0):
        ceiling = float(reject_ceiling_factor) * float(last_rejected_dt)
        if nxt > ceiling:
            capped = max(min_dt, ceiling)
            ceiled = bool(capped < nxt)
            nxt = capped
    return float(nxt), float(factor), bool(ceiled)


def _guess_from_history(self, total_old, scales):
    """Return (x_list, mode, metadata) using last two accepted states."""
    meta = {"extrapolation_used": False, "reason": None}
    hist = list(getattr(self, "_v3_history", []))
    now = float(self.time_s)
    # Keep only states not in the future (protects checkpoint restores).
    hist = [h for h in hist if float(h["time_s"]) <= now + 1e-6]
    if hist and abs(float(hist[-1]["time_s"]) - now) > 1e-6:
        hist = []
    if len(hist) >= 2:
        h0, h1 = hist[-2], hist[-1]
        dt_last = float(h1["time_s"]) - float(h0["time_s"])
        if dt_last > 0.0:
            try:
                ratio = float(self._v3_current_dt) / dt_last
            except Exception:
                ratio = 0.0
            shapes_match = (
                len(h0["x"]) == len(h1["x"]) == len(total_old)
                and all(np.asarray(a).shape == np.asarray(b).shape
                        for a, b in zip(h0["x"], total_old))
            )
            if shapes_match and np.isfinite(ratio) and ratio > 0.0:
                x_guess = []
                ok = True
                max_dev = 0.0
                for j in range(len(total_old)):
                    a = np.asarray(h0["x"][j], dtype=float)
                    b = np.asarray(h1["x"][j], dtype=float)
                    cand = b + ratio * (b - a)
                    if not np.all(np.isfinite(cand)):
                        ok = False
                        break
                    cand = np.maximum(cand, 0.0)
                    dev = float(np.max(np.abs(cand - total_old[j])
                                       / np.maximum(np.abs(scales[j]), 1e-30)))
                    max_dev = max(max_dev, dev)
                    x_guess.append(cand)
                if ok and max_dev <= 5.0:
                    meta.update({
                        "extrapolation_used": True,
                        "ratio": ratio,
                        "dt_last_s": dt_last,
                        "max_scaled_deviation": max_dev,
                    })
                    return x_guess, "extrapolated", meta
                meta["reason"] = ("nonfinite" if not ok
                                  else f"max_scaled_deviation={max_dev:.3g}>5")
                return [x.copy() for x in total_old], "extrapolated_fallback", meta
            meta["reason"] = "incompatible_history"
        else:
            meta["reason"] = "nonpositive_history_dt"
    else:
        meta["reason"] = "insufficient_history"
    return [x.copy() for x in total_old], "old", meta


def _solve_v3(self, dt: float):
    cfg = dict(getattr(self, "_v3_solver_cfg", {}))
    ls_max = int(cfg.get("ls_max_tries", 30))
    ls_max_attempts = max(1, ls_max)
    nonmono_window = int(cfg.get("nonmonotone_window", 5))
    nonmono_factor = float(cfg.get("nonmonotone_factor", 10.0))
    trust = float(cfg.get("trust_scaled_step", 0.0))
    box_step = float(cfg.get("box_step", 1.0))
    pt_lam0 = float(cfg.get("pt_lambda_initial", 1e-3))
    pt_lam_min = float(cfg.get("pt_lambda_min", 1e-9))
    pt_growth = float(cfg.get("pt_lambda_growth", 2.0))
    pt_decay = float(cfg.get("pt_lambda_decay", 2.0))
    pt_lam_max = float(cfg.get("pt_lambda_max", 1e6))
    pt_max_steps = int(cfg.get("pt_max_steps", 8))
    lam_state = pt_lam0
    aa_enabled = bool(cfg.get("anderson_enabled", True))
    aa_m = int(cfg.get("anderson_history", 10))
    aa_ridge_rel = float(cfg.get("anderson_ridge_rel", 1e-12))
    aa_beta_max = float(cfg.get("anderson_beta_max", 20.0))
    aa_stall_trim = int(cfg.get("anderson_stall_trim", 20))
    aa_stall_limit = int(cfg.get("anderson_stall_limit", 60))
    aa_damped_switch_limit = int(cfg.get("anderson_damped_switch_limit", 20))
    aa_rnorm_limit = float(cfg.get("anderson_rnorm_limit", 5.0))
    aa_trust = float(cfg.get("anderson_trust_scaled", 0.0))
    aa_progress_rtol = float(cfg.get("anderson_progress_rtol", 0.0))
    aa_phase_reset = bool(cfg.get("anderson_reset_on_phase_change", False))
    phase_reset_tol = float(cfg.get("phase_change_reset_tol", 0.0))
    phase_reset_repeat_window = int(
        cfg.get("phase_change_reset_repeat_window", 0))
    phase_key_history: list = []
    aa_newton_min_accepts = int(
        cfg.get("anderson_newton_min_accepts", 1))
    aa_adaptive_trust = float(cfg.get("anderson_adaptive_trust", 0.0))
    aa_trust_min = float(cfg.get("anderson_trust_min", 0.05))
    aa_trust_max = float(cfg.get("anderson_trust_max", 20.0))
    aa_ls_factor = float(cfg.get("anderson_ls_factor", 0.0))
    aa_ls_steps = int(cfg.get("anderson_ls_steps", 3))
    aa_mixing = float(cfg.get("anderson_mixing", 1.0))
    aa_project_neg = bool(cfg.get("anderson_project_negatives", False))
    warm_phase_seed = bool(cfg.get("warm_phase_seed", False))
    warm_phase_track = bool(cfg.get("warm_phase_track", True))
    cumulative_guard_factor = float(cfg.get("cumulative_guard_factor", 1.0))
    if not isfinite(cumulative_guard_factor) or cumulative_guard_factor < 0.0:
        cumulative_guard_factor = 0.0
    cumulative_guard_factor = min(1.0, cumulative_guard_factor)
    if aa_enabled:
        aa_enabled = bool(aa_m >= 1 and aa_beta_max > 0.0
                          and aa_ridge_rel >= 0.0
                          and aa_stall_trim >= 1 and aa_stall_limit >= 1
                          and aa_damped_switch_limit >= 1)

    prev_ctx = getattr(self, "_n2_context", None)
    prev_mode = getattr(self, "_n2_active_mode", None)
    attempts = getattr(self, "_n2_attempts", None)
    if attempts is None:
        attempts = []
        self._n2_attempts = attempts

    # -- cached dt/2 preliminary commit path --------------------------------
    cache = getattr(self, "_v3_precomputed", None)
    if cache is not None:
        self._v3_precomputed = None
        reusable, cache_reason = validate_precomputed_cache(self, cache, dt)
        if reusable:
            self._n2_context = "v3_precomputed"
            self._n2_active_mode = "cached"
            _emit(self, "attempt_start", context="v3_precomputed", mode="cached",
                  strategy="v3_anderson_reused", dt=float(dt),
                  start_time_s=float(self.time_s))
            ev = cache["ev"]
            replay = getattr(self, "_replay_phase_kinetics_evals", None)
            if callable(replay):
                replay(copy.deepcopy(cache.get("phase_kinetics_eval_events") or []))
            iterations = int(cache["iterations"])
            attempts.append({
                "context": "v3_precomputed", "mode": "cached",
                "strategy": "v3_anderson_reused", "dt_s": float(dt),
                "ok": True, "iterations": iterations, "reused": True,
                "anderson_steps": int(cache.get("anderson_steps", 0)),
                "newton_steps": int(cache.get("newton_steps", 0)),
            })
            _emit(self, "v3_precomputed_reused", dt=float(dt),
                  iterations=iterations, start_time_s=float(self.time_s))
            _emit(self, "attempt_done", context="v3_precomputed", mode="cached",
                  strategy="v3_anderson_reused", dt=float(dt), ok=True,
                  iterations=iterations)
            self._n2_context = prev_ctx
            self._n2_active_mode = prev_mode
            return ev, iterations
        cached_dt_raw = cache.get("dt") if isinstance(cache, dict) else None
        try:
            cached_dt_event = float(cached_dt_raw)
        except (TypeError, ValueError):
            cached_dt_event = float("nan")
        _emit(self, "v3_precomputed_rejected", dt=float(dt),
              cached_dt=cached_dt_event,
              reason=cache_reason)
        cache = None

    classes = self.classes
    old_bulk = np.asarray(self.bulk.amounts, dtype=float)
    init_by_class = [np.asarray([s.amounts for s in item["states"]], dtype=float)
                     for item in classes]
    caps_by_class = [np.asarray(item["capacities"], dtype=float) for item in classes]
    p_old_by_class = [np.asarray([phase_vector(s) for s in item["states"]], dtype=float)
                      for item in classes]
    base_states = [[s for s in item["states"]] for item in classes]
    mat_act = MATRIX[:, list(ACTIVE)]
    total_old = []
    scales = []
    for j in range(len(classes)):
        tot = (init_by_class[j][:, list(ACTIVE)]
               + p_old_by_class[j] @ mat_act)
        total_old.append(tot)
        scales.append(np.maximum(np.abs(tot), 1e-3))
    scale_cap = float(cfg.get("residual_scale_cap", 0.0))
    if scale_cap > 0.0:
        scales = [np.minimum(s, scale_cap) for s in scales]
    caps_flat_aa = np.concatenate([
        np.repeat(caps_by_class[j], len(ACTIVE))
        for j in range(len(classes))])
    neg_tol_mol = float(getattr(self, "negative_tolerance_mol", 0.0))
    new_bulk_nonactive, profiles_nonactive = self._transport_nonactive(dt)
    try:
        self._v3_current_dt = float(dt)
    except Exception:
        pass
    x_list, guess_mode, guess_meta = _guess_from_history(self, total_old, scales)
    # Optional warm x supplied by an external preliminary (dt/2 solve).
    warm_override = getattr(self, "_v3_warm_x", None)
    if warm_override is not None:
        try:
            shapes_ok = (
                len(warm_override) == len(total_old)
                and all(np.asarray(w, dtype=float).shape == total_old[j].shape
                        for j, w in enumerate(warm_override))
            )
            if shapes_ok and all(np.all(np.isfinite(np.asarray(w, dtype=float)))
                                 and np.all(np.asarray(w, dtype=float) >= 0.0)
                                 for w in warm_override):
                x_list = [np.asarray(w, dtype=float).copy() for w in warm_override]
                guess_mode = "warm_external"
                guess_meta["extrapolation_used"] = False
            else:
                guess_meta["reason"] = "invalid_external_warm"
        except Exception:
            guess_meta["reason"] = "invalid_external_warm"
        finally:
            self._v3_warm_x = None

    evl = _BatchEvaluator(self, dt, scales, init_by_class, caps_by_class,
                          p_old_by_class, base_states, old_bulk,
                          new_bulk_nonactive, profiles_nonactive,
                          warm_phase_seed=warm_phase_seed,
                          warm_phase_track=warm_phase_track)
    candidate_mode = self.feasibility_version in CANDIDATE_VERSIONS

    shapes = [x.shape for x in total_old]
    ctx = "v3_primary"
    self._n2_context = ctx
    self._n2_active_mode = guess_mode
    _emit(self, "attempt_start", context=ctx, mode=guess_mode,
          strategy=SOLVER_STRATEGY_V3, dt=float(dt),
          start_time_s=float(self.time_s),
          guess_meta=guess_meta)
    _emit(self, "v3_guess_selected", dt=float(dt), mode=guess_mode,
          guess_meta=guess_meta)

    history_r: list[float] = []
    history_s: list[float] = []
    trace: list[dict] = []
    last_diag = None
    prev_phase_sets = None
    prev_p_eq = None
    iterations = 0
    accepted_event = None
    last_cond = None
    aa_hist: list[dict] = []
    aa_best_rnorm = float("inf")
    aa_no_improve = 0
    aa_since_trim = 0
    aa_steps = 0
    aa_damped_run = 0
    aa_damped_start_rnorm = float("inf")
    aa_small_damped_run = 0
    newton_steps = 0
    aa_force_newton = False
    aa_switch_count = 0
    aa_newton_fallbacks = 0
    newton_kept_accepts = 0
    aa_trust_radius = (
        aa_adaptive_trust if aa_adaptive_trust > 0.0 else aa_trust)

    def _fallback_to_anderson(iteration, rnorm_val, reason, detail=None):
        nonlocal aa_force_newton, aa_no_improve, aa_since_trim
        nonlocal aa_damped_run, aa_damped_start_rnorm
        nonlocal aa_small_damped_run, aa_newton_fallbacks
        nonlocal newton_kept_accepts
        newton_kept_accepts = 0
        aa_force_newton = False
        aa_no_improve = 0
        aa_since_trim = 0
        aa_damped_run = 0
        aa_damped_start_rnorm = float("inf")
        aa_small_damped_run = 0
        aa_newton_fallbacks += 1
        extra = {"detail": str(detail)} if detail else {}
        _emit(self, "v3_newton_fallback_anderson",
              iteration=iteration, rnorm=float(rnorm_val),
              reason=str(reason), **extra)

    def evaluate(xs):
        ev = evl.evaluate_all(xs)
        res = flattened_residual(ev, scales)
        rn = float(np.max(np.abs(res))) if res.size else 0.0
        diag = None
        if candidate_mode:
            diag = self._candidate_diagnostics(
                ev, xs, init_by_class, caps_by_class, old_bulk)
            diag["scaled_total_residual"] = rn
            diag["total_converged"] = bool(rn <= self.tol)
            diag["accepted_iteration"] = None
            diag["newton_trace"] = trace
            _candidate_cumulative_guard(
                self, ev, diag, cumulative_guard_factor)
            ev["candidate_feasibility"] = diag
        return ev, res, rn, diag

    try:
        # Initial evaluation; if an extrapolated guess fails, fall back to old.
        ev_cur = None
        first_exc = None
        for attempt_idx in range(2):
            try:
                ev_cur, res_cur, rn_cur, diag_cur = evaluate(x_list)
                if not np.isfinite(rn_cur):
                    raise RuntimeError("non-finite scaled residual")
                break
            except Exception as exc:
                first_exc = exc
                if (attempt_idx == 0 and guess_mode in (
                        "extrapolated", "extrapolated_fallback", "warm_external")):
                    _emit(self, "v3_guess_fallback", dt=float(dt),
                          from_mode=guess_mode, error=str(exc))
                    x_list = [x.copy() for x in total_old]
                    guess_mode = "old"
                    self._n2_active_mode = guess_mode
                    ev_cur = None
                    continue
                raise StepRejected(
                    f"v3 initial equilibrium map failed: {type(exc).__name__}: {exc}"
                ) from exc
        if ev_cur is None:
            raise StepRejected(f"v3 initial evaluation failed: {first_exc}")
        if bool(cfg.get("residual_scale_aqueous", False)):
            aq_floor = float(cfg.get("residual_scale_floor", 1e-3))
            aq_factor = float(cfg.get("residual_scale_aqueous_factor", 1.0))
            new_scales = []
            for j in range(len(classes)):
                b_abs = np.abs(np.asarray(ev_cur["b_eq"][j], dtype=float))
                p_abs = np.abs(np.asarray(ev_cur["profiles_active"][j],
                                          dtype=float))
                s_abs = (np.abs(np.asarray(ev_cur["source"][j], dtype=float))
                         / caps_by_class[j][:, None])
                aq = np.maximum.reduce([
                    b_abs, p_abs, aq_factor * s_abs,
                    np.full(b_abs.shape, aq_floor)])
                new_scales.append(np.minimum(scales[j], aq))
            scales = new_scales
            res_cur = flattened_residual(ev_cur, scales)
            rn_cur = float(np.max(np.abs(res_cur))) if res_cur.size else 0.0
            if diag_cur is not None:
                diag_cur["scaled_total_residual"] = rn_cur
                diag_cur["total_converged"] = bool(rn_cur <= self.tol)
                ev_cur["candidate_feasibility"] = diag_cur
        aa_best_rnorm = float(rn_cur)
        x_initial = [x.copy() for x in x_list]
        if (aa_enabled and aa_rnorm_limit > 0.0
                and rn_cur > aa_rnorm_limit):
            aa_force_newton = True
            _emit(self, "v3_solver_strategy", strategy="newton_lm",
                  reason="initial_rnorm_above_limit",
                  initial_rnorm=float(rn_cur), limit=float(aa_rnorm_limit))
        else:
            _emit(self, "v3_solver_strategy", strategy=(
                "anderson" if aa_enabled else "newton_lm"),
                reason="initial_rnorm", initial_rnorm=float(rn_cur),
                limit=float(aa_rnorm_limit))

        for iteration in range(int(self.max_iter)):
            iterations = iteration + 1
            rn = rn_cur
            diag = diag_cur
            history_r.append(rn)
            total_converged = bool(rn <= self.tol)
            if candidate_mode:
                diag["accepted_iteration"] = None
                diag["newton_trace"] = trace
                trace.append(self._candidate_summary(
                    diag, rn, total_converged, iteration))
                last_diag = diag
            phase_sets = _phase_sets(ev_cur["p_eq"])
            phase_changed = (prev_phase_sets is not None
                             and phase_sets != prev_phase_sets)
            phase_impact = 0.0
            if phase_changed and prev_p_eq is not None:
                mat_act_chk = MATRIX[:, list(ACTIVE)]
                for j_chk in range(len(scales)):
                    d_p = (np.asarray(ev_cur["p_eq"][j_chk], dtype=float)
                           - prev_p_eq[j_chk]) @ mat_act_chk
                    sc_chk = np.maximum(np.abs(scales[j_chk]), 1e-30)
                    phase_impact = max(
                        phase_impact,
                        float(np.max(np.abs(d_p) / sc_chk)))
            phase_key = tuple(tuple(s) for p in phase_sets for s in p)
            phase_revisited = bool(
                phase_reset_repeat_window > 0
                and phase_key in phase_key_history)
            if phase_reset_repeat_window > 0:
                phase_key_history.append(phase_key)
                if len(phase_key_history) > phase_reset_repeat_window:
                    phase_key_history.pop(0)
            phase_reset_sig = bool(
                aa_phase_reset and phase_changed and not phase_revisited
                and (phase_reset_tol <= 0.0
                     or phase_impact > phase_reset_tol))
            prev_phase_sets = phase_sets
            prev_p_eq = [np.asarray(arr, dtype=float).copy()
                         for arr in ev_cur["p_eq"]]
            _emit(self, "iterate", iteration=iteration, rnorm=float(rn),
                  converged=total_converged,
                  feasible=(bool(diag["feasible"]) if diag is not None else True),
                  guess_mode=guess_mode,
                  phase_set_changed=bool(phase_changed),
                  phase_impact=float(phase_impact),
                  phase_revisited=bool(phase_revisited),
                  phase_reset_suppressed=bool(
                      aa_phase_reset and phase_changed and phase_revisited),
                  phases_nonzero=[[list(s) for s in p] for p in phase_sets])
            if self.verbose:
                print(f"    v3 newton {iteration}: residual {rn:.3e} mode={guess_mode}"
                      + (f" feasible={diag['feasible']}" if candidate_mode else ""))
                if rn < 1e-3:
                    off = 0
                    for j, sc in enumerate(scales):
                        n = sc.size
                        rr = res_cur[off:off + n].reshape(sc.shape)
                        off += n
                        print(f"      res[{j}] " + " ".join(
                            ["shell"] + list(ACTIVE_NAMES)))
                        for k in range(sc.shape[0]):
                            print(f"        {k} " + " ".join(
                                f"{v:.3e}" for v in rr[k]))
                    if diag is not None:
                        print("      diag flags", {
                            "nonneg": diag.get("nonnegative"),
                            "mismatch": diag.get("mismatch_ok"),
                            "mismatch_ratio": diag.get("mismatch_max_ratio"),
                            "interface": diag.get("interface_ok"),
                            "iface_ratio": diag.get("interface_max_ratio"),
                            "global": diag.get("global_budget_ok"),
                            "global_max": diag.get("predicted_global_relative_drift_max"),
                            "max_neg_mol": diag.get("max_negative_mol"),
                            "worst": diag.get("mismatch_worst")})
                    for j, xj in enumerate(x_list):
                        for k in range(xj.shape[0]):
                            print(f"      x[{j}][{k}] " + " ".join(
                                f"{name}={val:.17g}" for name, val in zip(ACTIVE_NAMES, xj[k])))
            monitor = getattr(self, "_progress_monitor", None)
            if monitor is not None:
                flag = monitor.iterate(iteration, rn, not candidate_mode or diag["feasible"],
                                       phase_changed, diag, x_list)
                if flag and self._reject_stalls:
                    version = ("repeat_prefix48_v1" if getattr(monitor, "prefix48", False) else
                               ("repeat_v2" if monitor.repeat else "guard_v1"))
                    raise StepRejected(f"{version} {flag['reason']} at {iteration+1}, rnorm={rn:.8g}")
            if total_converged and (not candidate_mode or diag["feasible"]):
                if candidate_mode:
                    diag["accepted_iteration"] = iteration
                    diag["accepted_scaled_total_residual"] = rn
                ev_cur["candidate_feasibility"] = diag
                accepted_event = {
                    "iterations": iteration + 1,
                    "final_rnorm": float(rn),
                }
                break

            # 0) Anderson-accelerated scaled fixed-point map G(x)=P(x)+p_eq@M.
            # One equilibrium batch per iteration (no finite-difference
            # Jacobian); bounded Newton/LM below remains the fallback.
            if aa_enabled and not aa_force_newton:
                if aa_no_improve >= aa_stall_limit:
                    aa_force_newton = True
                    newton_kept_accepts = 0
                    aa_switch_count += 1
                    aa_damped_run = 0
                    aa_damped_start_rnorm = float("inf")
                    _emit(self, "v3_anderson_switch_newton",
                          iteration=iteration, rnorm=float(rn),
                          reason="no_improve",
                          no_improve=int(aa_no_improve))
                else:
                    res_vec = flattened_residual(ev_cur, scales).ravel()
                    g_vec = _fixed_point_active(ev_cur)
                    if (phase_reset_sig and aa_hist):
                        aa_hist = []
                        aa_since_trim = 0
                        _emit(self, "v3_anderson_phase_reset",
                              iteration=iteration, rnorm=float(rn),
                              phase_impact=float(phase_impact))
                    aa_hist.append({
                        "g": g_vec.copy(), "r": res_vec.copy(),
                        "phase": phase_key,
                    })
                    if len(aa_hist) > aa_m + 1:
                        aa_hist.pop(0)
                    g_last = aa_hist[-1]["g"]
                    r_last = aa_hist[-1]["r"]
                    cand_flat = None
                    aa_info = {
                        "anderson_applied": False,
                        "history_len": len(aa_hist),
                        "beta_max_abs": 0.0,
                        "damped": False,
                    }
                    if len(aa_hist) >= 2:
                        B = np.column_stack(
                            [h["r"] - r_last for h in aa_hist[:-1]])
                        if B.size and np.any(B != 0.0):
                            try:
                                if aa_ridge_rel > 0.0:
                                    diag_bb = (np.sum(B * B, axis=0)
                                               / max(1, B.shape[0]))
                                    lam_aa = aa_ridge_rel * max(
                                        1e-30, float(np.mean(diag_bb)))
                                    A_aa = np.vstack(
                                        [B, np.sqrt(lam_aa)
                                         * np.eye(B.shape[1])])
                                    rhs_aa = np.concatenate(
                                        [-r_last, np.zeros(B.shape[1])])
                                else:
                                    A_aa, rhs_aa = B, -r_last
                                beta_v = np.linalg.lstsq(
                                    A_aa, rhs_aa, rcond=None)[0]
                                if (beta_v.size
                                        and np.all(np.isfinite(beta_v))):
                                    b_abs = float(np.max(np.abs(beta_v)))
                                    if b_abs > aa_beta_max:
                                        beta_v = beta_v * (
                                            aa_beta_max / b_abs)
                                        b_abs = aa_beta_max
                                    g_aa = g_last.copy()
                                    for jj, h in enumerate(aa_hist[:-1]):
                                        g_aa = g_aa + beta_v[jj] * (
                                            h["g"] - g_last)
                                    if np.all(np.isfinite(g_aa)):
                                        cand_flat = g_aa
                                        aa_info["anderson_applied"] = True
                                        aa_info["beta_max_abs"] = b_abs
                            except Exception as exc:
                                aa_info["solve_error"] = (
                                    f"{type(exc).__name__}: {exc}")
                    if cand_flat is None:
                        cand_flat = g_last.copy()

                    x_cur_flat = _pack(x_list)
                    scales_flat_aa = _pack(scales)
                    if ((aa_trust > 0.0 or aa_adaptive_trust > 0.0)
                            and np.all(np.isfinite(cand_flat))
                            and cand_flat.size):
                        delta_tr = (cand_flat - x_cur_flat) / scales_flat_aa
                        tr_max = float(np.max(np.abs(delta_tr)))
                        if tr_max > aa_trust_radius:
                            delta_tr = np.clip(
                                delta_tr, -aa_trust_radius, aa_trust_radius)
                            cand_flat = (x_cur_flat
                                         + delta_tr * scales_flat_aa)
                            aa_info["trust_clipped"] = True
                            aa_info["trust_raw_scaled_step"] = tr_max
                            aa_info["trust_radius"] = float(aa_trust_radius)
                    if aa_mixing < 1.0 and aa_mixing > 0.0:
                        cand_flat = (x_cur_flat + aa_mixing
                                     * (cand_flat - x_cur_flat))
                        aa_info["mixing"] = float(aa_mixing)
                    if (not np.all(np.isfinite(cand_flat))
                            or np.any(cand_flat < 0.0)):
                        raw_min = (float(np.nanmin(cand_flat))
                                   if np.any(np.isfinite(cand_flat))
                                   else float("nan"))
                        neg_mask = (
                            np.isfinite(cand_flat) & (cand_flat < 0.0))
                        n_neg = int(np.count_nonzero(neg_mask))
                        neg_idx = np.flatnonzero(neg_mask)
                        neg_info = [
                            (int(i), float(x_cur_flat[i]),
                             float(cand_flat[i]), float(scales_flat_aa[i]))
                            for i in neg_idx[:6]]
                        tiny_floor = 1e-14 * np.maximum(
                            1.0, np.abs(scales_flat_aa))
                        bound_active = bool(
                            n_neg > 0
                            and np.all(x_cur_flat[neg_mask]
                                       <= tiny_floor[neg_mask]))
                        neg_mol_max = (
                            float(np.max(-cand_flat[neg_mask]
                                         * caps_flat_aa[neg_mask]))
                            if n_neg > 0 else 0.0)
                        within_neg_tol = bool(
                            n_neg > 0 and neg_tol_mol > 0.0
                            and neg_mol_max <= neg_tol_mol)
                        if (np.all(np.isfinite(cand_flat))
                                and aa_project_neg):
                            # Projected Anderson fixed-point iterate: clip
                            # negative total-active candidates to the physical
                            # bound and keep the accelerated update for every
                            # free unknown.
                            cand_flat = np.maximum(cand_flat, 0.0)
                            aa_info["damped"] = True
                            aa_info["damping"] = "projected_negative_clip"
                            aa_info["raw_candidate_min"] = raw_min
                            aa_info["raw_negative_entries"] = n_neg
                            aa_info["raw_negative_info"] = neg_info
                            aa_info["positivity_alpha"] = 1.0
                        elif (np.all(np.isfinite(cand_flat))
                                and bound_active):
                            # Extrapolation overshoot on strictly absent
                            # (lower-bound active) trace elements only: clamp
                            # those entries at zero and keep the accelerated
                            # update for every free unknown.
                            cand_flat = np.maximum(cand_flat, 0.0)
                            aa_info["damped"] = True
                            aa_info["damping"] = "bound_active_projection"
                            aa_info["raw_candidate_min"] = raw_min
                            aa_info["raw_negative_entries"] = n_neg
                            aa_info["raw_negative_info"] = neg_info
                            aa_info["positivity_alpha"] = 1.0
                        elif (np.all(np.isfinite(cand_flat))
                                and within_neg_tol):
                            # Trace negatives within the declared numerical
                            # negative tolerance (mol) are zeroed without
                            # damping the remaining free-variable update.
                            cand_flat = np.maximum(cand_flat, 0.0)
                            aa_info["damped"] = True
                            aa_info["damping"] = "negative_tolerance_clamp"
                            aa_info["raw_candidate_min"] = raw_min
                            aa_info["raw_negative_mol_max"] = neg_mol_max
                            aa_info["negative_tolerance_mol"] = neg_tol_mol
                            aa_info["raw_negative_entries"] = n_neg
                            aa_info["raw_negative_info"] = neg_info
                            aa_info["positivity_alpha"] = 1.0
                        else:
                            delta = cand_flat - x_cur_flat
                            fixed = None
                            chosen_alpha = 0.0
                            for alpha_aa in (0.5, 0.25, 0.1, 0.03):
                                xt = x_cur_flat + alpha_aa * delta
                                if (np.all(np.isfinite(xt))
                                        and np.all(xt >= 0.0)):
                                    fixed = xt
                                    chosen_alpha = alpha_aa
                                    break
                            if fixed is None:
                                fixed = np.maximum(
                                    x_cur_flat + 0.1 * (g_last - x_cur_flat),
                                    0.0)
                            cand_flat = fixed
                            aa_info["damped"] = True
                            aa_info["damping"] = "positivity_backtrack"
                            aa_info["raw_candidate_min"] = raw_min
                            aa_info["raw_negative_entries"] = n_neg
                            aa_info["raw_negative_info"] = neg_info
                            aa_info["positivity_alpha"] = chosen_alpha
                    delta_scaled = (cand_flat - x_cur_flat) / scales_flat_aa
                    dx_aa = (float(np.max(np.abs(delta_scaled)))
                             if delta_scaled.size else 0.0)
                    _emit(self, "v3_direction", iteration=iteration,
                          kind="anderson", lambda_pt=0.0,
                          dx_scaled_max=dx_aa,
                          linear_residual_max=None,
                          box_active=0, trust_try=0,
                          phase_set_changed=bool(phase_changed),
                          **aa_info)

                    x_new_aa = _unpack(cand_flat, shapes)
                    eval_err = None
                    try:
                        ev_new, res_new, rn_new, dnew = evaluate(x_new_aa)
                        if not np.isfinite(rn_new):
                            raise RuntimeError("non-finite scaled residual")
                    except Exception as exc:
                        eval_err = f"{type(exc).__name__}: {exc}"
                        ev_new = res_new = dnew = None
                        rn_new = float("inf")
                        if np.all(np.isfinite(g_last)):
                            x_pic_flat = np.maximum(
                                x_cur_flat + 0.25 * (g_last - x_cur_flat),
                                0.0)
                            if np.all(np.isfinite(x_pic_flat)):
                                try:
                                    x_new_pic = _unpack(x_pic_flat, shapes)
                                    ev_new, res_new, rn_new, dnew = evaluate(
                                        x_new_pic)
                                    if np.isfinite(rn_new):
                                        x_new_aa = x_new_pic
                                        cand_flat = x_pic_flat
                                        delta_scaled = (
                                            (cand_flat - x_cur_flat)
                                            / scales_flat_aa)
                                        dx_aa = (float(np.max(
                                            np.abs(delta_scaled)))
                                            if delta_scaled.size else 0.0)
                                        aa_info["damped"] = True
                                        aa_info["damping"] = "picard_retry"
                                        eval_err = None
                                    else:
                                        eval_err = "non-finite Picard retry"
                                except Exception as exc2:
                                    eval_err = (
                                        f"{eval_err}; picard_retry: "
                                        f"{type(exc2).__name__}: {exc2}")
                    if eval_err is not None:
                        aa_no_improve += 1
                        aa_since_trim += 1
                        _emit(self, "v3_anderson_reject",
                              iteration=iteration, rnorm=float(rn),
                              error=eval_err)
                        if self.verbose:
                            print("      v3 anderson candidate rejected: "
                                  + eval_err)
                    else:
                        if (aa_ls_factor > 0.0 and aa_ls_steps > 0
                                and rn_new > aa_ls_factor
                                * max(float(rn), 1e-300)):
                            best = (float(rn_new), ev_new, res_new, dnew,
                                    x_new_aa, cand_flat)
                            pre_rn = float(rn_new)
                            ls_alpha = 1.0
                            ls_used = 0
                            for ls_i in range(1, aa_ls_steps + 1):
                                ls_used = ls_i
                                alpha_ls = 0.5 ** ls_i
                                trial_flat = (
                                    x_cur_flat + alpha_ls
                                    * (cand_flat - x_cur_flat))
                                trial_flat = np.maximum(trial_flat, 0.0)
                                if not np.all(np.isfinite(trial_flat)):
                                    continue
                                try:
                                    x_try = _unpack(trial_flat, shapes)
                                    ev_t, res_t, rn_t, d_t = evaluate(x_try)
                                    if not np.isfinite(rn_t):
                                        continue
                                except Exception:
                                    continue
                                if rn_t < best[0]:
                                    best = (float(rn_t), ev_t, res_t, d_t,
                                            x_try, trial_flat)
                                    ls_alpha = float(alpha_ls)
                                if rn_t <= aa_ls_factor * max(
                                        float(rn), 1e-300):
                                    break
                            aa_info["ls_pre_rnorm"] = pre_rn
                            aa_info["ls_trials"] = int(ls_used)
                            if best[0] < rn_new:
                                (rn_new, ev_new, res_new, dnew,
                                 x_new_aa, cand_flat) = best
                                delta_scaled = (
                                    (cand_flat - x_cur_flat)
                                    / scales_flat_aa)
                                dx_aa = (float(np.max(
                                    np.abs(delta_scaled)))
                                    if delta_scaled.size else 0.0)
                                aa_info["damped"] = True
                                aa_info["damping"] = (
                                    "anderson_residual_line_search")
                                aa_info["ls_alpha"] = float(ls_alpha)
                        if aa_adaptive_trust > 0.0:
                            clipped_tr = bool(aa_info.get("trust_clipped"))
                            if rn_new <= 0.9 * max(float(rn), 1e-300):
                                grow = 1.25 if clipped_tr else 1.5
                                aa_trust_radius = min(
                                    aa_trust_max,
                                    aa_trust_radius * grow)
                            elif rn_new > 1.5 * max(float(rn), 1e-300):
                                aa_trust_radius = max(
                                    aa_trust_min,
                                    aa_trust_radius * 0.5)
                            aa_info["trust_radius_after"] = float(
                                aa_trust_radius)
                        if candidate_mode:
                            dnew["accepted_iteration"] = None
                            dnew["newton_trace"] = trace
                            trace.append(self._candidate_summary(
                                dnew, rn_new, bool(rn_new <= self.tol),
                                iteration, phase="anderson_trial", alpha=1.0))
                            ev_new["candidate_feasibility"] = dnew
                            last_diag = dnew
                        if (rn_new < aa_best_rnorm
                                and (aa_progress_rtol <= 0.0
                                     or rn_new <= (1.0 - aa_progress_rtol)
                                     * aa_best_rnorm)):
                            aa_best_rnorm = float(rn_new)
                            aa_no_improve = 0
                            aa_since_trim = 0
                        else:
                            aa_no_improve += 1
                            aa_since_trim += 1
                        _emit(self, "line_search_accept",
                              iteration=iteration, kind="anderson",
                              lambda_pt=0.0, alpha=1.0,
                              rnorm=float(rn_new), ls_try=0, rho=0.0,
                              merit=float(np.dot(res_new, res_new)),
                              predicted_drop=0.0, actual_drop=0.0,
                              phase_set_changed=bool(phase_changed),
                              anderson_applied=bool(
                                  aa_info["anderson_applied"]),
                              anderson_beta_max_abs=float(
                                  aa_info["beta_max_abs"]),
                              anderson_damped=bool(aa_info["damped"]),
                              anderson_history_len=int(
                                  aa_info["history_len"]),
                              dx_scaled_max=dx_aa,
                              no_improve=int(aa_no_improve))
                        if self.verbose:
                            print(f"      v3 anderson it={iteration} "
                                  f"rnorm={rn_new:.3e} dx={dx_aa:.3e} "
                                  f"beta={aa_info['beta_max_abs']:.2f} "
                                  f"no_improve={aa_no_improve}")
                        x_list = x_new_aa
                        ev_cur, res_cur, rn_cur, diag_cur = (
                            ev_new, res_new, rn_new, dnew)
                        aa_steps += 1
                        damping_kind = aa_info.get("damping")
                        projection_like = damping_kind in (
                            "bound_active_projection",
                            "negative_tolerance_clamp")
                        if (aa_info["damped"] and not projection_like
                                and dx_aa < 0.1 and rn_new > 1e-2):
                            aa_small_damped_run += 1
                        else:
                            aa_small_damped_run = 0
                        aa_damped_this = bool(
                            aa_info["damped"] and not projection_like)
                        if aa_damped_this:
                            if aa_damped_run == 0:
                                aa_damped_start_rnorm = float(rn_new)
                            aa_damped_run += 1
                        else:
                            aa_damped_run = 0
                            aa_damped_start_rnorm = float("inf")
                        if (aa_damped_run > 0
                                and rn_new <= 0.5 * aa_damped_start_rnorm):
                            aa_damped_run = 0
                            aa_damped_start_rnorm = float("inf")
                        if (aa_damped_switch_limit > 0
                                and aa_damped_run
                                >= aa_damped_switch_limit):
                            aa_force_newton = True
                            newton_kept_accepts = 0
                            aa_switch_count += 1
                            aa_damped_run = 0
                            aa_damped_start_rnorm = float("inf")
                            _emit(self, "v3_anderson_switch_newton",
                                  iteration=iteration, rnorm=float(rn_new),
                                  reason="positivity_damped",
                                  damped_run=int(aa_damped_switch_limit),
                                  restart_from_initial=False,
                                  restart_rnorm=None)
                        if (aa_since_trim >= aa_stall_trim
                                and len(aa_hist) > 2):
                            aa_hist = aa_hist[-2:]
                            aa_since_trim = 0
                            _emit(self, "v3_anderson_history_trim",
                                  iteration=iteration, rnorm=float(rn_new),
                                  history_len=len(aa_hist),
                                  no_improve=int(aa_no_improve))
                        continue

            try:
                J = evl.jacobian(x_list, ev_cur, self.eps_rel)
            except Exception as exc:
                if aa_enabled:
                    _fallback_to_anderson(
                        iteration, rn, "jacobian_error",
                        f"{type(exc).__name__}: {exc}")
                    continue
                raise StepRejected(
                    "v3 jacobian evaluation failed: "
                    f"{type(exc).__name__}: {exc}") from exc
            try:
                cond = float(np.linalg.cond(J))
            except Exception:
                cond = float("inf")
            last_cond = cond
            _emit(self, "newton_step", iteration=iteration, rnorm=float(rn),
                  cond=cond)
            if self.verbose:
                print(f"      v3 cond {cond:.2e}")

            x_flat = _pack(x_list)
            scales_flat = _pack(scales)
            x_rel = x_flat / scales_flat
            lower = -box_step * np.maximum(x_rel, 0.0)
            upper = box_step * np.maximum(x_rel, 1.0)
            res_cur = flattened_residual(ev_cur, scales)
            merit = float(np.dot(res_cur, res_cur))
            history_s.append(merit)
            reference = max(history_r[-(max(1, nonmono_window)):])

            def try_candidate(delta_scaled, alpha, kind, ls_try, lam_try):
                nonlocal last_diag
                x_trial_flat = x_flat + alpha * delta_scaled * scales_flat
                if not np.all(np.isfinite(x_trial_flat)):
                    return None, "trial non-finite"
                neg_mask = x_trial_flat < 0.0
                if np.any(neg_mask):
                    if neg_tol_mol > 0.0:
                        neg_mol_max = float(np.max(
                            -x_trial_flat[neg_mask]
                            * caps_flat_aa[neg_mask]))
                        if neg_mol_max > neg_tol_mol:
                            return None, (
                                "trial negative beyond negative_tolerance_mol "
                                f"({neg_mol_max:.3e} > {neg_tol_mol:.3e})")
                    elif np.any(x_trial_flat < -1e-300):
                        return None, "trial out of positive box"
                x_trial_flat = np.maximum(x_trial_flat, 0.0)
                x_new = _unpack(x_trial_flat, shapes)
                try:
                    ev_new, res_new, rn_new, dnew = evaluate(x_new)
                except Exception as exc:
                    return None, f"evaluation failed: {type(exc).__name__}: {exc}"
                trial_finite = True
                if candidate_mode:
                    rn_new_conv = bool(rn_new <= self.tol)
                    dnew["accepted_iteration"] = None
                    dnew["newton_trace"] = trace
                    trace.append(self._candidate_summary(
                        dnew, rn_new, rn_new_conv, iteration,
                        phase="trial", alpha=float(alpha)))
                    ev_new["candidate_feasibility"] = dnew
                    last_diag = dnew
                    trial_finite = bool(dnew["finite"])
                merit_new = float(np.dot(res_new, res_new))
                step_vec = alpha * delta_scaled
                lin_vec = J @ step_vec + res_cur
                linear_merit = float(np.dot(lin_vec, lin_vec))
                predicted_drop = merit - linear_merit
                actual_drop = merit - merit_new
                rho = (actual_drop / predicted_drop
                       if predicted_drop > 0.0 else float("-inf"))
                accept = bool(trial_finite and (
                    merit_new < merit or (
                        nonmono_window > 1
                        and rn_new <= rn * nonmono_factor
                        and rn_new <= reference - 1e-4 * rn
                        and merit_new <= max(
                            history_s[-max(1, nonmono_window):]))))
                return {
                    "accept": accept, "x_new": x_new,
                    "ev_new": ev_new, "res_new": res_new,
                    "rn_new": rn_new, "dnew": dnew,
                    "merit_new": merit_new, "rho": rho,
                    "predicted_drop": predicted_drop,
                    "actual_drop": actual_drop, "alpha": float(alpha),
                    "kind": kind, "ls_try": int(ls_try),
                    "lam_try": float(lam_try),
                }, None

            step_accepted = False
            last_line_msg = None

            # 1) Bounded Newton direction with backtracking line search.
            try:
                delta_n, lin_n = _direction_newton(
                    J, res_cur, lower, upper)
            except Exception as exc:
                delta_n, lin_n = None, None
                last_line_msg = f"newton linear solve failed: {exc}"
            if delta_n is not None and np.all(np.isfinite(delta_n)):
                dx_n = float(np.max(np.abs(delta_n))) if delta_n.size else 0.0
                if trust > 0.0 and dx_n > trust:
                    delta_n = delta_n * (trust / dx_n)
                    dx_n = trust
                    lin_n = float(np.max(np.abs(J @ delta_n + res_cur)))
                _emit(self, "v3_direction", iteration=iteration,
                      kind="newton", lambda_pt=0.0,
                      dx_scaled_max=dx_n,
                      linear_residual_max=float(lin_n),
                      box_active=int(np.sum(
                          (delta_n <= lower + 1e-6)
                          | (delta_n >= upper - 1e-6))),
                      trust_try=0)
                alpha = 1.0
                for ls_try in range(max(1, ls_max_attempts)):
                    if dx_n * alpha < 1e-300:
                        break
                    trial, err = try_candidate(
                        delta_n, alpha, "newton", ls_try, 0.0)
                    if err is not None:
                        last_line_msg = err
                        alpha *= 0.5
                        continue
                    if trial["accept"]:
                        _emit(self, "line_search_accept",
                              iteration=iteration, kind="newton",
                              lambda_pt=0.0, alpha=trial["alpha"],
                              rnorm=float(trial["rn_new"]),
                              ls_try=ls_try, rho=float(trial["rho"]),
                              merit=trial["merit_new"],
                              predicted_drop=trial["predicted_drop"],
                              actual_drop=trial["actual_drop"],
                              phase_set_changed=bool(phase_changed))
                        x_list = trial["x_new"]
                        ev_cur, res_cur, rn_cur, diag_cur = (
                            trial["ev_new"], trial["res_new"],
                            trial["rn_new"], trial["dnew"])
                        step_accepted = True
                        newton_steps += 1
                        if aa_enabled:
                            aa_hist = []
                            aa_best_rnorm = float(rn_cur)
                            aa_no_improve = 0
                            aa_since_trim = 0
                            aa_damped_run = 0
                            aa_damped_start_rnorm = float("inf")
                            aa_small_damped_run = 0
                            if aa_force_newton:
                                newton_kept_accepts += 1
                                if (newton_kept_accepts
                                        >= max(1, aa_newton_min_accepts)):
                                    aa_force_newton = False
                                    newton_kept_accepts = 0
                                    _emit(self, "v3_newton_return_anderson",
                                          iteration=iteration, kind="newton",
                                          rnorm=float(rn_cur))
                                else:
                                    _emit(self, "v3_newton_continue",
                                          iteration=iteration, kind="newton",
                                          rnorm=float(rn_cur),
                                          kept_accepts=int(
                                              newton_kept_accepts),
                                          min_accepts=int(
                                              aa_newton_min_accepts))
                        break
                    if self.verbose:
                        print(f"      v3 trial newton alpha={alpha:.4g} "
                              f"rnorm {trial['rn_new']:.3e} "
                              f"merit {trial['merit_new']:.3e} "
                              f"rho={trial['rho']:.2e} rejected")
                    last_line_msg = (
                        f"Newton trial rejected (alpha={alpha:.3g}, "
                        f"rnorm={trial['rn_new']:.3e}, "
                        f"rho={trial['rho']:.2e})")
                    alpha *= 0.5

            # 2) Adaptive Levenberg-Marquardt fallback when Newton fails.
            if not step_accepted:
                for tr_try in range(max(1, pt_max_steps)):
                    lam_try = float(lam_state)
                    if lam_try > pt_lam_max:
                        last_line_msg = "LM lambda exceeded max"
                        break
                    try:
                        delta, lin_res = _direction_lm(
                            J, res_cur, lam_try, lower, upper)
                    except Exception as exc:
                        last_line_msg = f"lm linear solve failed: {exc}"
                        lam_state = min(pt_lam_max * 2.0,
                                        lam_state * pt_growth)
                        continue
                    if not np.all(np.isfinite(delta)):
                        last_line_msg = "lm direction non-finite"
                        lam_state = min(pt_lam_max * 2.0,
                                        lam_state * pt_growth)
                        continue
                    dx_scaled_max = (float(np.max(np.abs(delta)))
                                     if delta.size else 0.0)
                    if trust > 0.0 and dx_scaled_max > trust:
                        delta = delta * (trust / dx_scaled_max)
                        dx_scaled_max = trust
                        lin_res = float(np.max(
                            np.abs(J @ delta + res_cur)))
                    _emit(self, "v3_direction", iteration=iteration,
                          kind="lm", lambda_pt=lam_try,
                          dx_scaled_max=dx_scaled_max,
                          linear_residual_max=float(lin_res),
                          box_active=int(np.sum(
                              (delta <= lower + 1e-6)
                              | (delta >= upper - 1e-6))),
                          trust_try=tr_try)
                    trial, err = try_candidate(
                        delta, 1.0, "lm", tr_try, lam_try)
                    if err is not None:
                        last_line_msg = err
                        lam_state = min(pt_lam_max * 2.0,
                                        lam_state * pt_growth)
                        continue
                    if trial["accept"]:
                        _emit(self, "line_search_accept",
                              iteration=iteration, kind="lm",
                              lambda_pt=lam_try, alpha=1.0,
                              rnorm=float(trial["rn_new"]),
                              ls_try=tr_try, rho=float(trial["rho"]),
                              merit=trial["merit_new"],
                              predicted_drop=trial["predicted_drop"],
                              actual_drop=trial["actual_drop"],
                              phase_set_changed=bool(phase_changed))
                        x_list = trial["x_new"]
                        ev_cur, res_cur, rn_cur, diag_cur = (
                            trial["ev_new"], trial["res_new"],
                            trial["rn_new"], trial["dnew"])
                        step_accepted = True
                        newton_steps += 1
                        if aa_enabled:
                            aa_hist = []
                            aa_best_rnorm = float(rn_cur)
                            aa_no_improve = 0
                            aa_since_trim = 0
                            aa_damped_run = 0
                            aa_damped_start_rnorm = float("inf")
                            aa_small_damped_run = 0
                            if aa_force_newton:
                                newton_kept_accepts += 1
                                if (newton_kept_accepts
                                        >= max(1, aa_newton_min_accepts)):
                                    aa_force_newton = False
                                    newton_kept_accepts = 0
                                    _emit(self, "v3_newton_return_anderson",
                                          iteration=iteration, kind="lm",
                                          rnorm=float(rn_cur))
                                else:
                                    _emit(self, "v3_newton_continue",
                                          iteration=iteration, kind="lm",
                                          rnorm=float(rn_cur),
                                          kept_accepts=int(
                                              newton_kept_accepts),
                                          min_accepts=int(
                                              aa_newton_min_accepts))
                        if trial["rho"] >= 0.75:
                            lam_state = max(pt_lam_min,
                                            lam_try / pt_decay)
                        elif trial["rho"] >= 0.25:
                            lam_state = lam_try
                        else:
                            lam_state = min(pt_lam_max * 2.0,
                                            lam_try * pt_growth)
                        break
                    if self.verbose:
                        print(f"      v3 trial lm lam={lam_try:.2g} "
                              f"rnorm {trial['rn_new']:.3e} "
                              f"merit {trial['merit_new']:.3e} "
                              f"rho={trial['rho']:.2e} rejected")
                    last_line_msg = (
                        f"LM trial rejected (rnorm={trial['rn_new']:.3e}, "
                        f"rho={trial['rho']:.2e})")
                    lam_state = min(pt_lam_max * 2.0,
                                    lam_state * pt_growth)
            if not step_accepted:
                if aa_enabled:
                    _fallback_to_anderson(
                        iteration, rn, "line_search",
                        last_line_msg or "trust region")
                    continue
                message = (
                    f"v3 coupled solver failed at iteration {iteration} "
                    f"(rnorm={rn:.3e}, cond={cond:.3e}, "
                    f"last={last_line_msg or 'trust region'})")
                if candidate_mode and last_diag is not None:
                    message += (
                        " (candidate feasible="
                        f"{last_diag['feasible']}, nonnegative="
                        f"{last_diag['nonnegative']}, mismatch_max_ratio="
                        f"{last_diag['mismatch_max_ratio']:.3e}, "
                        "interface_max_ratio="
                        f"{last_diag['interface_max_ratio']:.3e})")
                _emit(self, "solve_failed", dt=float(dt),
                      guess_mode=guess_mode, reason="line_search",
                      iteration=iteration, message=message)
                raise StepRejected(message)
        else:
            message = (
                f"v3 coupled solver did not converge in {int(self.max_iter)} "
                f"iterations (rnorm={rn_cur:.3e})")
            if candidate_mode and last_diag is not None:
                message += (
                    " (candidate feasible="
                    f"{last_diag['feasible']}, nonnegative="
                    f"{last_diag['nonnegative']}, mismatch_max_ratio="
                    f"{last_diag['mismatch_max_ratio']:.3e}, "
                    "interface_max_ratio="
                    f"{last_diag['interface_max_ratio']:.3e})")
            _emit(self, "solve_failed", dt=float(dt), guess_mode=guess_mode,
                  reason="max_iter", iteration=int(self.max_iter),
                  message=message)
            raise StepRejected(message)

        _emit(self, "solve_done", dt=float(dt), guess_mode=guess_mode,
              iterations=int(accepted_event["iterations"]),
              final_rnorm=float(accepted_event["final_rnorm"]),
              cond_last=(float(last_cond)
                         if last_cond is not None else None),
              anderson_steps=int(aa_steps),
              newton_steps=int(newton_steps),
              anderson_switches=int(aa_switch_count))
    except StepRejected as exc:
        attempts.append({
            "context": ctx, "mode": guess_mode,
            "strategy": SOLVER_STRATEGY_V3, "dt_s": float(dt),
            "ok": False, "error": str(exc),
            "iterations": int(iterations),
            "anderson_steps": int(aa_steps),
            "newton_steps": int(newton_steps),
            "anderson_switches": int(aa_switch_count),
            "guess_meta": guess_meta,
        })
        _emit(self, "attempt_done", context=ctx, mode=guess_mode,
              strategy=SOLVER_STRATEGY_V3, dt=float(dt), ok=False,
              error=str(exc))
        self._n2_context = prev_ctx
        self._n2_active_mode = prev_mode
        raise
    except Exception as exc:
        wrapped = StepRejected(
            f"v3 solver exception: {type(exc).__name__}: {exc}")
        attempts.append({
            "context": ctx, "mode": guess_mode,
            "strategy": SOLVER_STRATEGY_V3, "dt_s": float(dt),
            "ok": False, "error": str(wrapped),
            "iterations": int(iterations),
            "anderson_steps": int(aa_steps),
            "newton_steps": int(newton_steps),
            "anderson_switches": int(aa_switch_count),
            "guess_meta": guess_meta,
        })
        _emit(self, "attempt_done", context=ctx, mode=guess_mode,
              strategy=SOLVER_STRATEGY_V3, dt=float(dt), ok=False,
              error=str(wrapped))
        self._n2_context = prev_ctx
        self._n2_active_mode = prev_mode
        raise wrapped from exc

    result_iters = int(accepted_event["iterations"])
    attempts.append({
        "context": ctx, "mode": guess_mode,
        "strategy": SOLVER_STRATEGY_V3, "dt_s": float(dt),
        "ok": True, "iterations": result_iters,
        "final_rnorm": float(accepted_event["final_rnorm"]),
        "anderson_steps": int(aa_steps),
        "newton_steps": int(newton_steps),
        "anderson_switches": int(aa_switch_count),
        "guess_meta": guess_meta,
    })
    _emit(self, "attempt_done", context=ctx, mode=guess_mode,
          strategy=SOLVER_STRATEGY_V3, dt=float(dt), ok=True,
          iterations=result_iters)
    self._n2_context = prev_ctx
    self._n2_active_mode = prev_mode
    return ev_cur, result_iters


def record_accepted_history(model, dt: float | None = None) -> dict:
    """Remember an accepted active-total state for extrapolated warm starts."""
    xs = _active_totals_by_class(model)
    hist = [h for h in getattr(model, "_v3_history", [])
            if float(h["time_s"]) <= float(model.time_s) + 1e-6]
    entry = {
        "time_s": float(model.time_s),
        "dt_s": None if dt is None else float(dt),
        "x": [np.asarray(x, dtype=float).copy() for x in xs],
    }
    if hist and abs(float(hist[-1]["time_s"]) - float(model.time_s)) <= 1e-6:
        hist[-1] = entry
    else:
        hist.append(entry)
    model._v3_history = hist[-6:]
    return entry


def cache_precomputed_solution(
    model,
    dt: float,
    ev,
    iterations: int,
    *,
    anderson_steps: int = 0,
    newton_steps: int = 0,
) -> dict:
    """Store a solved dt state for immediate commit via ``model.step(dt)``."""
    cache = {
        "dt": float(dt),
        "ev": ev,
        "iterations": int(iterations),
        "anderson_steps": int(anderson_steps),
        "newton_steps": int(newton_steps),
        "signature": state_signature(model),
        "hem_caps_signature": hem_caps_signature(model),
        "phase_kinetics_caps_signature": phase_kinetics_caps_signature(model),
        "phase_kinetics_eval_events": copy.deepcopy(
            list(getattr(model, "_phase_kinetics_eval_events", []))),
    }
    model._v3_precomputed = cache
    return cache


def install_v3_solver(
    model,
    *,
    box_step: float = 1.0,
    settings: Optional[dict] = None,
    trace_cb: Optional[Callable[[dict], None]] = None,
) -> None:
    st = dict(settings or {})
    model._v3_solver_cfg = {
        "solver_version": SOLVER_VERSION_V3,
        "solver_impl": SOLVER_IMPL_V3,
        "box_step": float(box_step),
        "ls_max_tries": int(st.get("ls_max_tries", 30)),
        "nonmonotone_window": int(st.get("nonmonotone_window", 5)),
        "nonmonotone_factor": float(st.get("nonmonotone_factor", 10.0)),
        "trust_scaled_step": float(st.get("trust_scaled_step", 0.0)),
        "pt_lambda_initial": float(st.get("pt_lambda_initial", 1e-3)),
        "pt_lambda_min": float(st.get("pt_lambda_min", 1e-9)),
        "pt_lambda_growth": float(st.get("pt_lambda_growth", 2.0)),
        "pt_lambda_decay": float(st.get("pt_lambda_decay", 2.0)),
        "pt_lambda_max": float(st.get("pt_lambda_max", 1e6)),
        "pt_max_steps": int(st.get("pt_max_steps", 8)),
        "anderson_enabled": bool(st.get("anderson_enabled", True)),
        "anderson_history": int(st.get("anderson_history", 10)),
        "anderson_ridge_rel": float(st.get("anderson_ridge_rel", 1e-12)),
        "anderson_beta_max": float(st.get("anderson_beta_max", 20.0)),
        "anderson_rnorm_limit": float(st.get("anderson_rnorm_limit", 5.0)),
        "anderson_trust_scaled": float(
            st.get("anderson_trust_scaled", 0.0)),
        "anderson_progress_rtol": float(
            st.get("anderson_progress_rtol", 0.0)),
        "anderson_reset_on_phase_change": bool(
            st.get("anderson_reset_on_phase_change", False)),
        "phase_change_reset_tol": float(
            st.get("phase_change_reset_tol", 0.0)),
        "phase_change_reset_repeat_window": int(
            st.get("phase_change_reset_repeat_window", 0)),
        "warm_phase_seed": bool(st.get("warm_phase_seed", False)),
        "warm_phase_track": bool(st.get("warm_phase_track", True)),
        "cumulative_guard_factor": float(
            st.get("cumulative_guard_factor", 1.0)),
        "anderson_newton_min_accepts": int(
            st.get("anderson_newton_min_accepts", 1)),
        "anderson_adaptive_trust": float(
            st.get("anderson_adaptive_trust", 0.0)),
        "anderson_trust_min": float(st.get("anderson_trust_min", 0.05)),
        "anderson_trust_max": float(st.get("anderson_trust_max", 20.0)),
        "anderson_ls_factor": float(st.get("anderson_ls_factor", 0.0)),
        "anderson_ls_steps": int(st.get("anderson_ls_steps", 3)),
        "anderson_mixing": float(st.get("anderson_mixing", 1.0)),
        "anderson_project_negatives": bool(
            st.get("anderson_project_negatives", False)),
        "anderson_stall_trim": int(st.get("anderson_stall_trim", 20)),
        "anderson_stall_limit": int(st.get("anderson_stall_limit", 60)),
        "anderson_damped_switch_limit": int(
            st.get("anderson_damped_switch_limit", 20)),
        "dt_growth_factor": float(st.get("dt_growth_factor", 2.0)),
        "dt_shrink_factor": float(st.get("dt_shrink_factor", 0.5)),
        "dt_growth_iter_threshold": int(
            st.get("dt_growth_iter_threshold", 100)),
        "dt_reject_cooldown_steps": int(
            st.get("dt_reject_cooldown_steps", 2)),
        "dt_reject_ceiling_factor": float(
            st.get("dt_reject_ceiling_factor", 0.75)),
        "dt_max_s": float(st.get("dt_max_s", 3600.0)),
    }
    model._n2_trace_cb = trace_cb
    model._n2_context = None
    model._n2_active_mode = None
    model._n2_attempts = []
    model._v3_history = []
    model._v3_precomputed = None
    model._v3_warm_x = None
    model._v3_current_dt = None
    model._solve = types.MethodType(_solve_v3, model)
