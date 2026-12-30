"""Stage-10 MPI batched solver: rank-0 numerical driver for chemistry workers.

Exact replica of the serial solver chain
(``n2_hybrid_solver._solve_v4`` -> ``n2_fixed_solver.solve_core_fixed`` and
``Stage5Vessel._solve_core``) with one change: the equilibrium maps of all
shells are sent in one ``chemistry.react_batch`` call (parallel across MPI
worker ranks) instead of one blocking ``chemistry.react`` per shell.

Bitwise-parity argument
-----------------------
* Every item runs the same arithmetic as ``CoupledVessel.equilibrate_total``
  (same feasible-phase seed, same reference aqueous vector, same frozen-Hem
  step cap handling, same mismatch gate and messages); ``equilibrate_items``
  is the line-by-line replica of that method.
* The batch sends states grouped by owning worker rank, preserving item
  order, so each domain's engine receives exactly the same call sequence as
  in the serial solver.  ``jacobian`` batches all ``eps_rel`` perturbed
  equilibrium maps in the serial column order (class j -> shell k -> active
  element e_i), so per-engine calls again occur in the serial order.
* A failed batch item (feasible seed failed) is handled with the serial
  fallback: reset the domain engine, zero-phase seed, and re-run that
  domain's remaining items one by one in order.  All other domains are
  unaffected because domains own separate engines.
* The kernel evaluation (``_transport_nonactive`` / ``_kernel_eval`` /
  candidate diagnostics), the Newton linear algebra and the line-search rules
  are the shared stage-05/07 code, executed on rank 0 on the same arrays.

Solver version strings: the executed algorithm is the stage-07 N2 v4 hybrid
(``SOLVER_VERSION``); ``SOLVER_IMPL`` records this batched implementation.
"""
from __future__ import annotations

from math import isfinite
import types
from typing import Any, Callable, Optional

import numpy as np

from phreeqpyne.icdr.linked import CHANNELS, STOICH
from phreeqpyne.icdr.targeted_coupling import trial_phase_state
from phreeqpyne.particle.coupled_vessel import (
    ACTIVE, ACTIVE_NAMES, CANDIDATE_VERSIONS, MATRIX, NONACTIVE, N_CHANNELS,
    PHASES as SOLVER_PHASES, enforce_phase_caps, feasible_phase_state,
    phase_vector, zero_phase_state,
)
from phreeqpyne.particle.vessel import StepRejected

SOLVER_VERSION = "stage07_n2_tight_hybrid_box_warm_v4"
SOLVER_IMPL = "stage10_mpi_solver.batch_v1"


def _emit(self, event: str, **fields: Any) -> None:
    cb = getattr(self, "_n2_trace_cb", None)
    if cb is not None:
        record = {"event": event,
                  "context": getattr(self, "_n2_context", None),
                  "mode": getattr(self, "_n2_active_mode", None)}
        record.update({
            k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
            for k, v in fields.items()
        })
        cb(record)


def flattened_residual(ev, scales) -> np.ndarray:
    return np.concatenate([
        (ev["residual"][j] / scales[j]).ravel() for j in range(len(scales))
    ])


# -- CoupledVessel.equilibrate_total replicas (line-by-line) --------------

def _prepare_equilibrate(model, base_state, totals_kgw: np.ndarray,
                         warm_phase=None) -> dict:
    totals_solve = np.asarray(totals_kgw, dtype=float)
    frozen_hem = 0.0
    cap = (None if model.hem_step_caps is None
           else model.hem_step_caps.get(base_state.domain))
    if cap is not None:
        stored, permitted = float(cap[0]), float(cap[1])
        if not (isfinite(stored) and isfinite(permitted)
                and stored >= 0.0 and permitted >= 0.0):
            raise RuntimeError(
                f"invalid Hem step cap for {base_state.domain}: {cap}")
        frozen_hem = max(0.0, stored - permitted)
        if frozen_hem > 0.0:
            totals_solve = totals_solve.copy()
            for element, n in STOICH["Hematite"].items():
                idx = CHANNELS.index(element)
                totals_solve[idx] -= frozen_hem * float(n)
                floor = -1e-6 * max(1.0, abs(float(totals_kgw[idx])))
                if totals_solve[idx] < floor:
                    raise RuntimeError(
                        "Hem step cap exceeds shell inventory: "
                        f"{base_state.domain} {element} {totals_solve[idx]}")
                if totals_solve[idx] < 0.0:
                    totals_solve[idx] = 0.0
    warm_ok = False
    if warm_phase is not None:
        try:
            p_warm = np.asarray(warm_phase, dtype=float).copy()
            if (p_warm.shape == (len(SOLVER_PHASES),)
                    and np.all(np.isfinite(p_warm))
                    and np.all(p_warm >= 0.0)):
                solid = p_warm @ MATRIX[:, list(ACTIVE)]
                active_tot = totals_solve[list(ACTIVE)]
                over = solid > active_tot
                if np.any(over):
                    facs = [0.999999 * float(active_tot[i])
                            / float(solid[i])
                            for i in np.flatnonzero(over)
                            if float(solid[i]) > 0.0]
                    factor = min(facs) if facs else 0.0
                    p_warm = p_warm * factor
                    solid = solid * factor
                aq_warm = totals_solve.copy()
                aq_warm[list(ACTIVE)] = np.maximum(
                    active_tot - solid, 0.0)
                trial = trial_phase_state(base_state, p_warm, aq_warm)
                warm_ok = True
        except Exception:
            warm_ok = False
    if not warm_ok:
        ref_aq = np.zeros(len(ACTIVE), dtype=float)
        base_aq = np.asarray(base_state.amounts, dtype=float)
        for i, (element, idx) in enumerate(zip(ACTIVE_NAMES, ACTIVE)):
            total = max(float(totals_solve[idx]), 0.0)
            if element == "O":
                ref_aq[i] = min(float(base_aq[idx]), 0.5 * total) if total > 0 else 0.0
            else:
                ref_aq[i] = min(float(base_aq[idx]), max(1e-20, 1e-6 * total)) if total > 0 else 0.0
        trial, _, _ = feasible_phase_state(base_state, totals_solve, ref_aq)
    return {
        "base_state": base_state,
        "totals_kgw": np.asarray(totals_kgw, dtype=float),
        "totals_solve": totals_solve,
        "frozen_hem": frozen_hem,
        "trial": trial,
        "warm_seed": bool(warm_ok),
    }


def _finish_equilibrate(model, prep: dict, reacted):
    pk_caps = (None if getattr(model, "phase_kinetics_step_caps", None) is None
               else model.phase_kinetics_step_caps.get(
                   prep["base_state"].domain))
    if pk_caps:
        cb = getattr(model, "_record_phase_kinetics_eval", None)
        reacted, _ = enforce_phase_caps(
            model.chemistry, prep["base_state"], prep["totals_solve"],
            reacted, pk_caps, on_eval=cb,
            abs_floor_mol_per_kg=model.equilibrium_abs_floor_mol_per_kg)
    b_eq = np.asarray(reacted.amounts, dtype=float)
    p_eq = phase_vector(reacted)
    if prep["frozen_hem"] > 0.0:
        p_eq = p_eq.copy()
        p_eq[SOLVER_PHASES.index("Hematite")] += prep["frozen_hem"]
        reacted = trial_phase_state(reacted, p_eq, b_eq)
        reacted.diagnostics["phase_Hematite_mol_per_reference_kg"] = float(
            p_eq[SOLVER_PHASES.index("Hematite")])
    total_out = b_eq + p_eq @ MATRIX
    active_total = np.asarray(prep["totals_kgw"], dtype=float)[list(ACTIVE)]
    diff = total_out[list(ACTIVE)] - active_total
    errs = diff / np.maximum(np.abs(active_total), 1e-30)
    allowed = (1e-6 * np.abs(active_total)
               + model.equilibrium_abs_floor_mol_per_kg)
    if (not np.all(np.isfinite(diff)) or np.any(np.abs(diff) > allowed)):
        raise RuntimeError(
            "equilibrium map total mismatch "
            f"rel={dict(zip(ACTIVE_NAMES, errs))} "
            f"abs_mol_per_kg={dict(zip(ACTIVE_NAMES, diff))} "
            f"floor_mol_per_kg={model.equilibrium_abs_floor_mol_per_kg}")
    return reacted, b_eq, p_eq


def _react_with_fallback(model, prep: dict):
    base_state = prep["base_state"]
    try:
        return model.chemistry.react(prep["trial"])
    except Exception as first_exc:
        model.chemistry.reset_engine(base_state.domain)
        trial0 = zero_phase_state(base_state, prep["totals_solve"])
        try:
            reacted = model.chemistry.react(trial0)
        except Exception as exc:
            model.chemistry.reset_engine(base_state.domain)
            raise RuntimeError(
                f"equilibrium map failed; feasible={first_exc}; zero={exc}"
            ) from exc
        if model.verbose:
            print(f"      equilibrium feasible seed failed, zero fallback used: {first_exc}")
        return reacted


def equilibrate_items(model, pairs, warm_phases=None):
    """Batched ``[(state, b_eq, p_eq), ...]`` for ``(base_state, totals)`` pairs.

    Without ``chemistry.react_batch`` this is the serial
    ``model.equilibrate_total`` per pair.  With it (the MPI proxy), the
    feasible-seed maps of all pairs run in one batch; a failed item triggers
    the serial reset/zero-seed fallback on its own domain only, and that
    domain's later items in the same batch are re-run one by one in order.
    """
    pairs = list(pairs)
    if not pairs:
        return []
    rb = getattr(model.chemistry, "react_batch", None)
    if rb is None:
        return [model.equilibrate_total(base, totals) for base, totals in pairs]
    warm_list = (list(warm_phases) if warm_phases is not None
                 and len(warm_phases) == len(pairs) else [None] * len(pairs))
    preps = [_prepare_equilibrate(model, base, totals, warm)
             for (base, totals), warm in zip(pairs, warm_list)]
    results = rb([p["trial"] for p in preps])
    domains = [p["base_state"].domain for p in preps]
    first_fail: dict[str, int] = {}
    for idx, (dom, res) in enumerate(zip(domains, results)):
        if isinstance(res, Exception) and dom not in first_fail:
            first_fail[dom] = idx
    out: list = [None] * len(preps)
    for idx, prep in enumerate(preps):
        dom = domains[idx]
        if dom in first_fail and idx >= first_fail[dom]:
            continue
        res = results[idx]
        if isinstance(res, Exception):
            raise RuntimeError(
                f"unexpected batch failure before first failure of domain {dom!r}: {res}")
        out[idx] = _finish_equilibrate(model, prep, res)
    for dom, ff in first_fail.items():
        indices = [i for i in range(ff, len(preps)) if domains[i] == dom]
        first_idx = indices[0]
        first_exc = results[first_idx]
        model.chemistry.reset_engine(dom)
        trial0 = zero_phase_state(preps[first_idx]["base_state"],
                                  preps[first_idx]["totals_solve"])
        try:
            reacted = model.chemistry.react(trial0)
        except Exception as exc:
            model.chemistry.reset_engine(dom)
            raise RuntimeError(
                f"equilibrium map failed; feasible={first_exc}; zero={exc}"
            ) from exc
        if model.verbose:
            print(f"      equilibrium feasible seed failed, zero fallback used: {first_exc}")
        out[first_idx] = _finish_equilibrate(model, preps[first_idx], reacted)
        for idx in indices[1:]:
            out[idx] = _finish_equilibrate(
                model, preps[idx], _react_with_fallback(model, preps[idx]))
    return out


# -- batched evaluate_all / Jacobian --------------------------------------

class _BatchEvaluator:
    """Batched equivalent of the nested ``build_full_totals``/``evaluate_all``
    and Jacobian loop shared by ``Stage5Vessel._solve_core`` and
    ``n2_fixed_solver.solve_core_fixed``."""

    def __init__(self, model, dt, scales, init_by_class, caps_by_class,
                 p_old_by_class, base_states, old_bulk,
                 new_bulk_nonactive, profiles_nonactive,
                 warm_phase_seed: bool = False,
                 warm_phase_track: bool = True):
        self.model = model
        self.dt = dt
        self.scales = scales
        self.init_by_class = init_by_class
        self.caps_by_class = caps_by_class
        self.p_old_by_class = p_old_by_class
        self.base_states = base_states
        self.old_bulk = old_bulk
        self.new_bulk_nonactive = new_bulk_nonactive
        self.profiles_nonactive = profiles_nonactive
        self.classes = model.classes
        self.warm_phase_seed = bool(warm_phase_seed)
        self.warm_phase_track = bool(warm_phase_track)
        self._warm_p_eq = None

    def build_full_totals(self, j, x_active):
        full = np.zeros((self.init_by_class[j].shape[0], N_CHANNELS), dtype=float)
        full[:, NONACTIVE] = self.profiles_nonactive[j][:, NONACTIVE]
        full[:, list(ACTIVE)] = x_active
        return full

    def _assemble(self, eq_states, b_eq, p_eq):
        classes = self.classes
        init_by_class = self.init_by_class
        caps_by_class = self.caps_by_class
        p_old_by_class = self.p_old_by_class
        source_by_class = []
        total_source_by_class = []
        for j in range(len(classes)):
            src = np.zeros((init_by_class[j].shape[0], len(ACTIVE)), dtype=float)
            for k in range(init_by_class[j].shape[0]):
                delta = (p_old_by_class[j][k] - p_eq[j][k]) @ MATRIX[:, list(ACTIVE)]
                src[k] = caps_by_class[j][k] * delta
            source_by_class.append(src)
            total_source_by_class.append(np.sum(src, axis=0))
        new_bulk_active, profiles_active = self.model._kernel_eval(
            self.dt, source_by_class, init_by_class, caps_by_class,
            self.old_bulk, total_source_by_class)
        residuals = [profiles_active[j] - b_eq[j] for j in range(len(classes))]
        return {
            "eq_states": eq_states, "b_eq": b_eq, "p_eq": p_eq,
            "source": source_by_class, "residual": residuals,
            "new_bulk_active": new_bulk_active,
            "profiles_active": profiles_active,
            "profiles_nonactive": self.profiles_nonactive,
            "new_bulk_nonactive": self.new_bulk_nonactive,
        }

    def evaluate_all(self, x_values):
        classes = self.classes
        init_by_class = self.init_by_class
        base_states = self.base_states
        eq_states = [[None] * init_by_class[j].shape[0] for j in range(len(classes))]
        b_eq = [np.zeros((init_by_class[j].shape[0], len(ACTIVE))) for j in range(len(classes))]
        p_eq = [np.zeros((init_by_class[j].shape[0], len(SOLVER_PHASES))) for j in range(len(classes))]
        items = []
        slots = []
        for j in range(len(classes)):
            totals = self.build_full_totals(j, x_values[j])
            for k in range(init_by_class[j].shape[0]):
                items.append((base_states[j][k], totals[k]))
                slots.append((j, k))
        warm_flat = None
        if self.warm_phase_seed:
            src = (self._warm_p_eq if self._warm_p_eq is not None
                   else self.p_old_by_class)
            warm_flat = []
            for j in range(len(classes)):
                for k in range(init_by_class[j].shape[0]):
                    warm_flat.append(src[j][k])
        results = equilibrate_items(self.model, items, warm_flat)
        for (j, k), (state, be, pe) in zip(slots, results):
            eq_states[j][k] = state
            b_eq[j][k] = be[list(ACTIVE)]
            p_eq[j][k] = pe
        if self.warm_phase_seed and self.warm_phase_track:
            self._warm_p_eq = [np.asarray(arr, dtype=float).copy()
                               for arr in p_eq]
        return self._assemble(eq_states, b_eq, p_eq)

    def jacobian(self, x_list, ev, eps_rel):
        classes = self.classes
        init_by_class = self.init_by_class
        base_states = self.base_states
        cols = []
        items = []
        warm_items = []
        for j in range(len(classes)):
            n_shell = init_by_class[j].shape[0]
            for k in range(n_shell):
                for e_i in range(len(ACTIVE)):
                    step = eps_rel * max(abs(x_list[j][k, e_i]), self.scales[j][k, e_i])
                    x_pert = x_list[j].copy()
                    x_pert[k, e_i] += step
                    totals = self.build_full_totals(j, x_pert)
                    cols.append((j, k, e_i, step))
                    items.append((base_states[j][k], totals[k]))
                    if self.warm_phase_seed:
                        warm_items.append(ev["p_eq"][j][k])
        res_cols = equilibrate_items(
            self.model, items, warm_items if self.warm_phase_seed else None)
        res = flattened_residual(ev, self.scales)
        ncols = res.size
        J = np.zeros((ncols, ncols), dtype=float)
        for col, ((j, k, e_i, step), (state, be, pe)) in enumerate(zip(cols, res_cols)):
            b2 = [arr.copy() for arr in ev["b_eq"]]
            p2 = [arr.copy() for arr in ev["p_eq"]]
            eq2 = [list(lst) for lst in ev["eq_states"]]
            b2[j][k] = be[list(ACTIVE)]
            p2[j][k] = pe
            eq2[j][k] = state
            ev_p = self._assemble(eq2, b2, p2)
            res_p = flattened_residual(ev_p, self.scales)
            J[:, col] = (res_p - res) / (step / self.scales[j][k, e_i])
        return J


# -- original tight Newton core (Stage5Vessel._solve_core replica) --------

def _solve_core_mpi(self, dt: float, guess_mode: str):
    classes = self.classes
    old_bulk = np.asarray(self.bulk.amounts, dtype=float)
    init_by_class = [np.asarray([s.amounts for s in item["states"]], dtype=float)
                     for item in classes]
    caps_by_class = [np.asarray(item["capacities"], dtype=float) for item in classes]
    p_old_by_class = [np.asarray([phase_vector(s) for s in item["states"]], dtype=float)
                      for item in classes]
    base_states = [[s for s in item["states"]] for item in classes]
    new_bulk_nonactive, profiles_nonactive = self._transport_nonactive(dt)
    x_list = []
    scales = []
    for j, item in enumerate(classes):
        total_old = (init_by_class[j][:, list(ACTIVE)]
                     + p_old_by_class[j] @ MATRIX[:, list(ACTIVE)])
        x_list.append(total_old.copy())
        scales.append(np.maximum(np.abs(total_old), 1e-3))
    if guess_mode == "bulk":
        x_list = self._predict_shell_totals(
            init_by_class, p_old_by_class, scales)
    evl = _BatchEvaluator(self, dt, scales, init_by_class, caps_by_class,
                          p_old_by_class, base_states, old_bulk,
                          new_bulk_nonactive, profiles_nonactive)
    candidate_mode = self.feasibility_version in CANDIDATE_VERSIONS
    history = []
    trace = []
    last_diag = None
    for iteration in range(self.max_iter):
        ev = evl.evaluate_all(x_list)
        res = flattened_residual(ev, scales)
        rnorm = float(np.max(np.abs(res)))
        history.append(rnorm)
        total_converged = bool(rnorm <= self.tol)
        diag = None
        if candidate_mode:
            diag = self._candidate_diagnostics(
                ev, x_list, init_by_class, caps_by_class, old_bulk)
            diag["scaled_total_residual"] = rnorm
            diag["total_converged"] = total_converged
            diag["accepted_iteration"] = None
            diag["newton_trace"] = trace
            trace.append(self._candidate_summary(diag, rnorm, total_converged, iteration))
            ev["candidate_feasibility"] = diag
            last_diag = diag
        if self.verbose:
            print(f"    newton {iteration}: residual {rnorm:.3e}")
            if candidate_mode:
                print(f"      candidate feasible={diag['feasible']} nonnegative={diag['nonnegative']} "
                      f"mismatch_max={diag['mismatch_max_ratio']:.3e} "
                      f"interface_max={diag['interface_max_ratio']:.3e}")
            for j in range(len(classes)):
                print("      x", np.array2string(x_list[j], precision=5),
                      "resmax", np.array2string(np.max(np.abs(ev["residual"][j]), axis=0), precision=2))
                if np.max(np.abs(ev["residual"][j] / scales[j])) > self.tol:
                    print("      scaled_res", np.array2string(ev["residual"][j] / scales[j], precision=3))
        if total_converged and (not candidate_mode or diag["feasible"]):
            if candidate_mode:
                diag["accepted_iteration"] = iteration
                diag["accepted_scaled_total_residual"] = rnorm
            return ev, iteration + 1
        J = evl.jacobian(x_list, ev, self.eps_rel)
        try:
            delta = np.linalg.solve(J, -res)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(J, -res, rcond=None)[0]
        if self.verbose:
            print("      cond", f"{np.linalg.cond(J):.2e}", "dx_scaled_max", f"{np.max(np.abs(delta)):.3e}")
        dx = []
        col = 0
        for j in range(len(classes)):
            d = np.zeros_like(x_list[j])
            for k in range(x_list[j].shape[0]):
                for e_i in range(len(ACTIVE)):
                    d[k, e_i] = delta[col] * scales[j][k, e_i]
                    col += 1
            dx.append(d)
        alpha = 1.0
        accepted = False
        reference = max(history[-5:])
        for _ in range(30):
            x_new = [x_list[j] + alpha * dx[j] for j in range(len(classes))]
            if any(np.any(xn <= 0) or not np.all(np.isfinite(xn)) for xn in x_new):
                alpha *= 0.5
                continue
            try:
                ev_new = evl.evaluate_all(x_new)
            except Exception:
                alpha *= 0.5
                continue
            rn = float(np.max(np.abs(flattened_residual(ev_new, scales))))
            trial_finite = True
            if candidate_mode:
                dnew = self._candidate_diagnostics(
                    ev_new, x_new, init_by_class, caps_by_class, old_bulk)
                rn_converged = bool(rn <= self.tol)
                dnew["scaled_total_residual"] = rn
                dnew["total_converged"] = rn_converged
                dnew["accepted_iteration"] = None
                dnew["newton_trace"] = trace
                trace.append(self._candidate_summary(
                    dnew, rn, rn_converged, iteration, phase="trial", alpha=alpha))
                ev_new["candidate_feasibility"] = dnew
                last_diag = dnew
                trial_finite = bool(dnew["finite"])
            if self.verbose:
                print(f"      trial alpha={alpha:.4g} residual {rn:.3e}"
                      + (f" feasible={last_diag['feasible']}" if candidate_mode else ""))
            nonmonotone = rn <= rnorm * 10.0 and rn <= reference - 1e-4 * alpha * rnorm
            if trial_finite and (rn < rnorm or nonmonotone):
                x_list = x_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            message = "coupled Newton line search failed"
            if candidate_mode and last_diag is not None:
                message += (
                    f" (candidate feasible={last_diag['feasible']}, "
                    f"nonnegative={last_diag['nonnegative']}, "
                    f"mismatch_max_ratio={last_diag['mismatch_max_ratio']:.3e}, "
                    f"interface_max_ratio={last_diag['interface_max_ratio']:.3e})")
            raise StepRejected(message)
    message = "coupled step did not converge"
    if candidate_mode and last_diag is not None:
        message += (
            f" (candidate feasible={last_diag['feasible']}, "
            f"nonnegative={last_diag['nonnegative']}, "
            f"mismatch_max_ratio={last_diag['mismatch_max_ratio']:.3e}, "
            f"interface_max_ratio={last_diag['interface_max_ratio']:.3e})")
    raise StepRejected(message)


# -- fixed strict-monotone bounded-box core (n2_fixed_solver replica) -----

def solve_core_fixed_mpi(self, dt: float, guess_mode: str, *,
                         box_step: float = 0.5,
                         max_iter: Optional[int] = None):
    self._n2_active_mode = guess_mode
    classes = self.classes
    old_bulk = np.asarray(self.bulk.amounts, dtype=float)
    init_by_class = [np.asarray([s.amounts for s in item["states"]], dtype=float)
                     for item in classes]
    caps_by_class = [np.asarray(item["capacities"], dtype=float) for item in classes]
    p_old_by_class = [np.asarray([phase_vector(s) for s in item["states"]], dtype=float)
                      for item in classes]
    base_states = [[s for s in item["states"]] for item in classes]
    new_bulk_nonactive, profiles_nonactive = self._transport_nonactive(dt)
    x_list = []
    scales = []
    for j, item in enumerate(classes):
        total_old = (init_by_class[j][:, list(ACTIVE)]
                     + p_old_by_class[j] @ MATRIX[:, list(ACTIVE)])
        x_list.append(total_old.copy())
        scales.append(np.maximum(np.abs(total_old), 1e-3))
    if guess_mode == "bulk":
        x_list = self._predict_shell_totals(
            init_by_class, p_old_by_class, scales)
    elif guess_mode == "warm":
        warm = getattr(self, "_n2_warm_x", None)
        if warm is None:
            raise StepRejected("warm guess requested without a prepared warm state")
        if any(np.asarray(w).shape != x.shape for w, x in zip(warm, x_list)):
            raise StepRejected("warm guess shape differs from shell inventory shape")
        x_list = [np.asarray(w, dtype=float).copy() for w in warm]
        if any(np.any(~np.isfinite(x)) or np.any(x <= 0.0) for x in x_list):
            raise StepRejected("warm guess is not strictly positive and finite")
    elif guess_mode != "old":
        raise ValueError(f"unknown guess_mode: {guess_mode}")
    _emit(self, "solve_start", dt=float(dt), guess_mode=guess_mode,
          box_step=float(box_step), tol=float(self.tol), eps_rel=float(self.eps_rel),
          x_initial=[np.asarray(x, dtype=float).tolist() for x in x_list])

    evl = _BatchEvaluator(self, dt, scales, init_by_class, caps_by_class,
                          p_old_by_class, base_states, old_bulk,
                          new_bulk_nonactive, profiles_nonactive)
    candidate_mode = self.feasibility_version in CANDIDATE_VERSIONS
    trace = []
    last_diag = None
    n_iter = int(self.max_iter if max_iter is None else max_iter)
    for iteration in range(n_iter):
        ev = evl.evaluate_all(x_list)
        res = flattened_residual(ev, scales)
        rnorm = float(np.max(np.abs(res)))
        total_converged = bool(rnorm <= self.tol)
        diag = None
        if candidate_mode:
            diag = self._candidate_diagnostics(
                ev, x_list, init_by_class, caps_by_class, old_bulk)
            diag["scaled_total_residual"] = rnorm
            diag["total_converged"] = total_converged
            diag["accepted_iteration"] = None
            diag["newton_trace"] = trace
            trace.append(self._candidate_summary(diag, rnorm, total_converged, iteration))
            ev["candidate_feasibility"] = diag
            last_diag = diag
        if self.verbose:
            print(f"    newton {iteration}: residual {rnorm:.3e}")
            if candidate_mode:
                print(f"      candidate feasible={diag['feasible']} nonnegative={diag['nonnegative']} "
                      f"mismatch_max={diag['mismatch_max_ratio']:.3e} "
                      f"interface_max={diag['interface_max_ratio']:.3e}")
        _emit(self, "iterate", iteration=int(iteration), rnorm=rnorm,
              converged=bool(total_converged),
              feasible=bool(diag["feasible"]) if diag is not None else None)
        if total_converged and (not candidate_mode or diag["feasible"]):
            if candidate_mode:
                diag["accepted_iteration"] = iteration
                diag["accepted_scaled_total_residual"] = rnorm
            _emit(self, "solve_done", dt=float(dt), guess_mode=guess_mode,
                  iterations=int(iteration + 1), rnorm=rnorm)
            return ev, iteration + 1
        ncols = res.size
        J = evl.jacobian(x_list, ev, self.eps_rel)
        box_active = []
        if box_step > 0.0:
            lower = np.concatenate([
                (-float(box_step) * (x_list[j] / scales[j])).ravel()
                for j in range(len(classes))])
            free = np.ones(ncols, dtype=bool)
            delta = np.zeros(ncols, dtype=float)
            for _as in range(2 * ncols + 1):
                idx = np.where(free)[0]
                rhs = -res.copy()
                if np.any(~free):
                    rhs = rhs - J[:, ~free] @ delta[~free]
                if idx.size:
                    delta[idx] = np.linalg.lstsq(J[:, idx], rhs, rcond=None)[0]
                viol = free & (delta < lower - 1e-6 * (1.0 + np.abs(lower)))
                if not np.any(viol):
                    break
                cand = np.where(viol)[0]
                best = None
                for ci in cand:
                    score = ((lower[ci] - delta[ci])
                             / max(abs(float(lower[ci])), 1e-30))
                    if best is None or score > best[0]:
                        best = (score, int(ci), float(lower[ci]))
                delta[best[1]] = best[2]
                free[best[1]] = False
            box_active = np.where(~free)[0].tolist()
        else:
            try:
                delta = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(J, -res, rcond=None)[0]
        lin_res = float(np.max(np.abs(J @ delta + res)))
        _emit(self, "newton_step", iteration=int(iteration), rnorm=rnorm,
              cond=float(np.linalg.cond(J)),
              dx_scaled_max=float(np.max(np.abs(delta))),
              box_active=box_active,
              linear_residual_max=lin_res)
        dx = []
        col = 0
        for j in range(len(classes)):
            d = np.zeros_like(x_list[j])
            for k in range(x_list[j].shape[0]):
                for e_i in range(len(ACTIVE)):
                    d[k, e_i] = delta[col] * scales[j][k, e_i]
                    col += 1
            dx.append(d)
        alpha = 1.0
        accepted = False
        for ls_try in range(30):
            x_new = [x_list[j] + alpha * dx[j] for j in range(len(classes))]
            if any(np.any(xn <= 0) or not np.all(np.isfinite(xn)) for xn in x_new):
                _emit(self, "line_search_reject", iteration=int(iteration),
                      alpha=float(alpha), reason="nonpositive_or_nonfinite")
                alpha *= 0.5
                continue
            try:
                ev_new = evl.evaluate_all(x_new)
            except Exception as exc:
                _emit(self, "line_search_reject", iteration=int(iteration),
                      alpha=float(alpha), reason="evaluate_error",
                      error=f"{type(exc).__name__}: {str(exc)[:160]}")
                alpha *= 0.5
                continue
            rn = float(np.max(np.abs(flattened_residual(ev_new, scales))))
            trial_finite = True
            if candidate_mode:
                dnew = self._candidate_diagnostics(
                    ev_new, x_new, init_by_class, caps_by_class, old_bulk)
                rn_converged = bool(rn <= self.tol)
                dnew["scaled_total_residual"] = rn
                dnew["total_converged"] = rn_converged
                dnew["accepted_iteration"] = None
                dnew["newton_trace"] = trace
                trace.append(self._candidate_summary(
                    dnew, rn, rn_converged, iteration, phase="trial", alpha=alpha))
                ev_new["candidate_feasibility"] = dnew
                last_diag = dnew
                trial_finite = bool(dnew["finite"])
            if self.verbose:
                print(f"      trial alpha={alpha:.4g} residual {rn:.3e}"
                      + (f" feasible={last_diag['feasible']}" if candidate_mode else ""))
            if trial_finite and rn < rnorm:
                _emit(self, "line_search_accept", iteration=int(iteration),
                      alpha=float(alpha), rnorm_old=rnorm, rnorm_new=rn,
                      ls_tries=int(ls_try + 1), box_active=box_active)
                x_list = x_new
                accepted = True
                break
            _emit(self, "line_search_reject", iteration=int(iteration),
                  alpha=float(alpha), reason="no_decrease" if trial_finite else "nonfinite",
                  rnorm_old=rnorm, rnorm_new=rn)
            alpha *= 0.5
        if not accepted:
            message = "fixed coupled Newton line search failed (strict monotone max-norm)"
            if candidate_mode and last_diag is not None:
                message += (
                    f" (candidate feasible={last_diag['feasible']}, "
                    f"nonnegative={last_diag['nonnegative']}, "
                    f"mismatch_max_ratio={last_diag['mismatch_max_ratio']:.3e}, "
                    f"interface_max_ratio={last_diag['interface_max_ratio']:.3e})")
            _emit(self, "solve_failed", dt=float(dt), guess_mode=guess_mode,
                  reason="line_search", message=message)
            raise StepRejected(message)
    message = "fixed coupled step did not converge"
    if candidate_mode and last_diag is not None:
        message += (
            f" (candidate feasible={last_diag['feasible']}, "
            f"nonnegative={last_diag['nonnegative']}, "
            f"mismatch_max_ratio={last_diag['mismatch_max_ratio']:.3e}, "
            f"interface_max_ratio={last_diag['interface_max_ratio']:.3e})")
    _emit(self, "solve_failed", dt=float(dt), guess_mode=guess_mode,
          reason="max_iter", message=message)
    raise StepRejected(message)


# -- N2 v4 hybrid strategy (n2_hybrid_solver._solve_v4 replica) -----------

def _solve_v4_mpi(self, dt: float):
    cfg = getattr(self, "_n2_solver_cfg", {})
    box_step = float(cfg.get("box_step", 0.5))
    warm_divisor = float(cfg.get("warm_divisor", 2.0))
    warm_depth = int(cfg.get("warm_depth", 1))
    attempts = []

    def run(mode, context, use_dt, strategy):
        prev_ctx = getattr(self, "_n2_context", None)
        prev_mode = getattr(self, "_n2_active_mode", None)
        self._n2_context = context
        self._n2_active_mode = mode
        _emit(self, "attempt_start", context=context, mode=mode,
              strategy=strategy, dt=float(use_dt),
              start_time_s=float(self.time_s))
        try:
            if strategy == "original_tight":
                orig = getattr(self, "_n2_original_solve_core", None)
                if orig is None:
                    raise StepRejected("original tight core is unavailable")
                out = orig(float(use_dt), mode)
            elif strategy == "bounded_box":
                out = solve_core_fixed_mpi(self, float(use_dt), mode,
                                           box_step=box_step)
            else:
                raise ValueError(strategy)
            attempts.append({"context": context, "mode": mode,
                             "strategy": strategy, "dt_s": float(use_dt),
                             "ok": True, "iterations": int(out[1])})
            _emit(self, "attempt_done", context=context, mode=mode,
                  strategy=strategy, dt=float(use_dt), ok=True,
                  iterations=int(out[1]))
            return out
        except StepRejected as exc:
            attempts.append({"context": context, "mode": mode,
                             "strategy": strategy, "dt_s": float(use_dt),
                             "ok": False, "error": str(exc)})
            _emit(self, "attempt_done", context=context, mode=mode,
                  strategy=strategy, dt=float(use_dt), ok=False,
                  error=str(exc))
            raise
        finally:
            self._n2_context = prev_ctx
            self._n2_active_mode = prev_mode

    last_exc = None
    for strategy in ("original_tight", "bounded_box"):
        for mode in ("bulk", "old"):
            try:
                self._n2_attempts = attempts
                return run(mode, "target_primary", dt, strategy)
            except StepRejected as exc:
                last_exc = exc

    if warm_divisor > 1.0:
        divisors = [warm_divisor ** (level + 1)
                    for level in range(max(1, warm_depth))]
        for div in divisors:
            pre_dt = dt / div
            pre_ev = None
            for strategy in ("original_tight", "bounded_box"):
                if pre_ev is not None:
                    break
                for mode in ("bulk", "old"):
                    try:
                        pre_out = run(
                            mode, f"warm_preliminary_dt_div_{div:g}",
                            pre_dt, strategy)
                        pre_ev = pre_out[0]
                        break
                    except StepRejected as exc:
                        last_exc = exc
            if pre_ev is None:
                continue
            mat_act = MATRIX[:, list(ACTIVE)]
            warm_x = []
            bad = False
            for j in range(len(pre_ev["b_eq"])):
                xw = (np.asarray(pre_ev["b_eq"][j], dtype=float)
                      + np.asarray(pre_ev["p_eq"][j], dtype=float) @ mat_act)
                if np.any(~np.isfinite(xw)) or np.any(xw <= 0.0):
                    bad = True
                    break
                warm_x.append(xw)
            if bad:
                _emit(self, "warm_guess_invalid", divisor=float(div))
                continue
            self._n2_warm_x = warm_x
            _emit(self, "warm_guess_ready", divisor=float(div),
                  pre_dt=float(pre_dt),
                  x=[np.asarray(w, dtype=float).tolist() for w in warm_x])
            try:
                self._n2_attempts = attempts
                return run("warm", "target_warm", dt, "bounded_box")
            except StepRejected as exc:
                last_exc = exc

    self._n2_attempts = attempts
    detail = "; ".join(
        f"{a['context']}/{a['mode']}/{a['strategy']}@{a['dt_s']:g}="
        f"{'ok' if a['ok'] else 'fail'}" for a in attempts)
    raise StepRejected(
        f"hybrid solver exhausted attempts: {detail}; last={last_exc}")


def install_mpi_hybrid_solver(
    model,
    *,
    box_step: float = 0.5,
    warm_divisor: float = 2.0,
    warm_depth: int = 1,
    trace_cb: Optional[Callable[[dict], None]] = None,
) -> None:
    if getattr(model.chemistry, "react_batch", None) is None:
        raise TypeError(
            "install_mpi_hybrid_solver requires a chemistry with react_batch "
            "(Stage10MpiRmChemistry or threaded Stage10RmChemistry)")
    model._n2_solver_cfg = {
        "solver_version": SOLVER_VERSION,
        "solver_impl": SOLVER_IMPL,
        "box_step": float(box_step),
        "warm_divisor": float(warm_divisor),
        "warm_depth": int(warm_depth),
    }
    model._n2_original_solve_core = types.MethodType(_solve_core_mpi, model)
    model._n2_trace_cb = trace_cb
    model._n2_context = None
    model._n2_active_mode = None
    model._n2_attempts = []
    model._solve = types.MethodType(_solve_v4_mpi, model)
