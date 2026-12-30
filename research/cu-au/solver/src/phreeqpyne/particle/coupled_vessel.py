"""Implicit coupled particle diffusion and mineral equilibrium step (exploration v3).

Every shell solves for its final equilibrium assemblage and aqueous composition
at once: the native diffusion kernel includes the net solid-to-aqueous reaction
source while a shared nonlinear residual enforces ``transported aqueous =
equilibrium aqueous at the shell total inventory``. The vessel bulk is closed
by an affine fixed-bath probe over the active reaction channels. A step is
committed only after all exploration conservation controls pass; otherwise the
complete accepted state is restored. This module is an independent exploration
entry and does not replace the formal sequential vessel model.
"""
from __future__ import annotations

import copy
from math import isfinite
from pathlib import Path

import numpy as np

from phreeqpyne.icdr.linked import (
    CHANNELS, ChemicalState, SavedStateChemistry, STOICH, phase_amounts,
)
from phreeqpyne.particle.model import bath_gold_rate as s10bgr
from phreeqpyne.icdr.native import IcdrKernelError
from phreeqpyne.icdr.targeted_coupling import trial_phase_state
from phreeqpyne.particle.step_audit import audit_coupled_transport
from phreeqpyne.particle.vessel import (
    ELEMENT_CHANNELS, N_CHANNELS, StepRejected, VesselModel,
)

PHASES = tuple(STOICH)
MATRIX = np.array(
    [[STOICH[p].get(c, 0.0) for c in CHANNELS] for p in PHASES], dtype=float
)
ACTIVE_NAMES = ("Cu", "Fe", "S", "Au", "O")
ACTIVE = tuple(CHANNELS.index(e) for e in ACTIVE_NAMES)
NONACTIVE = tuple(i for i in range(N_CHANNELS) if i not in ACTIVE)
FEASIBILITY_VERSIONS = (
    "legacy_total_only_v0", "candidate_feasible_v1", "candidate_feasible_v2",
    "candidate_feasible_v3",
)
CANDIDATE_VERSIONS = (
    "candidate_feasible_v1", "candidate_feasible_v2", "candidate_feasible_v3",
)
GLOBAL_BUDGET_VERSIONS = ("candidate_feasible_v2", "candidate_feasible_v3")


def phase_vector(state: ChemicalState) -> np.ndarray:
    phases = phase_amounts(state.raw)
    return np.array([phases.get(p, 0.0) for p in PHASES], dtype=float)


def zero_phase_state(state: ChemicalState, amounts: np.ndarray) -> ChemicalState:
    return trial_phase_state(state, np.zeros(len(PHASES), dtype=float),
                             np.asarray(amounts, dtype=float))


def _nnls(A: np.ndarray, b: np.ndarray, max_iter: int = 80) -> np.ndarray:
    """Dense Lawson-Hanson nonnegative least squares for phase seeding."""
    x = np.zeros(A.shape[1], dtype=float)
    passive = np.zeros(A.shape[1], dtype=bool)
    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(b))), float(np.max(np.abs(A))))

    def residual(y):
        return b - A @ y

    for _ in range(max_iter):
        r = residual(x)
        gradient = A.T @ r
        gradient[passive] = -np.inf
        j = int(np.argmax(gradient))
        if gradient[j] <= tolerance:
            break
        passive[j] = True
        while True:
            z = np.zeros_like(x)
            z[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if np.all(z[passive] > 0):
                x = z
                break
            negative = passive & (z <= 0)
            ratios = x[negative] / (x[negative] - z[negative])
            alpha = float(np.min(ratios)) if ratios.size else 0.0
            x = x + alpha * (z - x)
            passive &= x > tolerance
            if not passive.any():
                x = np.zeros_like(x)
                break
    return np.maximum(x, 0.0)


def feasible_phase_state(base: ChemicalState, totals: np.ndarray,
                         reference_aqueous: np.ndarray):
    """Seed a nonnegative solid/aqueous partition with exact active totals."""
    totals = np.asarray(totals, dtype=float)
    if totals.shape != (N_CHANNELS,) or not np.all(np.isfinite(totals)) or np.any(totals < 0):
        raise ValueError("invalid shell totals")
    active_totals = totals[list(ACTIVE)]
    ref = np.asarray(reference_aqueous, dtype=float)
    if ref.shape != (len(ACTIVE),) or not np.all(np.isfinite(ref)) or np.any(ref < 0):
        raise ValueError("invalid aqueous reference")
    ref = np.minimum(ref, 0.5 * active_totals)
    target_solid = active_totals - ref
    stoich = MATRIX[:, list(ACTIVE)].T
    weights = 1.0 / np.maximum(active_totals, 1e-8)
    phases = _nnls(stoich * weights[:, None], target_solid * weights)
    solid = phases @ MATRIX[:, list(ACTIVE)]
    excess = solid - active_totals
    if np.any(excess > 0):
        factors = [0.999999 * t / s for s, t in zip(solid, active_totals) if s > t]
        if factors:
            phases = phases * min(factors)
            solid = phases @ MATRIX[:, list(ACTIVE)]
    aqueous = totals.copy()
    aqueous[list(ACTIVE)] = np.maximum(active_totals - solid, 0.0)
    return trial_phase_state(base, phases, aqueous), phases, aqueous


def enforce_phase_caps(chemistry, base_state: ChemicalState,
                       totals_kgw: np.ndarray, reacted: ChemicalState,
                       phase_caps: dict[str, float], *,
                       on_eval=None,
                       abs_floor_mol_per_kg: float = 0.0):
    """Apply per-shell upper bounds on net phase precipitation.

    Only called when a versioned ``phase_kinetics`` block is enabled.  A
    capped phase whose unconstrained equilibrium amount exceeds its cap is
    held inert at the cap and the remaining accessible system is re-solved.
    Returns the (possibly re-equilibrated) state and a diagnostic dictionary.
    """
    if not phase_caps:
        return reacted, {"binding": False, "fixed_phases": [], "rounds": 0}
    if phase_caps is None or not isinstance(phase_caps, dict):
        raise ValueError("phase_caps must be a mapping")
    totals = np.asarray(totals_kgw, dtype=float)
    caps: dict[str, float] = {}
    for phase, raw_cap in phase_caps.items():
        if phase not in PHASES:
            raise ValueError(f"unknown phase in phase caps: {phase!r}")
        if phase in ("Hematite", "Au(element)"):
            raise ValueError(f"{phase} is protected from phase-kinetics caps")
        cap = float(raw_cap)
        if not (isfinite(cap) and cap >= 0.0):
            raise ValueError(f"invalid phase cap for {phase}: {raw_cap!r}")
        caps[phase] = cap

    def cap_tol(cap: float) -> float:
        return 1e-10 * max(1.0, abs(cap))

    def emit(binding: bool, fixed: list[str], rounds: int,
             p_uncon: np.ndarray, p_final: np.ndarray) -> dict:
        info = {
            "domain": str(base_state.domain),
            "binding": bool(binding),
            "fixed_phases": list(fixed),
            "rounds": int(rounds),
            "caps": dict(caps),
            "unconstrained_mol_per_kgw": {
                phase: float(p_uncon[PHASES.index(phase)]) for phase in caps},
            "final_mol_per_kgw": {
                phase: float(p_final[PHASES.index(phase)]) for phase in caps},
        }
        if on_eval is not None:
            on_eval(dict(info))
        return info

    p_uncon = phase_vector(reacted)
    violating = [
        phase for phase in caps
        if float(p_uncon[PHASES.index(phase)]) > caps[phase] + cap_tol(caps[phase])
    ]
    if not violating:
        return reacted, emit(False, [], 0, p_uncon, p_uncon)
    fixed = [phase for phase in PHASES if phase in violating]
    rounds = 0
    final_state = reacted
    final_p = p_uncon
    while True:
        rounds += 1
        if rounds > len(caps) + 1:
            raise RuntimeError(
                f"phase-kinetics active set did not settle for {base_state.domain}: "
                f"fixed={fixed}")
        totals_access = totals.copy()
        for phase in fixed:
            ip = PHASES.index(phase)
            cap = caps[phase]
            for c_idx in np.flatnonzero(MATRIX[ip] != 0.0):
                totals_access[c_idx] -= cap * float(MATRIX[ip, c_idx])
                floor = -1e-12 * max(1.0, abs(float(totals[c_idx])))
                if totals_access[c_idx] < floor:
                    raise RuntimeError(
                        "phase kinetics cap exceeds shell inventory: "
                        f"{base_state.domain} {phase} {CHANNELS[c_idx]} "
                        f"{totals_access[c_idx]}")
                if totals_access[c_idx] < 0.0:
                    totals_access[c_idx] = 0.0
        ref_aq = np.zeros(len(ACTIVE), dtype=float)
        base_aq = np.asarray(base_state.amounts, dtype=float)
        for i, (element, idx) in enumerate(zip(ACTIVE_NAMES, ACTIVE)):
            total = max(float(totals_access[idx]), 0.0)
            if total <= 0.0:
                continue
            if element == "O":
                ref_aq[i] = min(float(base_aq[idx]), 0.5 * total)
            else:
                ref_aq[i] = min(float(base_aq[idx]),
                                max(1e-8, 1e-6 * total))
        seed, p_seed, _ = feasible_phase_state(base_state, totals_access, ref_aq)
        aqueous_seed = np.asarray(seed.amounts, dtype=float).copy()
        p_trial = np.asarray(p_seed, dtype=float).copy()
        for phase in fixed:
            ip = PHASES.index(phase)
            aqueous_seed += p_trial[ip] * MATRIX[ip]
            p_trial[ip] = caps[phase]
        trial = trial_phase_state(base_state, p_trial, aqueous_seed)
        try:
            result = chemistry.react_accessible(trial, inactive=tuple(fixed))
        except Exception as first_exc:
            chemistry.reset_engine(base_state.domain)
            p_zero = np.zeros(len(PHASES), dtype=float)
            for phase in fixed:
                p_zero[PHASES.index(phase)] = caps[phase]
            trial0 = trial_phase_state(base_state, p_zero, totals_access)
            try:
                result = chemistry.react_accessible(
                    trial0, inactive=tuple(fixed))
            except Exception as exc:
                chemistry.reset_engine(base_state.domain)
                raise RuntimeError(
                    "phase kinetics equilibrium failed; feasible="
                    f"{first_exc}; zero={exc}") from exc
        p_new = phase_vector(result)
        if not np.all(np.isfinite(p_new)) or np.any(p_new < -1e-12):
            raise RuntimeError(
                f"invalid constrained phase vector for {base_state.domain}: {p_new}")
        for phase in fixed:
            ip = PHASES.index(phase)
            if abs(float(p_new[ip]) - caps[phase]) > max(
                    1e-10, 1e-9 * max(1.0, caps[phase])):
                raise RuntimeError(
                    f"fixed phase {phase} changed in {base_state.domain}: "
                    f"{p_new[ip]} != {caps[phase]}")
        newly = [
            phase for phase in caps if phase not in fixed
            and float(p_new[PHASES.index(phase)])
            > caps[phase] + cap_tol(caps[phase])
        ]
        if newly:
            fixed.extend(phase for phase in PHASES if phase in newly)
            continue
        final_state = result
        final_p = p_new
        break
    b_new = np.asarray(final_state.amounts, dtype=float)
    total_out = b_new + final_p @ MATRIX
    active_total = totals[list(ACTIVE)]
    diff = total_out[list(ACTIVE)] - active_total
    allowed = 1e-6 * np.abs(active_total) + float(abs_floor_mol_per_kg)
    if not np.all(np.isfinite(diff)) or np.any(np.abs(diff) > allowed):
        raise RuntimeError(
            "phase kinetics equilibrium total mismatch "
            f"domain={base_state.domain} diff={dict(zip(ACTIVE_NAMES, diff))} "
            f"allowed={allowed}")
    info = emit(True, fixed, rounds, p_uncon, final_p)
    return final_state, info


class CoupledVessel(VesselModel):
    """One-vessel particle model with an implicit coupled Newton step."""

    def __init__(self, ledger, config: dict, chemistry: SavedStateChemistry, *,
                 tol: float = 1e-7, max_iter: int = 60, eps_rel: float = 1e-6,
                 verbose: bool = False,
                 feasibility_version: str = "legacy_total_only_v0",
                 negative_tolerance_mol: float = 1e-18,
                 interface_rtol: float = 1e-9,
                 interface_atol_mol: float = 1e-18,
                 audit_tolerance: float = 1e-9,
                 equilibrium_abs_floor_mol_per_kg: float = 0.0,
                 audit_floor_eps_factor: float | None = None,
                 interfacial_transfer_m_per_s: float | None = None):
        super().__init__(ledger, config, chemistry)
        if feasibility_version not in FEASIBILITY_VERSIONS:
            raise ValueError(f"unknown feasibility version: {feasibility_version}")
        if not (isfinite(negative_tolerance_mol) and negative_tolerance_mol >= 0.0):
            raise ValueError("negative tolerance must be finite and nonnegative")
        if not (isfinite(interface_rtol) and interface_rtol > 0.0
                and isfinite(interface_atol_mol) and interface_atol_mol >= 0.0):
            raise ValueError("invalid interface tolerance")
        if not (isfinite(audit_tolerance) and audit_tolerance > 0.0):
            raise ValueError("invalid audit tolerance")
        if not (isfinite(equilibrium_abs_floor_mol_per_kg)
                and equilibrium_abs_floor_mol_per_kg >= 0.0):
            raise ValueError("invalid equilibrium absolute floor")
        if audit_floor_eps_factor is not None and not (
                isfinite(audit_floor_eps_factor) and audit_floor_eps_factor >= 0.0):
            raise ValueError("invalid audit floor eps factor")
        if interfacial_transfer_m_per_s is not None and not (
                isfinite(interfacial_transfer_m_per_s)
                and interfacial_transfer_m_per_s >= 0.0):
            raise ValueError("invalid interfacial transfer coefficient")
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.eps_rel = float(eps_rel)
        self.verbose = bool(verbose)
        self.feasibility_version = feasibility_version
        self.negative_tolerance_mol = (
            0.0 if feasibility_version == "candidate_feasible_v3"
            else float(negative_tolerance_mol))
        self.interface_rtol = float(interface_rtol)
        self.interface_atol_mol = float(interface_atol_mol)
        self.audit_tolerance = float(audit_tolerance)
        self.equilibrium_abs_floor_mol_per_kg = float(
            equilibrium_abs_floor_mol_per_kg)
        self.audit_floor_eps_factor = (
            None if audit_floor_eps_factor is None
            else float(audit_floor_eps_factor))
        self.interfacial_transfer_m_per_s = (
            None if interfacial_transfer_m_per_s is None
            else float(interfacial_transfer_m_per_s))
        # Optional per-step reactivity cap: domain -> (stored_mol, allowed_mol).
        # A positive remainder is frozen from the equilibrium channel for this
        # step, kept in the raw assemblage and restored in the returned state.
        self.hem_step_caps: dict[str, tuple[float, float]] | None = None
        self.phase_kinetics_step_caps: dict[str, dict[str, float]] | None = None

    def step_phase_caps(self, dt: float) -> dict[str, tuple[float, float]] | None:
        """Hook for rate-limited scenarios; None keeps unlimited equilibrium."""
        return None

    def _configure_kernel(self, kernel, diffusion: float) -> None:
        kernel.set_diffusion(diffusion)
        if self.interfacial_transfer_m_per_s is not None:
            kernel.set_interfacial_transfer(self.interfacial_transfer_m_per_s)

    def equilibrate_total(self, base_state: ChemicalState, totals_kgw: np.ndarray):
        """Return equilibrium state, aqueous vector and phase vector at fixed totals."""
        totals_solve = np.asarray(totals_kgw, dtype=float)
        frozen_hem = 0.0
        cap = (None if self.hem_step_caps is None
               else self.hem_step_caps.get(base_state.domain))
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
                    floor = -1e-12 * max(1.0, abs(float(totals_kgw[idx])))
                    if totals_solve[idx] < floor:
                        raise RuntimeError(
                            "Hem step cap exceeds shell inventory: "
                            f"{base_state.domain} {element} {totals_solve[idx]}")
                    if totals_solve[idx] < 0.0:
                        totals_solve[idx] = 0.0
        ref_aq = np.zeros(len(ACTIVE), dtype=float)
        base_aq = np.asarray(base_state.amounts, dtype=float)
        for i, (element, idx) in enumerate(zip(ACTIVE_NAMES, ACTIVE)):
            total = max(float(totals_solve[idx]), 0.0)
            if element == "O":
                ref_aq[i] = min(float(base_aq[idx]), 0.5 * total) if total > 0 else 0.0
            else:
                ref_aq[i] = min(float(base_aq[idx]), max(1e-8, 1e-6 * total)) if total > 0 else 0.0
        trial, _, _ = feasible_phase_state(base_state, totals_solve, ref_aq)
        try:
            reacted = self.chemistry.react(trial)
        except Exception as first_exc:
            self.chemistry.reset_engine(base_state.domain)
            trial0 = zero_phase_state(base_state, totals_solve)
            try:
                reacted = self.chemistry.react(trial0)
            except Exception as exc:
                self.chemistry.reset_engine(base_state.domain)
                raise RuntimeError(
                    f"equilibrium map failed; feasible={first_exc}; zero={exc}"
                ) from exc
            if self.verbose:
                print(f"      equilibrium feasible seed failed, zero fallback used: {first_exc}")
        pk_caps = (None if self.phase_kinetics_step_caps is None
                   else self.phase_kinetics_step_caps.get(base_state.domain))
        if pk_caps:
            cb = getattr(self, "_record_phase_kinetics_eval", None)
            reacted, _ = enforce_phase_caps(
                self.chemistry, base_state, totals_solve, reacted, pk_caps,
                on_eval=cb,
                abs_floor_mol_per_kg=self.equilibrium_abs_floor_mol_per_kg)
        b_eq = np.asarray(reacted.amounts, dtype=float)
        p_eq = phase_vector(reacted)
        if frozen_hem > 0.0:
            p_eq = p_eq.copy()
            p_eq[PHASES.index("Hematite")] += frozen_hem
            reacted = trial_phase_state(reacted, p_eq, b_eq)
            reacted.diagnostics["phase_Hematite_mol_per_reference_kg"] = float(
                p_eq[PHASES.index("Hematite")])
        total_out = b_eq + p_eq @ MATRIX
        active_total = np.asarray(totals_kgw, dtype=float)[list(ACTIVE)]
        diff = total_out[list(ACTIVE)] - active_total
        errs = diff / np.maximum(np.abs(active_total), 1e-30)
        allowed = (1e-6 * np.abs(active_total)
                   + self.equilibrium_abs_floor_mol_per_kg)
        if (not np.all(np.isfinite(diff)) or np.any(np.abs(diff) > allowed)):
            raise RuntimeError(
                "equilibrium map total mismatch "
                f"rel={dict(zip(ACTIVE_NAMES, errs))} "
                f"abs_mol_per_kg={dict(zip(ACTIVE_NAMES, diff))} "
                f"floor_mol_per_kg={self.equilibrium_abs_floor_mol_per_kg}")
        return reacted, b_eq, p_eq

    def _transport_nonactive(self, dt: float):
        results_profiles = []
        old_bulk = np.asarray(self.bulk.amounts, dtype=float)
        sum_delta0 = np.zeros(N_CHANNELS)
        sum_slope = np.zeros(N_CHANNELS)
        probes = []
        diffusion = float(self.config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"])
        for item in self.classes:
            init = np.asarray([s.amounts for s in item["states"]], dtype=float)
            caps = np.asarray(item["capacities"], dtype=float)
            kernel = item["kernel"]
            self._configure_kernel(kernel, diffusion)

            def run(bath_value: float):
                bath = np.full(N_CHANNELS, float(bath_value))
                kernel.set_totals(init.tolist())
                kernel.clear_source_mol()
                kernel.set_boundary_fixed_bath(
                    bath.tolist(), self.bulk_water_kg, self.bulk_volume_m3)
                kernel.capture_initial_state()
                kernel.step(dt)
                return np.asarray(kernel.totals(), dtype=float)

            prof0 = run(0.0)
            prof1 = run(1.0)
            d0 = np.sum(caps[:, None] * (prof0 - init), axis=0)
            slope = np.sum(caps[:, None] * (prof1 - prof0), axis=0)
            sum_delta0 += item["count"] * d0
            sum_slope += item["count"] * slope
            probes.append((item, init, caps, prof0, prof1))
        denom = 1.0 + sum_slope / self.bulk_water_kg
        if not np.all(np.isfinite(denom)) or np.any(np.abs(denom) < 1e-12):
            raise StepRejected("singular shared-bulk response denominator")
        new_bulk = (old_bulk - sum_delta0 / self.bulk_water_kg) / denom
        if not np.all(np.isfinite(new_bulk)):
            raise StepRejected("nonfinite bulk concentration")
        for item, init, caps, prof0, prof1 in probes:
            prof = prof0 + new_bulk[None, :] * (prof1 - prof0)
            if not np.all(np.isfinite(prof)):
                raise StepRejected("nonfinite transported shell profile")
            results_profiles.append(prof)
        return new_bulk, results_profiles

    def _kernel_eval(self, dt: float, source_by_class, init_by_class, caps_by_class,
                     old_bulk, total_source_by_class):
        old_bulk = np.asarray(old_bulk, dtype=float)
        last_error = None
        diffusion = float(self.config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"])
        for level in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
            ref = np.maximum(old_bulk, level)
            dscale = ref.copy()
            try:
                sum_delta_ref_no_source = np.zeros(len(ACTIVE))
                sum_slope = np.zeros(len(ACTIVE))
                probes = []

                def run_bath(kernel, init, source, bath_vec):
                    self._configure_kernel(kernel, diffusion)
                    kernel.set_totals(init.tolist())
                    kernel.set_source_mol(source.tolist())
                    kernel.set_boundary_fixed_bath(
                        bath_vec.tolist(), self.bulk_water_kg, self.bulk_volume_m3)
                    kernel.capture_initial_state()
                    try:
                        kernel.step(dt)
                    finally:
                        kernel.clear_source_mol()
                    return np.asarray(kernel.totals(), dtype=float)

                for j, item in enumerate(self.classes):
                    init = init_by_class[j]
                    caps = caps_by_class[j]
                    kernel = item["kernel"]
                    source = np.zeros((init.shape[0], N_CHANNELS), dtype=float)
                    for k, idx in enumerate(ACTIVE):
                        source[:, idx] = source_by_class[j][:, k]

                    prof_ref = run_bath(kernel, init, source, ref)
                    prof_hi = run_bath(kernel, init, source, ref + dscale)
                    diff = (prof_hi - prof_ref) / dscale[None, :]
                    delta_ref = np.sum(caps[:, None] * (prof_ref - init), axis=0)
                    slope = np.sum(caps[:, None] * diff, axis=0)
                    delta_no_source = delta_ref[list(ACTIVE)] - total_source_by_class[j]
                    sum_delta_ref_no_source += item["count"] * delta_no_source
                    sum_slope += item["count"] * slope[list(ACTIVE)]
                    probes.append((prof_ref, diff, kernel, init, source))
                ref_active = ref[list(ACTIVE)]
                denom = self.bulk_water_kg + sum_slope
                if not np.all(np.isfinite(denom)) or np.any(np.abs(denom) < 1e-30):
                    raise StepRejected("singular active shared-bulk denominator")
                if self.feasibility_version in GLOBAL_BUDGET_VERSIONS:
                    # Same affine solution expressed as a correction to old_bulk.
                    # Subtracting a 1e-3 floor from ref_active cancels away trace
                    # bulk changes (e.g. Fe ~1e-10 mol/kg) to ~1e-9 relative error.
                    correction = (sum_slope * (ref_active - old_bulk[list(ACTIVE)])
                                  - sum_delta_ref_no_source) / denom
                    new_bulk_active = old_bulk[list(ACTIVE)] + correction
                else:
                    new_bulk_active = ref_active - (
                        self.bulk_water_kg * (ref_active - old_bulk[list(ACTIVE)])
                        + sum_delta_ref_no_source
                    ) / denom
                profiles_active = []
                final_bath = old_bulk.copy()
                final_bath[list(ACTIVE)] = new_bulk_active
                for prof_ref, diff, kernel, init, source in probes:
                    pa = (prof_ref[:, list(ACTIVE)]
                          + (new_bulk_active - ref_active)[None, :]
                          * diff[:, list(ACTIVE)])
                    if (self.feasibility_version in CANDIDATE_VERSIONS
                            and np.all(np.isfinite(final_bath))
                            and np.all(final_bath >= 0.0)):
                        # The affine probe locates the shared bath; re-solve each
                        # profile at that final bath to remove cancellation error
                        # in trace transported channels.
                        try:
                            direct = run_bath(kernel, init, source, final_bath)
                        except IcdrKernelError:
                            direct = None
                        if direct is not None:
                            pa = direct[:, list(ACTIVE)]
                    profiles_active.append(pa)
                return new_bulk_active, profiles_active
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"kernel evaluation failed at all bath levels: {last_error}") from last_error

    def _candidate_diagnostics(self, ev, x_values, init_by_class, caps_by_class,
                               old_bulk):
        active = list(ACTIVE)
        old_bulk = np.asarray(old_bulk, dtype=float)
        new_bulk_active = np.asarray(ev["new_bulk_active"], dtype=float)
        new_bulk = np.asarray(ev["new_bulk_nonactive"], dtype=float).copy()
        new_bulk[active] = new_bulk_active
        finite = bool(np.all(np.isfinite(new_bulk)))
        negative_violations = []
        max_negative_mol = 0.0
        negative_count = 0

        def check_nonnegative(label, values, capacity):
            nonlocal finite, max_negative_mol, negative_count
            vals = np.asarray(values, dtype=float)
            if not np.all(np.isfinite(vals)):
                finite = False
                return False
            ok = True
            for i, value in enumerate(vals):
                if value < 0.0:
                    negative_count += 1
                    amount = capacity * float(value)
                    max_negative_mol = max(max_negative_mol, -amount)
                    if -amount > self.negative_tolerance_mol:
                        ok = False
                        negative_violations.append({
                            "region": label, "channel": CHANNELS[i],
                            "value_per_kg_reference": float(value),
                            "amount_mol": float(amount),
                        })
            return ok

        nonnegative = check_nonnegative("bulk", new_bulk, self.bulk_water_kg)
        profiles_full = []
        for j, item in enumerate(self.classes):
            prof = np.asarray(ev["profiles_nonactive"][j], dtype=float).copy()
            prof[:, active] = np.asarray(ev["profiles_active"][j], dtype=float)
            profiles_full.append(prof)
            caps = np.asarray(caps_by_class[j], dtype=float)
            for k, cap in enumerate(caps):
                if not check_nonnegative(f"{item['name']}[{k}]", prof[k], cap):
                    nonnegative = False

        mismatch_by_element = {name: 0.0 for name in ACTIVE_NAMES}
        mismatch_worst = None
        mismatch_ok = finite
        predicted_drift_mol = np.zeros(len(ACTIVE), dtype=float)
        for j, item in enumerate(self.classes):
            caps = np.asarray(caps_by_class[j], dtype=float)
            profiles = np.asarray(ev["profiles_active"][j], dtype=float)
            equilibrium = np.asarray(ev["b_eq"][j], dtype=float)
            x_values_j = np.asarray(x_values[j], dtype=float)
            count = float(item["count"])
            for k, cap in enumerate(caps):
                cap = float(cap)
                for col, name in enumerate(ACTIVE_NAMES):
                    expected_mol = cap * max(float(x_values_j[k, col]), 0.0)
                    limit = self.control.local_limit_mol(expected_mol, cap)
                    transported = float(profiles[k, col])
                    eq_value = float(equilibrium[k, col])
                    mismatch_mol = cap * abs(transported - eq_value)
                    ok_value = isfinite(mismatch_mol) and isfinite(limit) and limit > 0
                    ratio = mismatch_mol / limit if ok_value else float("inf")
                    mismatch_by_element[name] = max(mismatch_by_element[name], ratio)
                    predicted_drift_mol[col] += count * mismatch_mol
                    if mismatch_worst is None or ratio > mismatch_worst["ratio_to_limit"]:
                        mismatch_worst = {
                            "class": item["name"], "shell": k, "channel": name,
                            "transported_per_kg_reference": transported,
                            "equilibrium_per_kg_reference": eq_value,
                            "mismatch_mol": mismatch_mol,
                            "expected_mol": expected_mol, "water_kg": cap,
                            "local_limit_mol": limit, "ratio_to_limit": ratio,
                        }
                    if not ok_value or ratio > 1.0:
                        mismatch_ok = False
        if mismatch_worst is None:
            mismatch_worst = {}

        before = self.bulk_water_kg * old_bulk[active].copy()
        after = self.bulk_water_kg * new_bulk_active.copy()
        source_total = np.zeros(len(active), dtype=float)
        for j, item in enumerate(self.classes):
            caps = np.asarray(caps_by_class[j], dtype=float)
            count = float(item["count"])
            init_active = np.asarray(init_by_class[j], dtype=float)[:, active]
            profiles_active = np.asarray(ev["profiles_active"][j], dtype=float)
            source_j = np.asarray(ev["source"][j], dtype=float)
            before += count * np.sum(caps[:, None] * init_active, axis=0)
            after += count * np.sum(caps[:, None] * profiles_active, axis=0)
            source_total += count * np.sum(source_j, axis=0)
        interface_residual = after - before - source_total
        interface_scale = np.maximum.reduce((
            np.abs(before), np.abs(after), np.abs(source_total),
            np.full(len(active), 1e-30)))
        interface_limit = self.interface_rtol * interface_scale + self.interface_atol_mol
        interface_rows = []
        interface_max_ratio = 0.0
        interface_ok = finite
        for e, name in enumerate(ACTIVE_NAMES):
            resid = float(interface_residual[e])
            limit = float(interface_limit[e])
            ok_value = isfinite(resid) and isfinite(limit) and limit > 0
            ratio = abs(resid) / limit if ok_value else float("inf")
            interface_max_ratio = max(interface_max_ratio, ratio)
            interface_rows.append({
                "element": name,
                "system_before_mol": float(before[e]),
                "system_after_transport_mol": float(after[e]),
                "source_mol": float(source_total[e]),
                "residual_mol": resid,
                "scale_mol": float(interface_scale[e]),
                "limit_mol": limit,
                "ratio_to_limit": ratio,
            })
            if not ok_value or abs(resid) > limit:
                interface_ok = False

        predicted_global_drift = {}
        predicted_global_max = 0.0
        global_budget_ok = finite
        if self.feasibility_version in GLOBAL_BUDGET_VERSIONS:
            global_limit = float(self.control.global_element_residual_max)
            for col, name in enumerate(ACTIVE_NAMES):
                inv = abs(float(self.initial_inventory[active[col]]))
                denom_inv = inv if inv > 0 else 1.0
                ratio = float(predicted_drift_mol[col]) / denom_inv
                predicted_global_drift[name] = ratio
                predicted_global_max = max(predicted_global_max, ratio)
                if (not isfinite(ratio)) or (not isfinite(global_limit)) or ratio > global_limit:
                    global_budget_ok = False
        else:
            global_limit = None

        diag = {
            "version": self.feasibility_version,
            "finite": finite,
            "nonnegative": bool(finite and nonnegative),
            "negative_count": negative_count,
            "max_negative_mol": max_negative_mol,
            "negative_tolerance_mol": self.negative_tolerance_mol,
            "negative_violations": negative_violations,
            "mismatch_ok": bool(mismatch_ok),
            "mismatch_max_ratio": float(max(mismatch_by_element.values())),
            "mismatch_by_element": {
                name: float(value) for name, value in mismatch_by_element.items()},
            "mismatch_worst": mismatch_worst,
            "local_error_budget": {
                "local_element_rtol": self.control.local_element_rtol,
                "local_water_mol_per_kg": self.control.local_water_mol_per_kg,
                "limit_formula": "local_element_rtol*max(x_active,0)*capacity + local_water_mol_per_kg*capacity",
            },
            "interface_ok": bool(interface_ok),
            "interface_max_ratio": float(interface_max_ratio),
            "interface_by_element": interface_rows,
            "interface_definition": "bulk_after-bulk_before+particle_storage_after_transport-source_total",
            "feasible": bool(finite and nonnegative and mismatch_ok and interface_ok),
        }
        if self.feasibility_version in GLOBAL_BUDGET_VERSIONS:
            diag.update({
                "global_budget_ok": bool(global_budget_ok),
                "global_budget_limit": global_limit,
                "global_budget_formula": (
                    "max over active elements of sum_j count_j*sum_k capacity_jk*"
                    "abs(profiles_active_jk-b_eq_jk) / max(abs(initial_inventory[element]),1)"),
                "predicted_global_relative_drift_by_element": predicted_global_drift,
                "predicted_global_relative_drift_max": float(predicted_global_max),
                "predicted_drift_mol_by_element": {
                    name: float(predicted_drift_mol[col])
                    for col, name in enumerate(ACTIVE_NAMES)},
                "feasible": bool(finite and nonnegative and mismatch_ok
                                 and interface_ok and global_budget_ok),
            })
        return diag

    def _candidate_summary(self, diag: dict, rnorm: float, total_converged: bool,
                           iteration: int, phase: str = "iterate",
                           alpha: float | None = None) -> dict:
        row = {
            "phase": phase,
            "iteration": iteration,
            "scaled_total_residual": rnorm,
            "total_converged": bool(total_converged),
            "candidate_feasible": bool(diag["feasible"]),
            "finite": bool(diag["finite"]),
            "nonnegative": bool(diag["nonnegative"]),
            "mismatch_max_ratio": diag["mismatch_max_ratio"],
            "interface_max_ratio": diag["interface_max_ratio"],
            "max_negative_mol": diag["max_negative_mol"],
            "negative_violation_count": len(diag["negative_violations"]),
        }
        if self.feasibility_version in GLOBAL_BUDGET_VERSIONS:
            row["global_budget_ok"] = bool(diag["global_budget_ok"])
            row["predicted_global_relative_drift_max"] = diag[
                "predicted_global_relative_drift_max"]
        if alpha is not None:
            row["alpha"] = alpha
        return row

    def _transport_inventory_from_amounts(self, bulk_vec, profiles_full,
                                          old_states_by_class) -> np.ndarray:
        inv = self.bulk_water_kg * np.asarray(bulk_vec, dtype=float)
        old_bulk_total = np.asarray(
            self._region_totals(self.bulk, self.bulk_water_kg), dtype=float)
        old_bulk_aqueous = (
            float(self.bulk_water_kg) * np.asarray(self.bulk.amounts, dtype=float))
        inv = inv + (old_bulk_total - old_bulk_aqueous)
        for j, item in enumerate(self.classes):
            caps = np.asarray(item["capacities"], dtype=float)
            count = float(item["count"])
            for k, (old_state, cap) in enumerate(zip(old_states_by_class[j], caps)):
                inv = inv + count * float(cap) * np.asarray(profiles_full[j][k], dtype=float)
                old_total = np.asarray(self._region_totals(old_state, float(cap)))
                old_aqueous = float(cap) * np.asarray(old_state.amounts, dtype=float)
                inv = inv + count * (old_total - old_aqueous)
            for shell_mol in item["inert_shell_mol"]:
                inv[CHANNELS.index("Fe")] += 2.0 * float(shell_mol)
                inv[CHANNELS.index("O")] += 3.0 * float(shell_mol)
        return inv

    def _solve(self, dt: float):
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

        def build_full_totals(j, x_active):
            full = np.zeros((init_by_class[j].shape[0], N_CHANNELS), dtype=float)
            full[:, NONACTIVE] = profiles_nonactive[j][:, NONACTIVE]
            full[:, list(ACTIVE)] = x_active
            return full

        def evaluate_all(x_values, eq_prev=None, only_shell=None):
            eq_states = [[None] * init_by_class[j].shape[0] for j in range(len(classes))]
            b_eq = [np.zeros((init_by_class[j].shape[0], len(ACTIVE))) for j in range(len(classes))]
            p_eq = [np.zeros((init_by_class[j].shape[0], len(PHASES))) for j in range(len(classes))]
            for j in range(len(classes)):
                totals = build_full_totals(j, x_values[j])
                for k in range(init_by_class[j].shape[0]):
                    if (only_shell is not None and eq_prev is not None
                            and only_shell != (j, k)):
                        eq_states[j][k] = eq_prev[0][j][k]
                        b_eq[j][k] = eq_prev[1][j][k]
                        p_eq[j][k] = eq_prev[2][j][k]
                        continue
                    state, be, pe = self.equilibrate_total(base_states[j][k], totals[k])
                    eq_states[j][k] = state
                    b_eq[j][k] = be[list(ACTIVE)]
                    p_eq[j][k] = pe
            source_by_class = []
            total_source_by_class = []
            for j in range(len(classes)):
                src = np.zeros((init_by_class[j].shape[0], len(ACTIVE)), dtype=float)
                for k in range(init_by_class[j].shape[0]):
                    delta = (p_old_by_class[j][k] - p_eq[j][k]) @ MATRIX[:, list(ACTIVE)]
                    src[k] = caps_by_class[j][k] * delta
                source_by_class.append(src)
                total_source_by_class.append(np.sum(src, axis=0))
            new_bulk_active, profiles_active = self._kernel_eval(
                dt, source_by_class, init_by_class, caps_by_class,
                old_bulk, total_source_by_class)
            residuals = [profiles_active[j] - b_eq[j] for j in range(len(classes))]
            return {
                "eq_states": eq_states, "b_eq": b_eq, "p_eq": p_eq,
                "source": source_by_class, "residual": residuals,
                "new_bulk_active": new_bulk_active,
                "profiles_active": profiles_active,
                "profiles_nonactive": profiles_nonactive,
                "new_bulk_nonactive": new_bulk_nonactive,
            }

        def flattened_residual(ev):
            return np.concatenate([
                (ev["residual"][j] / scales[j]).ravel() for j in range(len(classes))
            ])

        candidate_mode = self.feasibility_version in CANDIDATE_VERSIONS
        history = []
        trace = []
        last_diag = None
        for iteration in range(self.max_iter):
            ev = evaluate_all(x_list)
            res = flattened_residual(ev)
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
            ncols = res.size
            J = np.zeros((ncols, ncols), dtype=float)
            col = 0
            for j in range(len(classes)):
                n_shell = init_by_class[j].shape[0]
                for k in range(n_shell):
                    for e_i in range(len(ACTIVE)):
                        step = self.eps_rel * max(abs(x_list[j][k, e_i]), scales[j][k, e_i])
                        x_pert = [x.copy() for x in x_list]
                        x_pert[j][k, e_i] += step
                        ev_p = evaluate_all(
                            x_pert, eq_prev=(ev["eq_states"], ev["b_eq"], ev["p_eq"]),
                            only_shell=(j, k))
                        res_p = flattened_residual(ev_p)
                        J[:, col] = (res_p - res) / (step / scales[j][k, e_i])
                        col += 1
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
                    ev_new = evaluate_all(x_new)
                except Exception:
                    alpha *= 0.5
                    continue
                rn = float(np.max(np.abs(flattened_residual(ev_new))))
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
                # Intermediate Newton candidates may still violate a feasibility
                # condition; only finite decrease is required to continue, while
                # final acceptance requires full candidate feasibility above.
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

    def step(self, dt: float) -> dict:
        if not (isfinite(dt) and dt > 0):
            raise ValueError("dt must be finite and positive")
        saved = self.snapshot()
        try:
            self.hem_step_caps = self.step_phase_caps(dt)
            old_bulk = np.asarray(self.bulk.amounts, dtype=float)
            old_inventory = self.channel_inventory()
            old_states_by_class = [[s for s in item["states"]] for item in self.classes]
            init_by_class = [np.asarray([s.amounts for s in item["states"]], dtype=float)
                             for item in self.classes]
            p_old_by_class = [np.asarray([phase_vector(s) for s in item["states"]], dtype=float)
                              for item in self.classes]
            ev, iterations = self._solve(dt)
            candidate_mode = self.feasibility_version in CANDIDATE_VERSIONS
            candidate_diag = ev.get("candidate_feasibility") if candidate_mode else None
            new_bulk_active = np.asarray(ev["new_bulk_active"], dtype=float)
            new_bulk = np.asarray(ev["new_bulk_nonactive"], dtype=float).copy()
            new_bulk[list(ACTIVE)] = new_bulk_active
            if not np.all(np.isfinite(new_bulk)):
                raise StepRejected("nonfinite coupled bulk composition")
            raw_profiles_full = []
            for j, item in enumerate(self.classes):
                prof = np.asarray(ev["profiles_nonactive"][j], dtype=float).copy()
                prof[:, list(ACTIVE)] = ev["profiles_active"][j]
                if not np.all(np.isfinite(prof)):
                    raise StepRejected("nonfinite coupled shell profile")
                raw_profiles_full.append(prof)
            raw_bulk = new_bulk.copy()
            raw_profiles = [p.copy() for p in raw_profiles_full]
            if candidate_mode:
                for i in range(N_CHANNELS):
                    if raw_bulk[i] < 0.0:
                        amount = self.bulk_water_kg * float(raw_bulk[i])
                        if -amount > self.negative_tolerance_mol:
                            raise StepRejected(
                                f"candidate negative bulk channel {CHANNELS[i]}: "
                                f"{raw_bulk[i]} per kg reference ({amount} mol capacity)")
                for j, item in enumerate(self.classes):
                    caps = np.asarray(item["capacities"], dtype=float)
                    for k, cap in enumerate(caps):
                        for i in range(N_CHANNELS):
                            if raw_profiles[j][k, i] < 0.0:
                                amount = float(cap) * float(raw_profiles[j][k, i])
                                if -amount > self.negative_tolerance_mol:
                                    raise StepRejected(
                                        f"candidate negative shell channel {CHANNELS[i]} "
                                        f"({item['name']}[{k}]): {raw_profiles[j][k, i]} "
                                        f"per kg reference ({amount} mol capacity)")
                new_bulk = np.where(raw_bulk < 0.0, 0.0, raw_bulk)
                profiles_full = [np.where(prof < 0.0, 0.0, prof) for prof in raw_profiles]
            else:
                for i in range(N_CHANNELS):
                    if new_bulk[i] < 0:
                        tol = 1e-13 * max(1.0, abs(old_bulk[i]))
                        if new_bulk[i] < -tol:
                            raise StepRejected(f"negative bulk channel {CHANNELS[i]}: {new_bulk[i]}")
                        new_bulk[i] = 0.0
                profiles_full = []
                for j, item in enumerate(self.classes):
                    prof = raw_profiles[j].copy()
                    init = init_by_class[j]
                    for i in range(N_CHANNELS):
                        bad = prof[:, i] < -1e-13 * np.maximum(1.0, np.abs(init[:, i]))
                        if np.any(bad):
                            raise StepRejected(f"negative coupled shell channel {CHANNELS[i]}")
                    prof = np.where(prof < 0, 0.0, prof)
                    profiles_full.append(prof)
            inv_before = self._transport_inventory_from_amounts(
                raw_bulk, raw_profiles, old_states_by_class)
            inv_after = self._transport_inventory_from_amounts(
                new_bulk, profiles_full, old_states_by_class)
            correction_delta = inv_after - inv_before
            negative_correction = {
                "method": (
                    "strict_nonnegative_candidate_feasible_v3_no_clip"
                    if self.feasibility_version == "candidate_feasible_v3"
                    else ("explicit_tiny_negative_clip_after_candidate_feasibility"
                          if candidate_mode else "legacy_negative_clip")),
                "negative_tolerance_mol": (
                    self.negative_tolerance_mol if candidate_mode else None),
                "channels": list(CHANNELS),
                "inventory_before": inv_before.tolist(),
                "inventory_after": inv_after.tolist(),
                "inventory_delta": correction_delta.tolist(),
                "max_abs_delta_mol": float(np.max(np.abs(correction_delta))),
            }
            phi_effective = (float(self.ledger.population.porosity)
                             * float(self.chemical_water_kg) / float(self.ledger.row.water_kg))
            diffusion = float(self.config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"])
            audit_floor = None
            if self.audit_floor_eps_factor is not None:
                active_inventory = np.abs(np.asarray(
                    self.initial_inventory, dtype=float)[list(ACTIVE)])
                audit_floor = (
                    self.audit_floor_eps_factor * np.finfo(float).eps
                    * np.maximum(active_inventory, 1e-30)).tolist()
            audit = audit_coupled_transport(
                absolute_floor_mol=audit_floor,
                classes=[{
                    "name": item["name"], "count": item["count"],
                    "capacities": [float(c) for c in item["capacities"]],
                    "faces_m": [float(r) for r in item["geometry"].faces_m],
                } for item in self.classes],
                active_names=ACTIVE_NAMES, active_channels=ACTIVE,
                old_bulk_active=old_bulk[list(ACTIVE)],
                new_bulk_active=new_bulk[list(ACTIVE)],
                init_by_class=init_by_class,
                profiles_active_by_class=profiles_full,
                source_by_class=ev["source"],
                bulk_water_kg=self.bulk_water_kg,
                bulk_volume_m3=self.bulk_volume_m3,
                porosity=phi_effective, d_eff_m2_per_s=diffusion,
                dt_s=dt, tolerance=self.audit_tolerance, corruption_test=True,
                interfacial_transfer_m_per_s=self.interfacial_transfer_m_per_s)
            if candidate_mode and not audit["passed"]:
                raise StepRejected(
                    "independent transport audit failed: "
                    f"row={audit['per_row_max_relative']:.3e}, "
                    f"global={audit['global_max_scaled_residual']:.3e}, "
                    f"interface={audit['interface_max_scaled_residual']:.3e}")
            transported_bulk = self._state_copy(self.bulk)
            transported_bulk.amounts = new_bulk.tolist()
            shell_pre_states = []
            for j, item in enumerate(self.classes):
                states_j = []
                for k, old_state in enumerate(old_states_by_class[j]):
                    pre_state = self._state_copy(old_state)
                    pre_state.amounts = profiles_full[j][k].tolist()
                    states_j.append(pre_state)
                shell_pre_states.append(states_j)
            pre_totals = [self._region_totals(transported_bulk, self.bulk_water_kg)]
            region_labels = ["bulk"]
            water_kg_pre = [self.bulk_water_kg * max(float(transported_bulk.amounts[12]), 0.0)]
            water_pre_total = float(water_kg_pre[0])
            try:
                reacted_bulk = self.chemistry.react(transported_bulk)
            except Exception:
                self.chemistry.reset_engine(self.bulk.domain)
                raise
            bath_gold = getattr(self, "bath_gold", None)
            if s10bgr.is_rate_limited_bath_gold(bath_gold):
                reacted_bulk, _bath_gold_info = (
                    s10bgr.apply_rate_limited_bulk_gold(
                        self.chemistry,
                        transported=transported_bulk,
                        reacted=reacted_bulk,
                        water_kg=float(self.bulk_water_kg),
                        time_s=float(self.time_s), dt=float(dt),
                        config=bath_gold))
            post_totals = [self._region_totals(reacted_bulk, self.bulk_water_kg)]
            source_by_class = ev["source"]
            for j, item in enumerate(self.classes):
                caps = np.asarray(item["capacities"], dtype=float)
                for k, cap in enumerate(caps):
                    pre_state = shell_pre_states[j][k]
                    pre_state_total = np.asarray(
                        self._region_totals(pre_state, float(cap)), dtype=float)
                    source_full = np.zeros(N_CHANNELS, dtype=float)
                    source_full[list(ACTIVE)] = source_by_class[j][k]
                    expected = pre_state_total - source_full
                    pre_totals.append(expected.tolist())
                    region_labels.append(f"{item['name']}[{k}]")
                    water_kg_pre.append(cap * max(float(profiles_full[j][k][12]), 0.0))
                    water_pre_total += float(item["count"]) * float(cap) * max(
                        float(profiles_full[j][k][12]), 0.0)
                    post_state = ev["eq_states"][j][k]
                    post_totals.append(self._region_totals(post_state, cap))
            self.bulk = reacted_bulk
            for j, item in enumerate(self.classes):
                item["states"] = list(ev["eq_states"][j])
            inventory_now = self.channel_inventory()
            bulk_water_change = self.bulk_water_kg * (
                float(reacted_bulk.amounts[12]) - float(transported_bulk.amounts[12]))
            shell_water_change = 0.0
            for j, item in enumerate(self.classes):
                caps = np.asarray(item["capacities"], dtype=float)
                count = float(item["count"])
                for k, (cap, post_state) in enumerate(zip(caps, ev["eq_states"][j])):
                    shell_water_change += count * float(cap) * (
                        float(post_state.amounts[12]) - float(profiles_full[j][k][12]))
            water_change_step = bulk_water_change + shell_water_change
            water_post_state = water_pre_total + water_change_step
            water_state_vs_inventory = inventory_now[12] - water_post_state
            self.chemical_water_change_kg += water_change_step
            local_rows = self._local_rows(pre_totals, post_totals, water_kg_pre)
            h_o_rows = []
            h_o_max_abs = 0.0
            h_o_max_ratio = 0.0
            for label, pre, post, water_kg in zip(
                    region_labels, pre_totals, post_totals, water_kg_pre):
                for element in ("H", "O"):
                    cidx = CHANNELS.index(element)
                    residual = float(post[cidx] - pre[cidx])
                    expected = max(0.0, float(pre[cidx]))
                    limit = self.control.local_limit_mol(expected, water_kg)
                    ratio = abs(residual) / limit
                    h_o_max_abs = max(h_o_max_abs, abs(residual))
                    h_o_max_ratio = max(h_o_max_ratio, ratio)
                    h_o_rows.append({
                        "region": label, "element": element,
                        "residual_mol": residual, "expected_mol": expected,
                        "water_kg": float(water_kg), "local_limit_mol": limit,
                        "ratio_to_limit": ratio,
                    })
            h_o_ledger = {
                "rows": h_o_rows,
                "max_abs_mol": h_o_max_abs,
                "max_ratio_to_local_limit": h_o_max_ratio,
                "passed": bool(h_o_max_ratio <= 1.0),
                "definition": (
                    "post region total minus (old total + capacity*(transported aqueous - "
                    "initial aqueous) - active reaction source), using element totals "
                    "including solid stoichiometry for both H and O"),
            }
            drift = {}
            for e in ELEMENT_CHANNELS:
                i = CHANNELS.index(e)
                denom_e = abs(self.initial_inventory[i])
                drift[e] = abs(inventory_now[i] - self.initial_inventory[i]) / (
                    denom_e if denom_e > 0 else 1.0)
            global_drift = max(drift.values())
            water_defect = abs(inventory_now[12] - self.initial_water_kg
                               - self.chemical_water_change_kg)
            charge_defect = abs((inventory_now[10] - inventory_now[11])
                                - (self.initial_inventory[10] - self.initial_inventory[11]))
            bulk_change = self.bulk_water_kg * (new_bulk - old_bulk)
            total_particle_change = np.zeros(N_CHANNELS, dtype=float)
            class_changes = []
            scale_den = np.abs(bulk_change)
            for j, item in enumerate(self.classes):
                caps = np.asarray(item["capacities"], dtype=float)
                prof = profiles_full[j]
                init = init_by_class[j]
                source_conc = np.zeros_like(prof)
                source_conc[:, list(ACTIVE)] = source_by_class[j] / caps[:, None]
                net_delta = prof - init - source_conc
                change_per_particle = np.sum(caps[:, None] * net_delta, axis=0)
                change = item["count"] * change_per_particle
                class_changes.append(change)
                total_particle_change += change
                scale_den += item["count"] * np.sum(caps[:, None] * np.abs(net_delta), axis=0)
            total_transport_change = bulk_change + total_particle_change
            transport_floor = np.abs(np.asarray(self.initial_inventory, dtype=float))
            denom_transport = np.maximum(scale_den, transport_floor)
            transport_scaled_residual = float(np.max(
                np.abs(total_transport_change) / np.where(denom_transport > 0, denom_transport, 1.0)))
            screen = self.control.screen(
                global_drift=global_drift, water_defect_kg=water_defect,
                water_scale_kg=self.initial_water_kg,
                charge_defect_eq=charge_defect,
                charge_scale_eq=self.initial_charge_scale,
                local_rows=local_rows,
                scaled_transport=transport_scaled_residual,
            )
            failed = [k for k, v in screen.items() if v is False]
            candidate_failed = []
            if candidate_mode and not h_o_ledger["passed"]:
                candidate_failed.append("h_o_ledger")
            local_ratios = [abs(r) / self.control.local_limit_mol(exp, kg)
                            for r, exp, kg in local_rows]
            if failed or candidate_failed:
                detail = (f"transport={transport_scaled_residual}, global={global_drift}, "
                          f"local_max={max(local_ratios) if local_ratios else 0.0}, "
                          f"water={water_defect}, charge={charge_defect}, "
                          f"h_o={h_o_ledger['max_ratio_to_local_limit']}")
                raise StepRejected(
                    "exploration control failed: "
                    + ", ".join(failed + candidate_failed)
                    + " (" + detail + ")")
            self.time_s += dt
            self.accepted_steps += 1
            self.rejections_streak = 0
            self.cumulative_bulk_transport_mol = [
                a + b for a, b in zip(self.cumulative_bulk_transport_mol, bulk_change.tolist())]
            for j, change in enumerate(class_changes):
                self.cumulative_class_transport_mol[j] = [
                    a + b for a, b in zip(self.cumulative_class_transport_mol[j], change.tolist())]
            return {
                "accepted": True,
                "time_s": self.time_s,
                "dt_s": dt,
                "checks": screen,
                "coupled_iterations": iterations,
                "global_relative_drift": global_drift,
                "element_relative_drift": drift,
                "water_defect_kg": water_defect,
                "water_relative_defect": water_defect / self.initial_water_kg,
                "charge_defect_eq": charge_defect,
                "charge_scale_eq": self.initial_charge_scale,
                "transport_scaled_residual": transport_scaled_residual,
                "local_max_ratio": max(local_ratios) if local_ratios else 0.0,
                "local_row_count": len(local_rows),
                "bulk_transport_change_mol": bulk_change.tolist(),
                "class_transport_change_mol": [c.tolist() for c in class_changes],
                "chemical_water_change_step_kg": water_change_step,
                "cumulative_chemical_water_change_kg": self.chemical_water_change_kg,
                "total_transport_change_mol": total_transport_change.tolist(),
                "feasibility_version": self.feasibility_version,
                "candidate_feasibility": candidate_diag,
                "negative_correction": negative_correction,
                "transport_audit": audit,
                "reaction_water": {
                    "definition": (
                        "chemical water change from independently evaluated post-reaction "
                        "states minus pre-reaction transported states, per region"),
                    "pre_reaction_kg": float(water_pre_total),
                    "post_reaction_kg": float(water_post_state),
                    "bulk_reaction_change_kg": float(bulk_water_change),
                    "shell_reaction_change_kg": float(shell_water_change),
                    "reaction_change_kg": float(water_change_step),
                    "transport_change_before_reaction_kg": float(
                        water_pre_total - old_inventory[12]),
                    "state_vs_inventory_difference_kg": float(water_state_vs_inventory),
                    "cumulative_reaction_change_kg": float(
                        self.chemical_water_change_kg),
                },
                "h_o_ledger": h_o_ledger,
                "charge_check_applied": bool(self.initial_charge_scale > 0.0),
                "absolute_charge_defect_eq": float(charge_defect),
                "checks_empty": [k for k, v in screen.items() if v is None],
                "checks_applied": [k for k, v in screen.items() if v is not None],
                "checks_nonempty_all_passed": bool(
                    all(v is True for v in screen.values() if v is not None)
                    and any(v is not None for v in screen.values())),
                "empty_checks_counted_as_pass": False,
            }
        except Exception as exc:
            self.restore(saved)
            if isinstance(exc, StepRejected):
                raise
            raise StepRejected(f"coupled step failed: {exc}") from exc
        finally:
            self.hem_step_caps = None
