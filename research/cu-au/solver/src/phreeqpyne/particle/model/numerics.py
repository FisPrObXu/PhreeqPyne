"""Stage-10 numerics profile: single source of truth for N-class thresholds.

N-class = numerical precision / computational controls: solver tolerances,
iteration caps, finite-difference steps, time-step bisection depth,
candidate-feasibility / audit / closure gates, release and headspace
residual limits.  S-class scientific criteria (observed-vs-model error bands,
A/B ordering, pre-registered screening rules) are NOT defined here and were
not changed by this profile (see THRESHOLD_AUDIT_CN.md).

Profiles
--------
``legacy_v1``
    Values in force before 2026-12-19 (P1 / P2 Stage-A runs and the stage-10
    templates of that date).  Kept so an old run can be reproduced exactly.
``v2_relaxed``
    Default from 2026-12-19.  N-class thresholds loosened to engineering
    levels per explicit user authorization (2026-12-19) while leaving mass /
    charge conservation and the independent transport audit in force.

``v4_refdefault``
    2026-12-22 revision: pure numerical tolerances/limits at least as loose
    as the loosest verified reference defaults.

``v5_refbudget``
    2026-12-22 clarification: keep v4 acceptance/convergence tolerances, but
    restore reference-budget work caps (PHREEQC itmax=100, effective retry
    budget 14) and step/strategy controls so hard steps fail or shrink early.

``v6_stepcons``
    2026-12-23 revision: keep every v5 acceptance/convergence/work-budget
    value, but replace the cumulative global-element step-rejection gate
    (relative to declared initial inventory) with a single-solve / single-step
    conservation criterion.  Cumulative global element drift remains an audit
    and step-size monitoring quantity only; it is never a rejection gate.

Resolution (``effective_numerics``)
-----------------------------------
1. Start from the profile default (``v2_relaxed`` unless
   ``template["numerics"]["profile"]`` selects another profile).
2. Apply ``overrides`` (function argument, then
   ``template["numerics"]["overrides"]``), each key validated.
3. N-class values stored in a legacy template (``solver``, ``schedule``,
   ``moving_boundary``, ``release`` blocks, or scan-config top level) are
   NOT used for execution; they are reported under
   ``_provenance["superseded_template_values"]``.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from typing import Any

STAGE10_NUMERICS_VERSION = "stage10_numerics_v2_relaxed_2026-12-19"
V3_NUMERICS_VERSION = "stage10_numerics_v3_adaptive_2026-12-22e"
V4_NUMERICS_VERSION = "stage10_numerics_v4_refdefault_2026-12-22"
V5_NUMERICS_VERSION = "stage10_numerics_v5_refbudget_2026-12-22"
V6_NUMERICS_VERSION = "stage10_numerics_v6_stepcons_2026-12-23"
DEFAULT_PROFILE = "v2_relaxed"
ADVANCED_PROFILES = ("v3_adaptive", "v4_refdefault", "v5_refbudget", "v6_stepcons")


def is_advanced_profile(profile: str | None) -> bool:
    """True for the globalized-solver profiles (v3 and later revisions)."""
    return profile in ADVANCED_PROFILES

# ---------------------------------------------------------------------------
# legacy_v1: values in force before 2026-12-19
# ---------------------------------------------------------------------------
LEGACY_V1: dict[str, float | int] = {
    # stage-07 hybrid coupled solver (template "solver" block)
    "solver_tol": 1e-9,
    "solver_max_iter": 220,
    "solver_eps_rel": 1e-8,
    "solver_box_step": 0.5,
    "solver_warm_divisor": 2.0,
    "solver_warm_depth": 1,
    # time-step bisection on rejection (template "schedule")
    "max_substep_depth": 4,
    # CoupledVessel candidate-feasibility / audit gates
    "negative_tolerance_mol": 0.0,
    "interface_rtol": 1e-9,
    "interface_atol_mol": 1e-18,
    "audit_tolerance": 1e-9,
    "equilibrium_abs_floor_mol_per_kg": 1e-9,
    "audit_floor_eps_factor": 256.0,
    # Explore control (cases/cfas/experiment/explore_v1.json fields)
    "explore_solver_rtol": 2e-14,
    "explore_linear_iteration_cap": 1200,
    "explore_original_transport_scaled_residual_max": 1e-9,
    "explore_local_element_rtol": 1e-6,
    "explore_local_water_mol_per_kg": 1e-9,
    "explore_global_element_residual_max": 2e-8,
    "explore_cumulative_charge_rtol": 1e-8,
    "explore_storage_water_rtol": 2e-11,
    "explore_max_rejections": 10,
    "explore_reject_factor": 0.5,
    "explore_growth_factor": 2.0,
    # moving-boundary closure (template "moving_boundary" block)
    "closure_tol_per_particle": 1e-15,
    "cap_noise_rtol": 1e-13,
    # P4 TAA release (inputs/p4_*.json)
    "release_residual_tol_mol_batch": 1e-15,
    "layer2_max_release_fraction_increment": 0.05,
    # P4 headspace gas coupling (stage10_headspace.py)
    "headspace_closure_tol_per_particle": 1e-15,
    "headspace_gas_convergence_tolerance": 1e-14,
    "headspace_gas_iterations": 200,
    "headspace_seed_rtol": 1e-12,
    # P4 analysis consistency bound (scripts/13_p4_analyse.py)
    "p4_analysis_max_global_relative_drift": 1e-6,
}

# ---------------------------------------------------------------------------
# v2_relaxed: user-authorized N-class loosening, 2026-12-19
# (keys not listed keep the legacy_v1 value)
# ---------------------------------------------------------------------------
V2_OVERRIDES: dict[str, float | int] = {
    "solver_tol": 1e-7,
    "solver_max_iter": 400,
    "solver_eps_rel": 1e-6,
    "solver_warm_depth": 2,
    "max_substep_depth": 8,
    "negative_tolerance_mol": 1e-15,
    "interface_rtol": 1e-6,
    "interface_atol_mol": 1e-12,
    "audit_tolerance": 1e-6,
    "equilibrium_abs_floor_mol_per_kg": 1e-8,
    "explore_original_transport_scaled_residual_max": 1e-6,
    "explore_local_element_rtol": 1e-4,
    "explore_local_water_mol_per_kg": 1e-7,
    "explore_global_element_residual_max": 1e-6,
    "explore_cumulative_charge_rtol": 1e-6,
    "explore_storage_water_rtol": 1e-8,
    "closure_tol_per_particle": 1e-12,
    "cap_noise_rtol": 1e-11,
    "release_residual_tol_mol_batch": 1e-12,
    "layer2_max_release_fraction_increment": 0.10,
    "headspace_closure_tol_per_particle": 1e-12,
    "headspace_gas_convergence_tolerance": 1e-12,
    "headspace_seed_rtol": 1e-10,
}

V2_RELAXED: dict[str, float | int] = dict(LEGACY_V1)
V2_RELAXED.update(V2_OVERRIDES)

# ---------------------------------------------------------------------------
# v3_adaptive: pure numerical loosening + globalized solver/engine controls
# (2026-12-21).  Conservation gates (audit / closure / drift / interface /
# release / headspace) keep the v2_relaxed values.  S-class scientific
# criteria are not represented in this module and are unchanged.
# legacy_v1 and v2_relaxed dicts above are frozen byte-for-byte.
# ---------------------------------------------------------------------------
V3_ONLY_DEFAULTS: dict[str, float | int] = {  # frozen v3 values; v4 overrides below
    "engine_convergence_tolerance": 1e-8,
    "engine_iterations": 300,
    "solver_ls_max_tries": 30,
    "solver_nonmonotone_window": 5,
    "solver_nonmonotone_factor": 10.0,
    "solver_trust_scaled_step": 1.0,
    "solver_pt_lambda_initial": 1e-3,
    "solver_pt_lambda_min": 1e-9,
    "solver_pt_lambda_growth": 2.0,
    "solver_pt_lambda_decay": 2.0,
    "solver_pt_lambda_max": 1e6,
    "solver_pt_max_steps": 8,
    "solver_anderson_history": 10,
    "solver_anderson_ridge_rel": 1e-12,
    "solver_anderson_beta_max": 20.0,
    "solver_anderson_rnorm_limit": 5.0,
    "solver_anderson_stall_trim": 40,
    "solver_anderson_stall_limit": 120,
    "solver_anderson_damped_switch_limit": 20,
    "solver_dt_growth_factor": 2.0,
    "solver_dt_shrink_factor": 0.5,
    "solver_dt_growth_iter_threshold": 300,
    "solver_dt_reject_cooldown_steps": 2,
    "solver_dt_reject_ceiling_factor": 0.75,
    "solver_dt_max_s": 3600.0,
    "solver_anderson_reset_on_phase_change": 1,
    "solver_phase_change_reset_tol": 0.0,
    "solver_phase_change_reset_repeat_window": 100,
    "solver_warm_phase_seed": 1,
    "solver_warm_phase_track": 0,
    "solver_cumulative_guard_factor": 0.95,
}

V3_OVERRIDES: dict[str, float | int] = {
    "solver_tol": 1e-5,
    "solver_box_step": 0.8,
    # Strict non-negativity prevents the step from clipping a tiny negative
    # trace-element profile to zero before the independent relative row audit.
    "negative_tolerance_mol": 0.0,
}

V3_ADAPTIVE: dict[str, float | int] = dict(V2_RELAXED)
V3_ADAPTIVE.update(V3_OVERRIDES)
V3_ADAPTIVE.update(V3_ONLY_DEFAULTS)

# ---------------------------------------------------------------------------
# v4_refdefault: user instruction 2026-12-22 - every pure numerical
# tolerance/threshold/limit must be no stricter than the loosest verified
# reference software/default (PHREEQC 3.8.6 / PhreeqcRM KNOBS, GEMS3K 5.4.1
# BASE_PARAM).  v3_adaptive and earlier profiles stay frozen byte-for-byte;
# S-class scientific criteria are not represented here and are unchanged.
# ---------------------------------------------------------------------------
V4_OVERRIDES: dict[str, float | int] = {
    # iteration / attempt caps: GEMS IIM=7000, PHREEQC itmax=100, max_tries=1000
    "solver_max_iter": 7000,
    "max_substep_depth": 10,          # recursion depth only (2^10 >= max_tries)
    "solver_ls_max_tries": 1000,      # PHREEQC max_tries
    "solver_pt_max_steps": 1000,      # PHREEQC max_tries
    "explore_linear_iteration_cap": 7000,
    "explore_max_rejections": 1000,   # PHREEQC max_tries (also runner reject cap)
    "engine_iterations": 7000,        # GEMS IIM
    "headspace_gas_iterations": 7000, # GEMS IIM
    # step globalization: full unit step in both bounded-Newton box and trust
    # (no extra 0.8 fraction, no 1.0-norm clipping; bounded least squares and
    # Armijo backtracking are the only step controls, as in reference Newton)
    "solver_box_step": 1.0,
    "solver_trust_scaled_step": 0.0,
    # dt growth eligibility and post-rejection growth: no extra ceiling,
    # cooldown or sub-max_iter growth gate (threshold aligned to max_iter=7000)
    "solver_dt_growth_iter_threshold": 7000,
    "solver_dt_reject_ceiling_factor": 1.0,
    "solver_dt_reject_cooldown_steps": 0,
    # engine / algebraic / residual tolerances: loosest 1e-6 (GEMS OptimaTol,
    # GEMS DKIN, PHREEQC KNOBS can be driven to 1e-6)
    "engine_convergence_tolerance": 1e-6,
    "explore_solver_rtol": 1e-6,
    "equilibrium_abs_floor_mol_per_kg": 1e-6,
    "explore_local_water_mol_per_kg": 1e-6,
    "explore_storage_water_rtol": 1e-6,
    "cap_noise_rtol": 1e-6,
    "headspace_gas_convergence_tolerance": 1e-6,
    "headspace_seed_rtol": 1e-6,
    # trace/negative cutoff: GEMS DS/PhMin default 1e-20 (v3 used exact 0.0)
    "negative_tolerance_mol": 1e-20,
    # release residual: 1e-9 mol/batch is ~8.5e-7 relative on the 1.17e-3 mol
    # batch (loosest GEMS DHB 1e-9 / dimensionless 1e-6 scale)
    "release_residual_tol_mol_batch": 1e-9,
    # layer-2 release split: 1.0 = no forced sub-splitting (reference has no cap)
    "layer2_max_release_fraction_increment": 1.0,
    # dt accuracy cap: equal to the declared daily schedule step (no extra cap)
    "solver_dt_max_s": 86400.0,
    # cumulative drift guard: exactly the unchanged 1e-6 conservation limit
    "solver_cumulative_guard_factor": 1.0,
}

V4_REFDEFAULT: dict[str, float | int] = dict(V3_ADAPTIVE)
V4_REFDEFAULT.update(V4_OVERRIDES)

# ---------------------------------------------------------------------------
# v5_refbudget: user clarification 2026-12-22 - keep v4 acceptance /
# convergence tolerances (do not tighten them again), but do not spend the
# v4 loosest-reference work budgets (7000 iterations / 1000 tries) on hard
# steps.  Work budgets return to documented reference defaults (PHREEQC
# itmax=100; effective retry budget min(max_tries,max_try)=14 in kinetics.cpp)
# or the previously validated adaptive values where no direct reference
# exists; hard steps fail or shrink early instead of running for hours.
# v4_refdefault and earlier dicts stay frozen byte-for-byte; S-class
# scientific criteria are not represented here and are unchanged.
# ---------------------------------------------------------------------------
V5_OVERRIDES: dict[str, float | int] = {
    # work-budget class: bounded effort before shrink/failure
    "solver_max_iter": 100,            # PHREEQC itmax default 100
    "solver_ls_max_tries": 30,         # validated adaptive cap (30 halvings)
    "solver_pt_max_steps": 8,          # validated adaptive LM trial cap
    "max_substep_depth": 8,            # validated adaptive recursion depth
    "explore_linear_iteration_cap": 100,  # PHREEQC itmax default (inert in Stage A)
    "explore_max_rejections": 14,      # PHREEQC kinetics effective min(max_tries,14)
    "engine_iterations": 100,          # PHREEQC KNOBS default itmax
    "headspace_gas_iterations": 100,   # PHREEQC KNOBS default itmax
    # step / strategy controls: avoid obviously hard huge steps and rebound
    # after a rejected dt; these are algorithm controls, not accept tolerances
    "solver_dt_growth_iter_threshold": 100,  # aligned to new max_iter cap
    "solver_dt_max_s": 3600.0,         # v3 accuracy/step cap; avoids giant hard steps
    "solver_dt_reject_ceiling_factor": 0.75,
    "solver_dt_reject_cooldown_steps": 2,
    # make Anderson->Newton switch reachable within the 100-iteration budget
    "solver_anderson_stall_trim": 20,
    "solver_anderson_stall_limit": 60,
}

V5_REFBUDGET: dict[str, float | int] = dict(V4_REFDEFAULT)
V5_REFBUDGET.update(V5_OVERRIDES)

# ---------------------------------------------------------------------------
# v6_stepcons: user instruction 2026-12-23 - replace the cumulative
# initial-inventory "global_elements" hard rejection gate (1e-6) with a
# single-solve / single-step conservation criterion, and demote cumulative
# global-domain element conservation to audit / step-size control only.
# All v5 acceptance/convergence tolerances and work budgets stay byte-for-byte
# unchanged; v5_refbudget and earlier dicts stay frozen.
# ---------------------------------------------------------------------------
V6_ONLY_DEFAULTS: dict[str, float | int] = {
    # Single-equilibrium-solve residual aggregated over the whole vessel:
    # bulk (weight 1) plus each class's count-weighted shells.  Pass iff
    # |R_e| <= rtol * |B_e| + atol for all 12 element channels, where R_e is
    # the one-step post-minus-pre residual and B_e is the pre-solve vessel
    # inventory baseline including inert Fe/O.  1e-6 relative matches the
    # PHREEQC KNOBS convergence tolerance and the coupled-interface scale; the
    # 1e-16 mol/vessel absolute floor (== ~2.2e-20 mol/particle for the 4539
    # particle p3fast case) is inside the 1e-16..1e-20 reference range, above
    # double round-off for unit-scale inventories and below meaningful trace
    # inventories.  Real-engine diagnostic: worst single-solve vessel residual
    # ratio ~3.1e-3 (Fe), zero-baseline P residual exactly 0.
    "step_conservation_rtol": 1e-6,
    "step_conservation_atol_mol": 1e-16,
}

V6_REFBUDGET: dict[str, float | int] = dict(V5_REFBUDGET)
V6_REFBUDGET.update(V6_ONLY_DEFAULTS)

PROFILES: dict[str, dict[str, float | int]] = {
    "legacy_v1": LEGACY_V1,
    "v2_relaxed": V2_RELAXED,
    "v3_adaptive": V3_ADAPTIVE,
    "v4_refdefault": V4_REFDEFAULT,
    "v5_refbudget": V5_REFBUDGET,
    "v6_stepcons": V6_REFBUDGET,
}

KNOWN_KEYS = (frozenset(LEGACY_V1) | frozenset(V3_ONLY_DEFAULTS)
              | frozenset(V6_ONLY_DEFAULTS))

# one-line reasons for the keys that changed in v2 (full table:
# THRESHOLD_AUDIT_CN.md)
CHANGE_NOTES: dict[str, str] = {
    "solver_tol": (
        "relative coupled-Newton residual tolerance; 1e-9 sat at the non-smooth "
        "active-set / FD-Jacobian noise floor and stalled strict line searches; "
        "v2 used 1e-7 and v3 uses 1e-5 (still 1000x above the 1e-8 PHREEQC "
        "engine default, 10x below the 1e-4 local interface gate); the "
        "cumulative conservation guard independently enforces <=9.5e-7 global "
        "drift before any candidate is committed"),
    "solver_max_iter": "pure Newton iteration cap; 400 avoids premature 'did not converge' rejects",
    "solver_eps_rel": (
        "forward-difference Jacobian step, 1e-6 stays far above roundoff "
        "(1e-16/1e-6 = 1e-10) and reduces noisy Jacobians"),
    "solver_warm_depth": "allow two warm-start subdivision levels (dt/2, dt/4) before 'exhausted'",
    "max_substep_depth": (
        "harness bisection depth on rejection (dt/2^depth); 8 lets a hard day "
        "subdivide to dt/256 instead of aborting the trajectory"),
    "negative_tolerance_mol": (
        "v2 absorbed <=1e-15 mol profile roundoff; v3 overrides this to 0.0 "
        "because a clipped trace-element profile breaks the independent "
        "relative row audit (B day-9 row residual 0.46 with 1e-15)"),
    "interface_rtol": "bulk<->shell interface closure check relative tolerance (observed ratio <= 3.4e-7)",
    "interface_atol_mol": "interface closure absolute floor in system mol (1e-12 mol/batch = 2e-16 mol/particle)",
    "audit_tolerance": "independent transport-audit relative tolerance (observed residual <= 6e-11)",
    "equilibrium_abs_floor_mol_per_kg": (
        "equilibrium-map total mismatch absolute floor in mol/kgw; still 1e-8, "
        "about 1e-14 mol per particle"),
    "explore_original_transport_scaled_residual_max": (
        "post-step transport scaled-residual screen (observed 2e-16)"),
    "explore_local_element_rtol": (
        "local (per-shell) element closure relative tolerance used both by the "
        "candidate feasibility gate (mismatch_ok) and the post-step h_o ledger; "
        "1e-6 rejected candidates with mismatch ratio 2.6-31 that a converged "
        "Newton would have accepted"),
    "explore_local_water_mol_per_kg": "local absolute floor term (mol per kg water)",
    "explore_global_element_residual_max": (
        "v6 audit reference only: cumulative drift vs initial inventory "
        "(denominator max(|init|,1) mol) is reported for post-hoc inspection "
        "and step-size monitoring; v6 no longer rejects steps on this basis"),
    "explore_cumulative_charge_rtol": (
        "charge drift relative tolerance (inert in stage-10 runs because the "
        "initial net charge scale is 0)"),
    "explore_storage_water_rtol": "water defect relative to initial water (observed <= 8.4e-18 kg)",
    "closure_tol_per_particle": (
        "per-particle conservation gate (step + morph closure; morph gate is a "
        "hard StepRejected); observed residuals <= 1e-17, 1e-12 still 3.6e-5 of "
        "per-particle Fe"),
    "cap_noise_rtol": "shell capacity update noise threshold (relative)",
    "release_residual_tol_mol_batch": (
        "TAA release injection residual gate over the 14 non-water channels "
        "per batch; 1e-15 was at the H-channel double-precision rounding floor"),
    "layer2_max_release_fraction_increment": (
        "layer-2 split: max TAA fraction released per substep (K = ceil(df/0.10))"),
    "headspace_closure_tol_per_particle": (
        "headspace gas projection closure gate per particle (hard StepRejected)"),
    "headspace_gas_convergence_tolerance": (
        "IPhreeqc GAS_PHASE KNOBS -convergence_tolerance for the headspace "
        "coupler (1e-12 is still 4 orders stricter than the PHREEQC default 1e-8)"),
    "headspace_seed_rtol": (
        "fixed-point initial H2S(g) pressure seeding relative tolerance; the "
        "projection closure gate remains authoritative"),
    "engine_convergence_tolerance": (
        "v3 PHREEQC/PhreeqcRM KNOBS -convergence_tolerance; 1e-8 is the "
        "official default and leaves the engine solve well below the 1e-6 "
        "coupled residual target"),
    "engine_iterations": (
        "v3 engine KNOBS -iterations; 300 is above the default 100 for "
        "larger equilibrium batches at 240 C without changing chemistry"),
    "solver_ls_max_tries": (
        "v3 Armijo backtracking cap for Newton/LM directions (30 halvings "
        "reach alpha~1e-9)"),
    "solver_nonmonotone_window": (
        "v3 non-monotone line-search memory (5 iterates) so non-smooth "
        "phase-boundary steps are not rejected by a single residual increase"),
    "solver_nonmonotone_factor": (
        "v3 non-monotone residual increase factor allowed within the window"),
    "solver_trust_scaled_step": (
        "v3 trust-region cap on scaled Newton/LM step norm (1.0); Anderson "
        "steps are intentionally uncapped because large extrapolations are "
        "needed to cross phase-assemblage changes on cheap fixed-point steps"),
    "solver_anderson_rnorm_limit": (
        "v3 starts in bounded Newton/LM when the initial scaled residual "
        "exceeds 5.0 (strongly nonlinear start); starts <=5.0 use cheap "
        "Anderson fixed-point acceleration first and switch to Newton/LM only "
        "after 20 consecutive positivity-backtrack steps without halving, "
        "120 non-improving steps, or a positivity-damped stall; extrapolation "
        "overshoot on strictly bound-active (x=0) trace entries is projected "
        "to zero instead of counting as damping"),
    "solver_pt_lambda_initial": (
        "v3 pseudo-transient/Levenberg-Marquardt initial damping"),
    "solver_pt_lambda_min": "v3 LM damping lower bound",
    "solver_pt_lambda_growth": "v3 LM damping growth factor on rejected trials",
    "solver_pt_lambda_decay": "v3 LM damping decay factor on high-rho accepts",
    "solver_pt_lambda_max": "v3 LM damping upper bound",
    "solver_pt_max_steps": "v3 LM trial cap per Newton iteration",
    "solver_anderson_history": (
        "v3 Anderson fixed-point acceleration history length (10 iterates)"),
    "solver_anderson_ridge_rel": (
        "v3 relative Tikhonov ridge for the Anderson least-squares system"),
    "solver_anderson_beta_max": (
        "v3 cap on Anderson extrapolation coefficients (20) to bound "
        "extrapolation across non-smooth phase-set changes"),
    "solver_anderson_stall_trim": (
        "v3 trim Anderson history to the last two iterates after 40 "
        "non-improving steps"),
    "solver_anderson_stall_limit": (
        "v3 switch from Anderson to Jacobian Newton/LM after 120 "
        "non-improving steps (stays in Newton/LM for the rest of the solve)"),
    "solver_anderson_damped_switch_limit": (
        "v3 switch from Anderson to Jacobian Newton/LM after 20 consecutive "
        "positivity-backtrack Anderson steps without halving rnorm; bound-"
        "active projection at strictly zero trace entries is not counted as "
        "damping, while genuine backtracking indicates the fixed-point step "
        "is unproductive on active-set boundaries"),
    "solver_dt_growth_factor": "v3 dt controller maximum growth factor",
    "solver_dt_shrink_factor": "v3 dt controller shrink factor after rejection",
    "solver_dt_growth_iter_threshold": (
        "v3 proportional dt-controller iteration target (300): accepted steps "
        "far below the target grow toward 2x, steps near the target hold; "
        "a low threshold such as 60 locked hard day-0 stretches at bisected "
        "dt because Anderson/Newton took 70-220 iterations"),
    "solver_dt_reject_cooldown_steps": (
        "v3 dt controller rejection memory: number of subsequent accepted "
        "steps during which the proposed dt is capped by the last rejected "
        "step-size ceiling"),
    "solver_dt_reject_ceiling_factor": (
        "v3 dt controller rejection-memory ceiling as a fraction of the last "
        "rejected dt (0.75), preventing immediate retry of the failed step"),
    "solver_dt_max_s": (
        "v3 pure-numerical accuracy cap on the dt-controller maximum step "
        "(3600 s); without an accuracy cap the proportional controller grew "
        "steps to 35k-39k s at 240 C and produced conserved but time-"
        "discretization-biased trajectories (A day-4 hematite 9.55 wt% vs "
        "72.8 +/- 5 obs), so every v3 step is limited to <= 3600 s"),
    "solver_anderson_reset_on_phase_change": (
        "v3 reset Anderson history when the active phase set changes so an "
        "extrapolation built on an obsolete phase assemblage is not reused"),
    "solver_phase_change_reset_tol": (
        "v3 minimum scaled phase-impact for a phase-set change to trigger the "
        "Anderson reset (0 resets on any phase-set change)"),
    "solver_phase_change_reset_repeat_window": (
        "v3 window of recent phase-set keys used to suppress repeated resets "
        "when the solver revisits the same phase assemblage"),
    "solver_warm_phase_seed": (
        "v3 seed each equilibrium-map evaluation with the previous phase "
        "vector so PHREEQC/PhreeqcRM starts from the known active assemblage"),
    "solver_warm_phase_track": (
        "v3 update the warm phase seed after every evaluation (0 keeps the "
        "accepted step's phase vector as the seed, avoiding phase chasing)"),
    "solver_cumulative_guard_factor": (
        "v6 audit-only reference multiplier on the demoted cumulative global "
        "element drift measure; projected drift is still recorded for audit "
        "but never participates in candidate feasibility or step rejection"),
    "step_conservation_rtol": (
        "v6 single-solve / single-step vessel element conservation relative "
        "tolerance: |R_e| <= rtol*|B_e| + atol, where R_e is the bulk + "
        "count-weighted-shell post-minus-pre residual and B_e the pre-solve "
        "vessel inventory baseline (including inert Fe/O); matches PHREEQC "
        "KNOBS / acceptance 1e-6 scale"),
    "step_conservation_atol_mol": (
        "v6 single-solve absolute floor in mol per element per vessel step; "
        "1e-16 mol/vessel lies within the reference 1e-16..1e-20 range and is "
        "above the observed finite-precision fresh-water round-off"),
}

_INT_KEYS = frozenset({
    "solver_max_iter", "solver_warm_depth", "max_substep_depth",
    "explore_linear_iteration_cap", "explore_max_rejections",
    "headspace_gas_iterations", "engine_iterations", "solver_ls_max_tries",
    "solver_nonmonotone_window", "solver_pt_max_steps",
    "solver_anderson_history", "solver_anderson_stall_trim",
    "solver_anderson_stall_limit", "solver_anderson_damped_switch_limit",
    "solver_dt_growth_iter_threshold", "solver_dt_reject_cooldown_steps",
    "solver_anderson_reset_on_phase_change",
    "solver_phase_change_reset_repeat_window",
    "solver_warm_phase_seed", "solver_warm_phase_track",
})
_ZERO_OK = frozenset({"negative_tolerance_mol", "max_substep_depth",
                      "solver_anderson_rnorm_limit",
                      "solver_trust_scaled_step",
                      "solver_dt_reject_cooldown_steps",
                      "solver_phase_change_reset_tol",
                      "solver_phase_change_reset_repeat_window",
                      "solver_cumulative_guard_factor",
                      "step_conservation_atol_mol",
                      "solver_anderson_reset_on_phase_change",
                      "solver_warm_phase_seed", "solver_warm_phase_track"})
_BOOL_INT_KEYS = frozenset({
    "solver_anderson_reset_on_phase_change", "solver_warm_phase_seed",
    "solver_warm_phase_track"})

SOLVER_FIELD_MAP: dict[str, str] = {
    "tol": "solver_tol",
    "max_iter": "solver_max_iter",
    "eps_rel": "solver_eps_rel",
    "box_step": "solver_box_step",
    "warm_divisor": "solver_warm_divisor",
    "warm_depth": "solver_warm_depth",
}

EXPLORE_FIELD_MAP: dict[str, str] = {
    "solver_rtol": "explore_solver_rtol",
    "linear_iteration_cap": "explore_linear_iteration_cap",
    "original_transport_scaled_residual_max": "explore_original_transport_scaled_residual_max",
    "local_element_rtol": "explore_local_element_rtol",
    "local_water_mol_per_kg": "explore_local_water_mol_per_kg",
    "global_element_residual_max": "explore_global_element_residual_max",
    "cumulative_charge_rtol": "explore_cumulative_charge_rtol",
    "storage_water_rtol": "explore_storage_water_rtol",
    "max_rejections": "explore_max_rejections",
    "reject_factor": "explore_reject_factor",
    "growth_factor": "explore_growth_factor",
}


def validate_value(key: str, value: Any) -> float | int:
    """Validate one N-class key and return it normalised (int keys as int)."""
    if key not in KNOWN_KEYS:
        raise ValueError(f"unknown stage-10 numerics key: {key!r}")
    if isinstance(value, bool):
        raise ValueError(f"numerics {key}: bool is not a valid value")
    if key in _INT_KEYS:
        if isinstance(value, int):
            iv = value
        elif isinstance(value, float) and value.is_integer():
            iv = int(value)
        else:
            raise ValueError(f"numerics {key}: integer required, got {value!r}")
        floor = 0 if key in _ZERO_OK else 1
        if iv < floor:
            raise ValueError(f"numerics {key}: value {iv} < {floor}")
        if key in _BOOL_INT_KEYS and iv not in (0, 1):
            raise ValueError(f"numerics {key}: 0 or 1 required, got {iv}")
        return iv
    if not isinstance(value, (int, float)):
        raise ValueError(f"numerics {key}: number required, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"numerics {key}: non-finite value {value!r}")
    if key in _ZERO_OK:
        if fv < 0.0:
            raise ValueError(f"numerics {key}: negative value {fv}")
    elif fv <= 0.0:
        raise ValueError(f"numerics {key}: value must be > 0, got {fv}")
    if key == "solver_cumulative_guard_factor" and fv > 1.0:
        raise ValueError(f"numerics {key}: value must be <= 1, got {fv}")
    return fv


def legacy_values_from_template(template: dict[str, Any] | None) -> dict[str, float | int]:
    """N-class values present in a template or scan config (flat-key names)."""
    if not isinstance(template, dict):
        return {}
    out: dict[str, float | int] = {}
    sol = template.get("solver")
    if isinstance(sol, dict):
        for field, key in SOLVER_FIELD_MAP.items():
            if field in sol:
                out[key] = sol[field]
    sched = template.get("schedule")
    if isinstance(sched, dict) and "max_substep_depth" in sched:
        out["max_substep_depth"] = sched["max_substep_depth"]
    mb = template.get("moving_boundary")
    if isinstance(mb, dict):
        for key in ("closure_tol_per_particle", "cap_noise_rtol"):
            if key in mb:
                out[key] = mb[key]
    rel = template.get("release")
    if isinstance(rel, dict):
        if "release_residual_tol_mol_batch" in rel:
            out["release_residual_tol_mol_batch"] = rel["release_residual_tol_mol_batch"]
        if "max_release_fraction_increment" in rel:
            out["layer2_max_release_fraction_increment"] = rel["max_release_fraction_increment"]
    for key in ("closure_tol_per_particle", "release_residual_tol_mol_batch",
                "layer2_max_release_fraction_increment"):
        if key in template and key not in out:
            out[key] = template[key]
    return out


def effective_numerics(
    template: dict[str, Any] | None = None,
    *,
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the effective N-class numerics dict (flat keys + ``_provenance``)."""
    declared: dict[str, Any] | None = None
    if isinstance(template, dict) and isinstance(template.get("numerics"), dict):
        declared = template["numerics"]
    prof = profile
    if prof is None and declared is not None and declared.get("profile") is not None:
        prof = str(declared["profile"])
    if prof is None:
        prof = DEFAULT_PROFILE
    if prof not in PROFILES:
        raise ValueError(
            f"unknown stage-10 numerics profile {prof!r}; known: {sorted(PROFILES)}")
    eff: dict[str, Any] = dict(PROFILES[prof])
    merged: dict[str, Any] = {}
    if declared is not None and isinstance(declared.get("overrides"), dict):
        merged.update(declared["overrides"])
    if overrides:
        if not isinstance(overrides, dict):
            raise ValueError("numerics overrides must be a dict")
        merged.update(overrides)
    applied: dict[str, Any] = {}
    for key, value in merged.items():
        validated = validate_value(key, value)
        eff[key] = validated
        applied[key] = validated
    legacy = legacy_values_from_template(template)
    superseded = {
        key: {"template": value, "effective": eff[key]}
        for key, value in legacy.items()
        if key in eff and _differs(value, eff[key])
    }
    eff["_provenance"] = {
        "module": "stage10_numerics",
        "version": (V6_NUMERICS_VERSION if prof == "v6_stepcons"
                    else (V5_NUMERICS_VERSION if prof == "v5_refbudget"
                          else (V4_NUMERICS_VERSION if prof == "v4_refdefault"
                                else (V3_NUMERICS_VERSION if prof == "v3_adaptive"
                                      else STAGE10_NUMERICS_VERSION)))),
        "profile": prof,
        "overrides": applied,
        "declared_numerics_block": copy.deepcopy(declared),
        "template_legacy_values": legacy,
        "superseded_template_values": superseded,
        "note": ("N-class numerical controls only; S-class scientific criteria "
                 "are not defined by this profile and were not changed"),
    }
    return eff


def _differs(a: Any, b: Any) -> bool:
    try:
        return float(a) != float(b)
    except (TypeError, ValueError):
        return True


def solver_block(numerics: dict[str, Any],
                 template_solver: dict[str, Any] | None = None) -> dict[str, Any]:
    """Template ``solver`` block with the effective N values overlaid."""
    out = dict(template_solver or {})
    for field, key in SOLVER_FIELD_MAP.items():
        out[field] = numerics[key]
    return out


def explore_kwargs(numerics: dict[str, Any]) -> dict[str, Any]:
    """Keyword arguments for ``phreeqpyne.particle.exploration.Explore``."""
    return {field: numerics[key] for field, key in EXPLORE_FIELD_MAP.items()}


def engine_knobs(numerics: dict[str, Any]) -> dict[str, Any] | None:
    """Optional PHREEQC KNOBS override for v3 profiles (None on legacy/v2)."""
    if "engine_convergence_tolerance" not in numerics:
        return None
    return {
        "convergence_tolerance": float(numerics["engine_convergence_tolerance"]),
        "iterations": int(numerics["engine_iterations"]),
    }


def v3_solver_settings(numerics: dict[str, Any]) -> dict[str, Any]:
    """Algorithm-only controls for the v3 solver/runner (no-op on legacy/v2)."""
    if "solver_nonmonotone_window" not in numerics:
        return {
            "enabled": False,
            "ls_max_tries": 30,
            "nonmonotone_window": 5,
            "nonmonotone_factor": 10.0,
            "trust_scaled_step": 1.0,
            "pt_lambda_initial": 0.0,
            "pt_lambda_min": 1e-9,
            "pt_lambda_growth": 2.0,
            "pt_lambda_decay": 2.0,
            "pt_lambda_max": 1e6,
            "pt_max_steps": 0,
            "anderson_enabled": False,
            "anderson_history": 0,
            "anderson_ridge_rel": 0.0,
            "anderson_beta_max": 1.0,
            "anderson_rnorm_limit": 0.0,
            "anderson_stall_trim": 0,
            "anderson_stall_limit": 0,
            "anderson_damped_switch_limit": 0,
            "dt_growth_factor": 1.0,
            "dt_shrink_factor": 0.5,
            "dt_growth_iter_threshold": 0,
            "dt_reject_cooldown_steps": 0,
            "dt_reject_ceiling_factor": 0.75,
            "dt_max_s": 0.0,
            "anderson_reset_on_phase_change": False,
            "phase_change_reset_tol": 0.0,
            "phase_change_reset_repeat_window": 0,
            "warm_phase_seed": False,
            "warm_phase_track": True,
            "cumulative_guard_factor": 0.0,
        }
    return {
        "enabled": True,
        "ls_max_tries": int(numerics["solver_ls_max_tries"]),
        "nonmonotone_window": int(numerics["solver_nonmonotone_window"]),
        "nonmonotone_factor": float(numerics["solver_nonmonotone_factor"]),
        "trust_scaled_step": float(numerics["solver_trust_scaled_step"]),
        "pt_lambda_initial": float(numerics["solver_pt_lambda_initial"]),
        "pt_lambda_min": float(numerics["solver_pt_lambda_min"]),
        "pt_lambda_growth": float(numerics["solver_pt_lambda_growth"]),
        "pt_lambda_decay": float(numerics["solver_pt_lambda_decay"]),
        "pt_lambda_max": float(numerics["solver_pt_lambda_max"]),
        "pt_max_steps": int(numerics["solver_pt_max_steps"]),
        "anderson_enabled": True,
        "anderson_history": int(numerics["solver_anderson_history"]),
        "anderson_ridge_rel": float(numerics["solver_anderson_ridge_rel"]),
        "anderson_beta_max": float(numerics["solver_anderson_beta_max"]),
        "anderson_rnorm_limit": float(
            numerics["solver_anderson_rnorm_limit"]),
        "anderson_stall_trim": int(numerics["solver_anderson_stall_trim"]),
        "anderson_stall_limit": int(numerics["solver_anderson_stall_limit"]),
        "anderson_damped_switch_limit": int(
            numerics["solver_anderson_damped_switch_limit"]),
        "dt_growth_factor": float(numerics["solver_dt_growth_factor"]),
        "dt_shrink_factor": float(numerics["solver_dt_shrink_factor"]),
        "dt_growth_iter_threshold": int(numerics["solver_dt_growth_iter_threshold"]),
        "dt_reject_cooldown_steps": int(
            numerics["solver_dt_reject_cooldown_steps"]),
        "dt_reject_ceiling_factor": float(
            numerics["solver_dt_reject_ceiling_factor"]),
        "dt_max_s": float(numerics["solver_dt_max_s"]),
        "anderson_reset_on_phase_change": bool(
            numerics["solver_anderson_reset_on_phase_change"]),
        "phase_change_reset_tol": float(
            numerics["solver_phase_change_reset_tol"]),
        "phase_change_reset_repeat_window": int(
            numerics["solver_phase_change_reset_repeat_window"]),
        "warm_phase_seed": bool(numerics["solver_warm_phase_seed"]),
        "warm_phase_track": bool(numerics["solver_warm_phase_track"]),
        "cumulative_guard_factor": float(
            numerics["solver_cumulative_guard_factor"]),
    }


def step_conservation_settings(numerics: dict[str, Any]) -> dict[str, Any]:
    """Single-solve step-conservation controls for v6 profiles (else disabled)."""
    if "step_conservation_rtol" not in numerics:
        return {"enabled": False, "mode": "disabled"}
    return {
        "enabled": True,
        "mode": "single_step_solve_v6",
        "version": V6_NUMERICS_VERSION,
        "rtol": float(numerics["step_conservation_rtol"]),
        "atol_mol": float(numerics["step_conservation_atol_mol"]),
        "atol_units": "mol per element per vessel step",
    }


def headspace_defaults(numerics: dict[str, Any]) -> dict[str, Any]:
    """Headspace gas-coupler numerics (used by stage10_headspace)."""
    return {
        "closure_tol_per_particle": numerics["headspace_closure_tol_per_particle"],
        "gas_convergence_tolerance": numerics["headspace_gas_convergence_tolerance"],
        "gas_iterations": numerics["headspace_gas_iterations"],
        "seed_rtol": numerics["headspace_seed_rtol"],
    }


def public_numerics(numerics: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe summary block: effective values + provenance."""
    out: dict[str, Any] = {
        k: v for k, v in numerics.items() if not k.startswith("_")
    }
    out["provenance"] = copy.deepcopy(numerics.get("_provenance", {}))
    return out


def _main() -> int:
    prof = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROFILE
    num = effective_numerics(None, profile=prof)
    json.dump(public_numerics(num), sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
