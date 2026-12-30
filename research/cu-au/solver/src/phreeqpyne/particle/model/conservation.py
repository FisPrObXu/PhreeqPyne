"""v6 step-conservation control and cumulative-audit demotion.

v6_stepcons replaces the v5 cumulative initial-inventory hard gate
(``global_elements`` / ``global_element_residual_max = 1e-6``) with a
single-step / single-equilibrium-solve elemental conservation criterion on the
whole vessel total, and keeps the cumulative global element drift as an
audit-only record for post-hoc inspection and step-size monitoring.

Primary criterion (per accepted coupled step, all 12 stage-10 element
channels: Na, Cl, K, P, Cu, Fe, S, Au, N, Acetate, H, O):

    R_e = sum_r w_r * (post[r,e] - pre[r,e])
    B_e = sum_r w_r * pre[r,e] + inert_e
    |R_e| <= rtol * |B_e| + atol

where:
  * region r=0 is the bulk (weight w=1, vessel total);
  * each shell region r=(class j, shell k) is per particle, weight w=N_j
    (the class population), so R_e and B_e are vessel-total moles;
  * pre[r,e] is the source-adjusted pre-reaction expected total used by the
    stage-09 chemistry transaction; post[r,e] is the independently evaluated
    post-reaction region total;
  * inert_e accounts for Fe2O3 inert shell mass tracked by channel_inventory:
    inert_Fe = 2 * sum_j sum_k inert_shell_mol[j,k],
    inert_O  = 3 * sum_j sum_k inert_shell_mol[j,k] (vessel total, no count
    multiplier because inert_shell_mol is already vessel-scale);
  * rtol = 1e-6 (dimensionless) matches the PHREEQC KNOBS convergence
    tolerance and the already-relaxed coupled interface/acceptance scale;
  * atol = 1e-16 mol per element per vessel step (~2.2e-20 mol/particle for
    the ~4539-particle p3fast vessel) lies within the reference 1e-16..1e-20
    absolute-floor range and above finite-precision fresh-water round-off.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from . import chemistry as stage10_chemistry  # noqa: F401  (installs the 15-channel layout first)
from .chemistry import Stage10MovingBoundaryVessel
from phreeqpyne.icdr.linked import CHANNELS, ELEMENTS
from phreeqpyne.particle.exploration import Explore
from phreeqpyne.particle.vessel import StepRejected
from . import numerics as s10n

STEPCONS_SCHEMA = "stage10_step_conservation_v6"
STEPCONS_VERSION = "stage10_stepcons_v6_2026-12-23"
STEPCONS_MODE = "single_step_solve_v6"
CUMULATIVE_AUDIT_SCHEMA = "stage10_cumulative_global_audit_v6"
CUMULATIVE_AUDIT_MODE = "audit_only_v6"
CUMULATIVE_AUDIT_DEFINITION = (
    "max over 12 element channels of |inventory_now - initial_inventory| / "
    "max(|initial_inventory|, 1 mol); computed by stage09 from the declared "
    "initial inventory (including explicit TAA release bookkeeping) and "
    "recorded for post-hoc inspection / step-size monitoring only. v6 never "
    "rejects a step on this cumulative measure."
)
STEPCONS_ELEMENTS = tuple(ELEMENTS) + ("H", "O")
if len(STEPCONS_ELEMENTS) != 12:
    raise RuntimeError(
        "stage10_stepcons_v6 requires the installed 12-element stage-10 layout; "
        f"got {STEPCONS_ELEMENTS!r}")

STEPCONS_DEFINITION = (
    "Single-step equilibrium-solve vessel element conservation: "
    "R_e = sum_r w_r*(post[r,e]-pre[r,e]); "
    "B_e = sum_r w_r*pre[r,e] + inert_e; "
    "pass iff |R_e| <= rtol*|B_e| + atol for all 12 element channels "
    "(Na, Cl, K, P, Cu, Fe, S, Au, N, Acetate, H, O). "
    "Weights: bulk w=1 (vessel total), each shell w=count_j (class population); "
    "inert_Fe=2*sum(inert_shell_mol), inert_O=3*sum(inert_shell_mol) vessel mol."
)
STEPCONS_NORMALIZATION = (
    "Pre-solve vessel inventory baseline B_e of the same step: bulk transported "
    "total (weight 1) + count-weighted source-adjusted shell pre totals + inert "
    "Fe2O3 shell Fe/O. Residual R_e is post-minus-pre from the independent "
    "equilibrium solve; both are vessel-scale moles."
)
STEPCONS_SELECTION_BASIS = (
    "Reference-software comparison: PHREEQC checks element mole-balance "
    "residuals inside each equilibrium solve against KNOBS convergence "
    "tolerance (1e-6 in this project, default 1e-8) with MIN_TOTAL scale floor "
    "(1e-25); GEMS3K/IPhreeqc/Reaktoro use per-solve convergence tolerances "
    "(e.g. OptimaTol ~1e-6) and phase floors (~1e-20); CrunchTope/TOUGHREACT "
    "use per-step relative tolerance comparisons and do not impose a "
    "cumulative initial-inventory hard gate. rtol=1e-6 matches the already "
    "relaxed v5 acceptance/interface scale; atol=1e-16 mol/vessel lies inside "
    "the 1e-16..1e-20 absolute-floor range and is above double round-off for "
    "vessel-scale inventories. Cumulative global drift is retained as audit."
)
PER_REGION_AUDIT_DEFINITION = (
    "Informational only (never a rejection gate): per-region residual "
    "post[r,e]-pre[r,e] compared with the same rtol/atol using region-local "
    "baseline pre[r,e]+inert_pp[r,e]. Bulk is vessel-total, shells per "
    "particle; weighted vessel aggregate in element_rows is the primary gate."
)


def _num_or_none(value: Any) -> float | None:
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _validate_tolerance(rtol: Any, atol_mol: Any) -> tuple[float, float]:
    try:
        rv = float(rtol)
        av = float(atol_mol)
    except (TypeError, ValueError) as exc:
        raise ValueError("rtol and atol_mol must be numeric") from exc
    if not (math.isfinite(rv) and rv > 0.0):
        raise ValueError(f"step conservation rtol must be finite and > 0, got {rtol!r}")
    if not (math.isfinite(av) and av >= 0.0):
        raise ValueError(
            f"step conservation atol_mol must be finite and >= 0, got {atol_mol!r}")
    return rv, av


def _region_layout(model, pre_totals, post_totals, water_kg_pre):
    """Validate region structure and return per-region weights/inert metadata."""
    try:
        pre_rows = [list(map(float, row)) for row in pre_totals]
        post_rows = [list(map(float, row)) for row in post_totals]
        water_rows = [float(w) for w in water_kg_pre]
    except (TypeError, ValueError) as exc:
        raise ValueError("pre/post/water rows must be numeric sequences") from exc
    max_channel = max(CHANNELS.index(e) for e in STEPCONS_ELEMENTS) + 1
    if len(pre_rows) != len(post_rows) or len(pre_rows) != len(water_rows):
        raise ValueError(
            "pre_totals/post_totals/water_kg_pre length mismatch: "
            f"{len(pre_rows)}/{len(post_rows)}/{len(water_rows)}")
    for label, rows in (("pre_totals", pre_rows), ("post_totals", post_rows)):
        for r, row in enumerate(rows):
            if len(row) < max_channel:
                raise ValueError(
                    f"{label}[{r}] has {len(row)} channels, need >= {max_channel}")
    for r, w in enumerate(water_rows):
        if not (math.isfinite(w) and w >= 0.0):
            raise ValueError(f"water_kg_pre[{r}] must be finite and >= 0, got {w!r}")

    regions: list[dict[str, Any]] = [{
        "region_index": 0,
        "label": "bulk",
        "weight": 1.0,
        "class_index": None,
        "shell_index": None,
        "count": None,
        "water_kg": water_rows[0],
        "inert_pp_Fe": 0.0,
        "inert_pp_O": 0.0,
    }]
    classes = list(getattr(model, "classes", []) or [])
    expected = 1
    for j, item in enumerate(classes):
        count = item.get("count")
        try:
            count_f = float(count)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"class[{j}] count must be numeric") from exc
        if not (math.isfinite(count_f) and count_f > 0.0):
            raise ValueError(f"class[{j}] count must be finite and > 0, got {count!r}")
        caps = list(item.get("capacities", []) or [])
        inert_raw = item.get("inert_shell_mol")
        inert = [0.0] * len(caps) if inert_raw is None else list(inert_raw)
        if len(inert) != len(caps):
            raise ValueError(
                f"class[{j}] inert_shell_mol length {len(inert)} != capacities {len(caps)}")
        for k, shell_mol in enumerate(inert):
            try:
                sm = float(shell_mol)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"class[{j}] inert_shell_mol[{k}] must be numeric") from exc
            if not (math.isfinite(sm) and sm >= 0.0):
                raise ValueError(
                    f"class[{j}] inert_shell_mol[{k}] must be finite and >= 0, "
                    f"got {shell_mol!r}")
            expected += 1
            r = expected - 1
            regions.append({
                "region_index": r,
                "label": f"{item.get('name', f'class{j}')}[{k}]",
                "weight": count_f,
                "class_index": j,
                "shell_index": k,
                "count": count_f,
                "water_kg": water_rows[r],
                "inert_pp_Fe": 2.0 * sm / count_f,
                "inert_pp_O": 3.0 * sm / count_f,
            })
    if len(regions) != len(pre_rows):
        raise ValueError(
            f"region count {len(pre_rows)} != bulk + shell count {len(regions)}")
    return pre_rows, post_rows, water_rows, regions


def step_conservation_report(
    model,
    pre_totals,
    post_totals,
    water_kg_pre,
    *,
    rtol: float,
    atol_mol: float,
    element_channels=None,
) -> dict[str, Any]:
    """Compute the v6 single-step vessel conservation report.

    Raises ValueError only for malformed structure/tolerances; non-finite
    numeric residuals are represented as failed, non-finite rows.
    """
    rtol_f, atol_f = _validate_tolerance(rtol, atol_mol)
    elements = tuple(STEPCONS_ELEMENTS if element_channels is None else element_channels)
    pre_rows, post_rows, water_rows, regions = _region_layout(
        model, pre_totals, post_totals, water_kg_pre)
    n_regions = len(regions)
    total_count = sum(float(item.get("count", 0.0))
                      for item in (getattr(model, "classes", []) or []))

    element_rows: list[dict[str, Any]] = []
    region_rows: list[dict[str, Any]] = []
    region_max_by_element: dict[str, float | None] = {}
    region_worst: dict[str, Any] | None = None
    all_finite = True

    for e in elements:
        if e not in CHANNELS:
            raise ValueError(f"element {e!r} is not a channel in {CHANNELS!r}")
        i = CHANNELS.index(e)
        residual_vessel = 0.0
        baseline_chem_vessel = 0.0
        residual_finite = True
        for r, region in enumerate(regions):
            w = float(region["weight"])
            pre_v = pre_rows[r][i]
            post_v = post_rows[r][i]
            if not (math.isfinite(pre_v) and math.isfinite(post_v) and math.isfinite(w)):
                residual_finite = False
            dr = post_v - pre_v
            residual_vessel += w * dr
            baseline_chem_vessel += w * pre_v

            inert_pp = 0.0
            if e == "Fe":
                inert_pp = float(region["inert_pp_Fe"])
            elif e == "O":
                inert_pp = float(region["inert_pp_O"])
            base_r = pre_v + inert_pp
            limit_r = rtol_f * abs(base_r) + atol_f
            rf = math.isfinite(dr) and math.isfinite(base_r) and math.isfinite(limit_r)
            if not rf:
                passed_r = False
                ratio_r = None
            elif limit_r > 0.0:
                ratio_r = abs(dr) / limit_r
                passed_r = math.isfinite(ratio_r) and abs(dr) <= limit_r
            else:
                ratio_r = 0.0 if dr == 0.0 else None
                passed_r = dr == 0.0
            if ratio_r is not None and math.isfinite(ratio_r):
                if e not in region_max_by_element or (
                        region_max_by_element[e] is not None
                        and ratio_r > region_max_by_element[e]):
                    region_max_by_element[e] = ratio_r
                if region_worst is None or (
                        region_worst["ratio_to_limit"] is not None
                        and ratio_r > region_worst["ratio_to_limit"]):
                    region_worst = {
                        "region": region["label"],
                        "region_index": r,
                        "element": e,
                        "residual_mol": _num_or_none(dr),
                        "baseline_mol": _num_or_none(base_r),
                        "limit_mol": _num_or_none(limit_r),
                        "ratio_to_limit": _num_or_none(ratio_r),
                    }
            else:
                region_max_by_element.setdefault(e, None)
                if region_worst is None:
                    region_worst = {
                        "region": region["label"],
                        "region_index": r,
                        "element": e,
                        "residual_mol": _num_or_none(dr),
                        "baseline_mol": _num_or_none(base_r),
                        "limit_mol": _num_or_none(limit_r),
                        "ratio_to_limit": None,
                    }
            region_rows.append({
                "region": region["label"],
                "region_index": r,
                "class_index": region["class_index"],
                "shell_index": region["shell_index"],
                "weight": _num_or_none(w),
                "water_kg": _num_or_none(water_rows[r]),
                "element": e,
                "channel_index": i,
                "residual_mol": _num_or_none(dr),
                "baseline_mol": _num_or_none(base_r),
                "inert_baseline_mol": _num_or_none(inert_pp),
                "limit_mol": _num_or_none(limit_r),
                "ratio_to_limit": _num_or_none(ratio_r),
                "passed": bool(passed_r),
                "finite": bool(rf),
                "informational_only": True,
            })

        inert_vessel = 0.0
        if e == "Fe":
            inert_vessel = sum(float(r["inert_pp_Fe"]) * float(r["weight"])
                               for r in regions if r["class_index"] is not None)
        elif e == "O":
            inert_vessel = sum(float(r["inert_pp_O"]) * float(r["weight"])
                               for r in regions if r["class_index"] is not None)
        baseline_vessel = baseline_chem_vessel + inert_vessel
        limit_vessel = rtol_f * abs(baseline_vessel) + atol_f
        finite_e = bool(
            residual_finite
            and math.isfinite(residual_vessel)
            and math.isfinite(baseline_vessel)
            and math.isfinite(limit_vessel))
        all_finite = bool(all_finite and finite_e)
        if not finite_e:
            passed_e = False
            ratio_e = None
        elif limit_vessel > 0.0:
            ratio_e = abs(residual_vessel) / limit_vessel
            passed_e = bool(math.isfinite(ratio_e) and abs(residual_vessel) <= limit_vessel)
        else:
            ratio_e = 0.0 if residual_vessel == 0.0 else None
            passed_e = bool(residual_vessel == 0.0)
        rel_base = (abs(residual_vessel) / abs(baseline_vessel)
                    if math.isfinite(baseline_vessel) and baseline_vessel != 0.0
                    else (0.0 if residual_vessel == 0.0 else None))
        row = {
            "element": e,
            "channel_index": i,
            "residual_mol_vessel": _num_or_none(residual_vessel),
            "baseline_mol_vessel": _num_or_none(baseline_vessel),
            "baseline_chemical_mol_vessel": _num_or_none(baseline_chem_vessel),
            "baseline_inert_mol_vessel": _num_or_none(inert_vessel),
            "abs_residual_mol_vessel": _num_or_none(abs(residual_vessel)),
            "limit_mol_vessel": _num_or_none(limit_vessel),
            "ratio_to_limit": _num_or_none(ratio_e),
            "relative_residual_to_baseline": _num_or_none(rel_base),
            "residual_mol_per_particle": (
                _num_or_none(residual_vessel / total_count)
                if total_count > 0.0 else None),
            "baseline_mol_per_particle": (
                _num_or_none(baseline_vessel / total_count)
                if total_count > 0.0 else None),
            "passed": bool(passed_e),
            "finite": bool(finite_e),
        }
        element_rows.append(row)

    finite_ratios = [row["ratio_to_limit"] for row in element_rows
                     if row["ratio_to_limit"] is not None
                     and math.isfinite(float(row["ratio_to_limit"]))]
    if all_finite and len(finite_ratios) == len(element_rows):
        max_ratio = max(finite_ratios) if finite_ratios else 0.0
        worst_element = max(
            element_rows, key=lambda row: (
                -1.0 if row["ratio_to_limit"] is None
                else float(row["ratio_to_limit"])))["element"]
    else:
        max_ratio = None
        failed = [row for row in element_rows
                  if not row["passed"] or row["ratio_to_limit"] is None]
        worst_element = failed[0]["element"] if failed else None
    passed = bool(
        all_finite
        and element_rows
        and all(bool(row["passed"]) for row in element_rows))
    failed_rows = [row for row in element_rows if not row["passed"]]

    region_rows_passed = all(bool(row["passed"]) for row in region_rows) if region_rows else True
    water_total = sum(float(r["weight"]) * float(r["water_kg"])
                      for r in regions if r["class_index"] is not None) + float(water_rows[0])
    report = {
        "schema_version": STEPCONS_SCHEMA,
        "version": STEPCONS_VERSION,
        "mode": STEPCONS_MODE,
        "source": "single_step_equilibrium_solve_residuals",
        "definition": STEPCONS_DEFINITION,
        "normalization": STEPCONS_NORMALIZATION,
        "selection_basis": STEPCONS_SELECTION_BASIS,
        "rtol": rtol_f,
        "atol_mol": atol_f,
        "atol_units": "mol per element per vessel step",
        "residual_formula": "R_e = sum_r w_r*(post[r,e]-pre[r,e])",
        "baseline_formula": "B_e = sum_r w_r*pre[r,e] + inert_e",
        "limit_formula": "L_e = rtol*|B_e| + atol",
        "passed": passed,
        "all_finite": all_finite,
        "element_count": len(element_rows),
        "region_count": n_regions,
        "total_particle_count": _num_or_none(total_count),
        "water_kg_pre_vessel_total": _num_or_none(water_total),
        "elements": list(elements),
        "element_rows": element_rows,
        "failed_elements": [row["element"] for row in failed_rows],
        "max_ratio_to_limit": _num_or_none(max_ratio),
        "worst_element": worst_element,
        "per_region_audit": {
            "enabled": True,
            "informational_only": True,
            "definition": PER_REGION_AUDIT_DEFINITION,
            "region_count": n_regions,
            "row_count": len(region_rows),
            "max_ratio_to_limit": _num_or_none(
                region_worst["ratio_to_limit"] if region_worst else None),
            "worst_region": region_worst,
            "max_ratio_by_element": {
                e: _num_or_none(region_max_by_element.get(e))
                for e in elements
            },
            "all_regions_within_same_limit": bool(region_rows_passed),
            "rows": region_rows,
        },
    }
    return report


def _failed_message(report: dict[str, Any], limit: int = 8) -> str:
    failed = [row for row in report.get("element_rows", [])
              if not bool(row.get("passed"))]
    parts = []
    for row in failed[:limit]:
        parts.append(
            f"{row['element']}: |R|={row.get('abs_residual_mol_vessel')} mol > "
            f"L={row.get('limit_mol_vessel')} mol (R={row.get('residual_mol_vessel')}, "
            f"B={row.get('baseline_mol_vessel')}, ratio={row.get('ratio_to_limit')})")
    if len(failed) > limit:
        parts.append(f"... {len(failed) - limit} more")
    return (
        f"v6 single-step element conservation failed "
        f"({len(failed)}/{report.get('element_count')} elements; "
        f"rtol={report.get('rtol')}, atol={report.get('atol_mol')} mol/vessel; "
        f"mode={report.get('mode')}): " + "; ".join(parts))


class ExploreStepConsV6(Explore):
    """Explore with the cumulative global-elements gate demoted to audit.

    ``screen`` still validates the cumulative drift and the other controls, but
    ``global_elements`` is returned as None (unavailable for rejection) so the
    stage-09 transaction keeps recording the drift without rejecting on it.
    """

    def screen(self, *args, **kwargs):
        checks = super().screen(*args, **kwargs)
        checks["global_elements"] = None
        return checks


def demote_candidate_global_budget(diag: dict[str, Any]) -> dict[str, Any]:
    """Keep candidate global-budget audit fields but exclude them from feasible."""
    out = dict(diag)
    has_global = "global_budget_ok" in out
    if has_global:
        out["global_budget_audit_ok"] = bool(out.get("global_budget_ok"))
    out["global_budget_enforced"] = False
    out["global_budget_audit_only"] = True
    out["global_budget_mode"] = CUMULATIVE_AUDIT_MODE
    basis = bool(
        out.get("finite")
        and out.get("nonnegative")
        and out.get("mismatch_ok")
        and out.get("interface_ok"))
    out["feasible"] = basis
    out["feasible_basis"] = (
        "single_step_candidate_checks_excluding_cumulative_global_budget_v6")
    return out


class StepConservationMixinV6:
    """Hard single-step conservation gate plus cumulative audit attachment."""

    def _step_conservation_tolerances(self) -> tuple[float, float]:
        settings = getattr(self, "step_conservation_settings", None)
        if isinstance(settings, dict) and settings.get("enabled"):
            return _validate_tolerance(settings.get("rtol"), settings.get("atol_mol"))
        rtol = getattr(self, "step_conservation_rtol", None)
        atol = getattr(self, "step_conservation_atol_mol", None)
        if rtol is None:
            rtol = s10n.V6_ONLY_DEFAULTS["step_conservation_rtol"]
        if atol is None:
            atol = s10n.V6_ONLY_DEFAULTS["step_conservation_atol_mol"]
        return _validate_tolerance(rtol, atol)

    def _local_rows(self, pre_totals, post_totals, water_kg_pre):
        rtol, atol = self._step_conservation_tolerances()
        report = step_conservation_report(
            self, pre_totals, post_totals, water_kg_pre,
            rtol=rtol, atol_mol=atol)
        self._v6_step_conservation_report = report
        if not report["passed"]:
            raise StepRejected(_failed_message(report))
        return super()._local_rows(pre_totals, post_totals, water_kg_pre)

    def _candidate_diagnostics(self, ev, x_values, init_by_class, caps_by_class,
                               old_bulk):
        diag = super()._candidate_diagnostics(
            ev, x_values, init_by_class, caps_by_class, old_bulk)
        return demote_candidate_global_budget(diag)

    def _candidate_summary(self, diag, rnorm, total_converged, iteration,
                           phase="iterate", alpha=None):
        row = super()._candidate_summary(
            diag, rnorm, total_converged, iteration, phase=phase, alpha=alpha)
        row["global_budget_enforced"] = False
        row["global_budget_mode"] = CUMULATIVE_AUDIT_MODE
        if "global_budget_ok" in diag:
            row["global_budget_audit_ok"] = bool(diag["global_budget_ok"])
        if diag.get("feasible_basis"):
            row["candidate_feasible_basis"] = diag["feasible_basis"]
        return row

    def _build_cumulative_global_audit(self, rec: dict[str, Any]) -> dict[str, Any]:
        limit = float(getattr(self.control, "global_element_residual_max",
                              float("nan")))
        initial = np.asarray(self.initial_inventory, dtype=float)
        inv_now = np.asarray(self.channel_inventory(), dtype=float)
        reported = rec.get("element_relative_drift")
        if not isinstance(reported, dict):
            reported = {}
        rows = []
        all_finite = True
        for e in STEPCONS_ELEMENTS:
            i = CHANNELS.index(e)
            init_v = float(initial[i]) if i < len(initial) else float("nan")
            now_v = float(inv_now[i]) if i < len(inv_now) else float("nan")
            delta = now_v - init_v
            denom = abs(init_v)
            rel_calc = abs(delta) / (denom if denom > 0.0 else 1.0)
            if e in reported:
                rel_stage09 = float(reported[e])
            else:
                rel_stage09 = rel_calc
            finite = bool(
                math.isfinite(init_v) and math.isfinite(now_v)
                and math.isfinite(rel_calc) and math.isfinite(rel_stage09)
                and math.isfinite(limit))
            all_finite = bool(all_finite and finite)
            exceeds = bool(
                finite and limit >= 0.0
                and (rel_stage09 > limit or rel_calc > limit))
            rows.append({
                "element": e,
                "channel_index": i,
                "initial_inventory_mol": _num_or_none(init_v),
                "inventory_after_step_mol": _num_or_none(now_v),
                "delta_mol": _num_or_none(delta),
                "stage09_relative_drift": _num_or_none(rel_stage09),
                "relative_drift_from_inventory": _num_or_none(rel_calc),
                "reference_limit": _num_or_none(limit),
                "exceeds_reference_limit": exceeds,
            })
        stage09_global = rec.get("global_relative_drift")
        stage09_global_f = _num_or_none(stage09_global)
        computed_global = max(
            [row["relative_drift_from_inventory"] for row in rows
             if row["relative_drift_from_inventory"] is not None],
            default=None)
        exceeds_any = any(bool(row["exceeds_reference_limit"]) for row in rows)
        if stage09_global_f is not None and math.isfinite(limit) and limit >= 0.0:
            exceeds_any = bool(exceeds_any or stage09_global_f > limit)
        return {
            "schema_version": CUMULATIVE_AUDIT_SCHEMA,
            "mode": CUMULATIVE_AUDIT_MODE,
            "enforced": False,
            "audit_only": True,
            "definition": CUMULATIVE_AUDIT_DEFINITION,
            "reference_limit": _num_or_none(limit),
            "reference_limit_meaning": (
                "demoted v5 global_element_residual_max value, kept as an audit "
                "comparison reference; does not gate acceptance in v6_stepcons"),
            "stage09_reported_global_relative_drift": stage09_global_f,
            "global_relative_drift": stage09_global_f,
            "computed_global_relative_drift_from_inventory": computed_global,
            "exceeds_reference_limit": bool(exceeds_any),
            "exceeds_reference_limit_by_element": [
                row["element"] for row in rows
                if bool(row["exceeds_reference_limit"])],
            "all_finite": all_finite,
            "element_count": len(rows),
            "rows": rows,
        }

    def step(self, dt):
        self._v6_step_conservation_report = None
        self.last_rejected_step_conservation_v6 = None
        try:
            rec = super().step(dt)
        except BaseException:
            report = getattr(self, "_v6_step_conservation_report", None)
            if isinstance(report, dict):
                self.last_rejected_step_conservation_v6 = copy.deepcopy(report)
            self._v6_step_conservation_report = None
            raise
        if not isinstance(rec, dict) or not rec.get("accepted", False):
            self._v6_step_conservation_report = None
            return rec
        report = getattr(self, "_v6_step_conservation_report", None)
        if not isinstance(report, dict) or not report.get("passed", False):
            self._v6_step_conservation_report = None
            raise RuntimeError(
                "v6_stepcons accepted step without a passed step-conservation report")
        rec["step_conservation_v6"] = copy.deepcopy(report)
        rec["cumulative_global_audit"] = self._build_cumulative_global_audit(rec)
        self._v6_step_conservation_report = None
        return rec


class Stage10StepConsVesselV6(
        StepConservationMixinV6, Stage10MovingBoundaryVessel):
    """v6 moving-boundary vessel: single-step conservation gate + audit."""


__all__ = [
    "STEPCONS_SCHEMA", "STEPCONS_VERSION", "STEPCONS_MODE",
    "CUMULATIVE_AUDIT_SCHEMA", "CUMULATIVE_AUDIT_MODE",
    "CUMULATIVE_AUDIT_DEFINITION",
    "STEPCONS_ELEMENTS", "STEPCONS_DEFINITION", "STEPCONS_NORMALIZATION",
    "STEPCONS_SELECTION_BASIS", "PER_REGION_AUDIT_DEFINITION",
    "step_conservation_report", "ExploreStepConsV6",
    "demote_candidate_global_budget", "StepConservationMixinV6",
    "Stage10StepConsVesselV6", 
]
