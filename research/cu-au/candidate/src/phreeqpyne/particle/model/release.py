"""Stage-10 P4 cumulative TAA release laws (synthetic scenario functions).

The release fraction f(t) is the cumulative fraction of nominal TAA sulfur
released up to time t (seconds), with 0 <= f(0) = f0 <= f(t) <= 1.  The moving
boundary runner injects only the incremental dn from f(t+dt) - f(t) through
Stage5Vessel.advance_release_to; all stoichiometry and closure checks remain
in the existing Stage5/Stage10 vessel path.

Supported laws:
  first_order             legacy P4 law, unchanged formula and metadata
  lag_first_order         f = f0 for t <= t_lag; then first-order in t - t_lag
  shrinking_core_diffusion  lag gate + Ginstling-Brounshtein diffusion-limited
                            shrinking-core conversion X(tau):
                            1 - (2/3) X - (1 - X)^(2/3) = k * tau
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

SOURCE_STOICHIOMETRY = (
    "CH3CSNH2 + 2H2O -> NH4+ + Ac- + H2S; channel deltas per dn: "
    "S +1, N +1, Acetate +1, H +2, O -2, water -2*m_water")
F0_INJECTION = (
    "f(0)=f0 applied by Stage5Vessel.__init__ via _apply_release_target(0.0); "
    "remaining dynamic release injected by advance_release_to(t+dt) before step")
_GB_A_HALF = 2.0 / 3.0 - 0.5 ** (2.0 / 3.0)
_GB_A_FULL = 1.0 / 3.0


def _finite_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"release.{name} must be a finite number: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"release.{name} must be finite: {value!r}")
    return out


def _hours_param(rel_cfg: Mapping[str, Any], name: str, *, required: bool) -> float | None:
    h_key = f"{name}_h"
    d_key = f"{name}_d"
    has_h = rel_cfg.get(h_key) is not None
    has_d = rel_cfg.get(d_key) is not None
    if not has_h and not has_d:
        if required:
            raise ValueError(f"release requires {h_key} (or {d_key})")
        return None
    h = _finite_float(rel_cfg[h_key], h_key) if has_h else None
    d = _finite_float(rel_cfg[d_key], d_key) if has_d else None
    if h is not None and d is not None:
        if abs(h - 24.0 * d) > 1e-6 * max(abs(h), abs(24.0 * d), 1.0):
            raise ValueError(
                f"release.{h_key} and release.{d_key} disagree: {h} h vs {d} d")
    if h is not None:
        return h
    return 24.0 * float(d)


def _f0(rel_cfg: Mapping[str, Any]) -> float:
    f0 = _finite_float(rel_cfg.get("f0", 0.0), "f0")
    if not 0.0 <= f0 <= 1.0:
        raise ValueError("release.f0 must be in [0, 1]")
    return f0


def _check_law_args(rel_cfg: Mapping[str, Any], f0: float, t_half_h: float,
                    t_lag_h: float) -> None:
    if not t_lag_h >= 0.0:
        raise ValueError("release.lag_h must be >= 0")
    if not t_half_h > 0.0:
        raise ValueError("release.t_half_h must be > 0")
    if not 0.0 <= f0 <= 1.0:
        raise ValueError("release.f0 must be in [0, 1]")


def _finite_time(t_s: Any) -> float:
    t = float(t_s)
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"release fraction time must be finite and >= 0: {t_s!r}")
    return t


def _wrap_unit_interval(fn: Callable[[float], float], law: str) -> Callable[[float], float]:
    def wrapped(t_s: float) -> float:
        t = _finite_time(t_s)
        value = float(fn(t))
        if not math.isfinite(value):
            raise RuntimeError(f"{law} release fraction is not finite at t={t}")
        if value < -1e-6 or value > 1.0 + 1e-6:
            raise RuntimeError(
                f"{law} release fraction out of [0, 1] at t={t}: {value}")
        if value < 0.0:
            return 0.0
        if value > 1.0:
            return 1.0
        return value
    return wrapped


def _gb_inverse(y: float) -> float:
    """Invert A(X)=1-(2/3)X-(1-X)^(2/3) on X in [0,1] by bisection."""
    if y <= 0.0:
        return 0.0
    if y >= _GB_A_FULL:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        a = 1.0 - (2.0 / 3.0) * mid - (1.0 - mid) ** (2.0 / 3.0)
        if a < y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_release_law(
        rel_cfg: Mapping[str, Any], *,
        taa_scenario: str,
        release_resid_tol: float,
        max_release_fraction_increment: float | None,
) -> tuple[Callable[[float], float], dict[str, Any]]:
    law = str(rel_cfg.get("law", "first_order"))
    f0 = _f0(rel_cfg)
    common = {
        "taa_scenario": taa_scenario,
        "synthetic": True,
        "calibrated": False,
        "max_release_fraction_increment": max_release_fraction_increment,
        "release_residual_tol_mol_batch": float(release_resid_tol),
        "f0_injection": F0_INJECTION,
        "source_stoichiometry": SOURCE_STOICHIOMETRY,
    }
    if law == "first_order":
        t_half_h = _hours_param(rel_cfg, "t_half", required=True)
        if t_half_h is None:
            raise RuntimeError("first_order t_half resolution failed")
        lag_h = _hours_param(rel_cfg, "lag", required=False)
        if lag_h not in (None, 0.0):
            raise ValueError("first_order does not accept release.lag_h/lag_d")
        _check_law_args(rel_cfg, f0, t_half_h, 0.0)
        t_half_s = t_half_h * 3600.0
        ln2 = math.log(2.0)

        def _first_order(t_s: float) -> float:
            return f0 + (1.0 - f0) * (1.0 - math.exp(-ln2 * float(t_s) / t_half_s))

        metadata: dict[str, Any] = {
            "type": "stage10_p4_first_order_taa_release",
            "law": "f(t) = f0 + (1 - f0) * (1 - exp(-ln(2) * t / t_half))",
            "t_half_h": t_half_h,
            "f0": f0,
            **common,
            "note": ("First-order TAA release scenario arm (pre-registered P4 t_half scan); "
                     "synthetic scenario, not a measured hydrolysis rate."),
        }
        return _wrap_unit_interval(_first_order, law), metadata

    if law == "lag_first_order":
        t_half_h = _hours_param(rel_cfg, "t_half", required=True)
        lag_h = _hours_param(rel_cfg, "lag", required=True)
        if t_half_h is None or lag_h is None:
            raise RuntimeError("lag_first_order parameter resolution failed")
        _check_law_args(rel_cfg, f0, t_half_h, lag_h)
        t_half_s = t_half_h * 3600.0
        lag_s = lag_h * 3600.0
        ln2 = math.log(2.0)

        def _lag_first_order(t_s: float) -> float:
            t = float(t_s)
            if t <= lag_s:
                return f0
            return f0 + (1.0 - f0) * (1.0 - math.exp(-ln2 * (t - lag_s) / t_half_s))

        metadata = {
            "type": "stage10_p4_lag_first_order_taa_release",
            "law": ("f(t) = f0 for t <= t_lag; "
                    "f0 + (1 - f0) * (1 - exp(-ln(2) * (t - t_lag) / t_half)) for t > t_lag"),
            "t_half_h": t_half_h,
            "t_half_d": t_half_h / 24.0,
            "lag_h": lag_h,
            "lag_d": lag_h / 24.0,
            "f0": f0,
            **common,
            "note": ("Lag-then-first-order synthetic release scenario arm: no extra release "
                     "during [0, t_lag], then first-order release with post-lag half-life "
                     "t_half; synthetic scenario, not a measured hydrolysis or nucleation lag."),
        }
        return _wrap_unit_interval(_lag_first_order, law), metadata

    if law == "shrinking_core_diffusion":
        t_half_h = _hours_param(rel_cfg, "t_half", required=True)
        lag_h = _hours_param(rel_cfg, "lag", required=False)
        if t_half_h is None:
            raise RuntimeError("shrinking_core_diffusion t_half resolution failed")
        lag_h = 0.0 if lag_h is None else lag_h
        _check_law_args(rel_cfg, f0, t_half_h, lag_h)
        t_half_s = t_half_h * 3600.0
        lag_s = lag_h * 3600.0
        k_s = _GB_A_HALF / t_half_s

        def _shrinking_core_diffusion(t_s: float) -> float:
            tau = max(float(t_s) - lag_s, 0.0)
            x = _gb_inverse(k_s * tau)
            return f0 + (1.0 - f0) * x

        metadata = {
            "type": "stage10_p4_shrinking_core_diffusion_taa_release",
            "law": ("tau=max(t-t_lag,0); 1-(2/3)X-(1-X)^(2/3)=k*tau; "
                    "k=[2/3-(1/2)^(2/3)]/t_half; f=f0+(1-f0)*X"),
            "model": "Ginstling-Brounshtein diffusion-controlled shrinking core",
            "t_half_h": t_half_h,
            "t_half_d": t_half_h / 24.0,
            "lag_h": lag_h,
            "lag_d": lag_h / 24.0,
            "f0": f0,
            "gb_k_per_s": k_s,
            "gb_A_half": _GB_A_HALF,
            **common,
            "note": ("Diffusion-limited shrinking-core synthetic release scenario arm: "
                     "lag gate, then Ginstling-Brounshtein conversion with post-lag "
                     "half-release time t_half; no particle-size or diffusion coefficient "
                     "was measured or calibrated; synthetic scenario only."),
        }
        return _wrap_unit_interval(_shrinking_core_diffusion, law), metadata

    raise ValueError(f"unsupported release law: {law}")
