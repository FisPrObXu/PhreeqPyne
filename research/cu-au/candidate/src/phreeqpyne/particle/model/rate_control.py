"""Pyneral Stage-10 Hem v2 Stage B rate-control vessel (synthetic, not calibrated).

This is the versioned Stage B mechanism module. It is derived from the frozen
``stage10_rate_control_v2.py`` but changes the per-shell conversion/diffusion
state variable from the molality ratio ``n_k/n0_k`` to the conserved
per-particle Hematite inventory:

    M_k(t)  = stored_k(t) * cap_k(t)                    [mol per particle]
    M0_k    = stored0_k * cap0_k                        [mol per particle]
    f_raw,k = M_k / M0_k                               [-]
    f_k     = clip(f_raw,k, 0, 1)                      [-]
    X_k     = 1 - f_k                                  [-]  (conversion)
    delta_k = r_out0_k * (1 - f_k^(1/3))               [m]
    d_conv  = 1 / (1 + (X_k / x_star)^p)               [-], optional
    d_diff  = 1 / (1 + k0 * delta_k / (D_layer*c_ref)) [-], optional
    k_eff   = k0 * d_conv * d_diff * 10^(n_pH*(pH_ref - pH_k))
              [mol m^-2 s^-1]

The moving-boundary morph rescales ``phase_amounts(raw)`` by
``caps_old / caps_new`` when shell capacity changes, so ``stored_k`` alone is
not a conserved solids inventory. ``stored_k * cap_k`` equals the per-particle
Hematite inventory (verified to floating-point identity against
``phase_Hematite_mol`` in the Stage A diagnostics).

Without an explicit area_model the original Stage B calculation is preserved:

    A0_k    = 4*pi*r_out0_k^2 * roughness / cap0_k      [m^2 per kg water]
    A_k(t)  = A0_k * (stored_k / n0_k)^(2/3)            [m^2 per kg water]

Explicit A1, A2 and A3 alternatives are research proxies defined in areas.py.

``stored_k == 0`` keeps the zero-rate semantics (permitted=0) and logs a
zero-inventory row with ``f_k=0``. A shell with zero initial Hematite has
``M0_k=0`` (no conversion reference); if it later gains Hematite, evaluation
fails loudly. ``f_raw > 1`` is clipped to ``f=1`` and logged with
``over_initial=true``. Missing/non-finite SI_Hematite or pH diagnostics fail
loudly. Snapshot/restore and checkpoint/restore_checkpoint include references
and the log so rejected steps/presolve attempts are fully transactional.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any


from . import chemistry as stage10_chemistry  # noqa: F401  (installs the 15-channel layout first)
from .chemistry import Stage10MovingBoundaryVessel  # noqa: E402
from .kinetics import permitted_amount  # noqa: E402
from . import areas
from phreeqpyne.icdr.linked import phase_amounts  # noqa: E402

SECONDS_PER_DAY = 86400.0
SCHEMA_VERSION = "stage10_hem_v2_rate_control_v3"
METADATA_TYPE = "stage10_hem_v2_rate_control_v3"
STATE_KEY = "rate_control_v3"
_RC_TOP_KEYS = frozenset({
    "enabled", "schema_version", "label", "note", "k0_mol_m2_s",
    "area_roughness", "pH_exponent", "pH_ref", "local_conversion",
    "local_diffusion", "area_model", "initial_area_allocation", "pH_mode",
})
_RC_CONVERSION_KEYS = frozenset({"enabled", "x_star", "exponent"})
_RC_DIFFUSION_KEYS = frozenset({"enabled", "D_layer_m2_s", "c_ref_mol_m3"})


def pk2004_relative_ph_factor(ph: float) -> float:
    """Table 31 acid+neutral relative shape at fixed T, shared k0 at pH 5.
    Equal activation energies cancel. No imported absolute dissolution rate.
    """
    return (10.0 ** (-9.39-ph) + 10.0 ** -14.60)/(10.0 ** (-9.39-5.0) + 10.0 ** -14.60)


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_keys(block: dict[str, Any], allowed: frozenset[str], block_name: str) -> None:
    unknown = sorted(set(block) - set(allowed))
    if unknown:
        raise ValueError(
            f"unknown {block_name} key(s): {unknown}; allowed={sorted(allowed)}")


def parse_rate_control(rate_control: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and canonicalize a Stage B rate_control v3 block.

    Frozen v1/v2 schema_version values are rejected deliberately: Stage B must
    not silently reuse the old ``stored/n0`` conversion semantics.
    """
    if not isinstance(rate_control, dict) or not rate_control:
        raise ValueError("rate_control block is required")
    rc = dict(rate_control)
    schema = rc.get("schema_version")
    if str(schema) != SCHEMA_VERSION:
        raise ValueError(
            f"rate_control.schema_version must be {SCHEMA_VERSION!r}; got {schema!r} "
            "(legacy v1/v2 rate_control is not accepted by the Stage B runtime)")
    _validate_keys(rc, _RC_TOP_KEYS, "rate_control")
    if rc.get("area_model", "A0") not in areas.MODES:
        raise ValueError("invalid rate_control.area_model")
    if "initial_area_allocation" in rc and (
            rc["initial_area_allocation"] != "grain_by_moles" or rc.get("area_model") != "A1"):
        raise ValueError("grain_by_moles is an A1 mesh diagnostic")
    k0 = _require_finite_float(rc["k0_mol_m2_s"], "k0_mol_m2_s")
    if k0 < 0.0:
        raise ValueError(f"k0_mol_m2_s must be >= 0, got {k0}")
    roughness = _require_finite_float(rc.get("area_roughness", 1.0), "area_roughness")
    if roughness <= 0.0:
        raise ValueError("area_roughness must be positive")
    ph_exponent = _require_finite_float(rc.get("pH_exponent", 0.0), "pH_exponent")
    ph_ref = _require_finite_float(rc.get("pH_ref", 5.0), "pH_ref")

    ph_mode = rc.get("pH_mode")
    if ph_mode is not None and (ph_mode != "pk2004_acid_neutral_relative_v1" or ph_exponent != 0.0 or ph_ref != 5.0):
        raise ValueError("PK2004 relative mode requires pH_ref=5 and inactive legacy pH_exponent=0")

    lc_raw = rc.get("local_conversion")
    if lc_raw is None:
        lc_raw = {}
    if not isinstance(lc_raw, dict):
        raise ValueError("local_conversion must be an object")
    _validate_keys(lc_raw, _RC_CONVERSION_KEYS, "local_conversion")
    lc_enabled = bool(lc_raw.get("enabled", False))
    x_star = _require_finite_float(lc_raw.get("x_star", 0.5), "local_conversion.x_star")
    if x_star <= 0.0:
        raise ValueError("local_conversion.x_star must be positive")
    conv_exponent = _require_finite_float(
        lc_raw.get("exponent", 1.0), "local_conversion.exponent")
    if conv_exponent <= 0.0:
        raise ValueError("local_conversion.exponent must be positive")

    ld_raw = rc.get("local_diffusion")
    if ld_raw is None:
        ld_raw = {}
    if not isinstance(ld_raw, dict):
        raise ValueError("local_diffusion must be an object")
    _validate_keys(ld_raw, _RC_DIFFUSION_KEYS, "local_diffusion")
    ld_enabled = bool(ld_raw.get("enabled", False))
    d_layer_raw = ld_raw.get("D_layer_m2_s")
    d_layer = None
    if d_layer_raw is not None:
        d_layer = _require_finite_float(d_layer_raw, "local_diffusion.D_layer_m2_s")
        if d_layer <= 0.0:
            raise ValueError("local_diffusion.D_layer_m2_s must be positive")
    if ld_enabled and d_layer is None:
        raise ValueError(
            "local_diffusion.enabled=true requires local_diffusion.D_layer_m2_s > 0")
    c_ref = _require_finite_float(
        ld_raw.get("c_ref_mol_m3", 1.0), "local_diffusion.c_ref_mol_m3")
    if c_ref <= 0.0:
        raise ValueError("local_diffusion.c_ref_mol_m3 must be positive")

    label = rc.get("label")
    note = rc.get("note")
    if label is not None and not isinstance(label, str):
        raise ValueError("rate_control.label must be a string or null")
    if note is not None and not isinstance(note, str):
        raise ValueError("rate_control.note must be a string or null")
    return {
        "schema_version": SCHEMA_VERSION,
        **({"area_model": rc["area_model"]} if "area_model" in rc else {}),
        **({"initial_area_allocation": rc["initial_area_allocation"]}
           if "initial_area_allocation" in rc else {}),
        "k0_mol_m2_s": k0,
        "area_roughness": roughness,
        "pH_exponent": ph_exponent,
        "pH_ref": ph_ref,
        **({"pH_mode": ph_mode} if ph_mode is not None else {}),
        "local_conversion": {
            "enabled": lc_enabled,
            "x_star": x_star,
            "exponent": conv_exponent,
        },
        "local_diffusion": {
            "enabled": ld_enabled,
            "D_layer_m2_s": d_layer,
            "c_ref_mol_m3": c_ref,
        },
        "label": label,
        "note": note,
    }


def _require_diag_float(state, key: str, domain: str) -> float:
    diag = getattr(state, "diagnostics", None)
    if not isinstance(diag, dict):
        raise RuntimeError(
            f"diagnostics missing for domain {domain}; cannot evaluate rate cap")
    if key not in diag or diag.get(key) is None:
        raise RuntimeError(
            f"{key} diagnostic missing for domain {domain} with positive Hematite")
    raw = diag.get(key)
    if isinstance(raw, bool):
        raise RuntimeError(f"{key} diagnostic invalid for domain {domain}: {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"{key} diagnostic non-numeric for domain {domain}: {raw!r}") from exc
    if not math.isfinite(value):
        raise RuntimeError(
            f"{key} diagnostic non-finite for domain {domain}: {value!r}")
    return value


class Stage10RateControlledVesselV3(Stage10MovingBoundaryVessel):
    """Moving-boundary vessel with conserved per-particle inventory rate control."""

    def __init__(self, *args, rate_control: dict[str, Any] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(rate_control, dict) or not bool(rate_control.get("enabled", True)):
            raise ValueError(
                "Stage10RateControlledVesselV3 requires an enabled rate_control block")
        self.rate_control = parse_rate_control(rate_control)
        self._rc_initial_refs: dict[str, dict[str, float]] = {}
        self.rate_control_log: list[dict[str, Any]] = []

    # -- metadata ------------------------------------------------------------
    def rate_control_public_config(self) -> dict[str, Any]:
        return copy.deepcopy(self.rate_control)

    def rate_control_metadata(self) -> dict[str, Any]:
        rc = self.rate_control
        result = {
            "type": METADATA_TYPE,
            "schema_version": SCHEMA_VERSION,
            "vessel_class": type(self).__name__,
            "k0_mol_m2_s": rc["k0_mol_m2_s"],
            "area_roughness": rc["area_roughness"],
            "pH_exponent": rc["pH_exponent"],
            "pH_ref": rc["pH_ref"],
            **({"pH_mode": rc["pH_mode"]} if "pH_mode" in rc else {}),
            "local_conversion": copy.deepcopy(rc["local_conversion"]),
            "local_diffusion": copy.deepcopy(rc["local_diffusion"]),
            "label": rc["label"],
            "note": rc["note"],
            "law": (
                ("dn_k/dt <= k0*d_conv,k*d_diff,k*PK2004relative(pH_k;ref=5)*" if rc.get("pH_mode") else "dn_k/dt <= k0*d_conv,k*d_diff,k*10^(n_pH*(pH_ref-pH_k))*") +
                "A0_k*(stored_k/n0_k)^(2/3)*clip(1-10^SI_Hem,k,0,1); "
                "d_conv/d_diff use M_k=stored_k*cap_k, M0_k=stored0_k*cap0_k, "
                "f_raw=M/M0, f=clip(f_raw,0,1), X=1-f, "
                "delta=r_out0*(1-f^(1/3))"),
            "inventory_invariant": "M_k = stored_mol_per_kgw * cap_kg_water_per_particle",
            "area_normalization": (
                "control_variable_unchanged_from_v2: "
                "A_k=A0_k*(stored_k/n0_k)^(2/3), not a physical current-area correction"),
            "units": {
                "n": "mol kg_water^-1 per shell",
                "M/M0": "mol Hematite per representative particle",
                "A0/A": "m^2 kg_water^-1",
                "k0/k_eff": "mol m^-2 s^-1",
                "r_out0": "m",
                "cap0/cap": "kg_water per representative particle",
                "D_layer": "m^2 s^-1",
                "c_ref": "mol m^-3",
                "x_star": "dimensionless conversion fraction",
                "delta_layer": "m",
            },
            "reference_state": (
                "frozen per-shell n0/cap0/r_out0/A0/M0 at first cap evaluation"),
            "calibrated": False,
            "synthetic": True,
        }
        if "area_model" in rc:
            mode = rc["area_model"]
            result.update(area_model=mode, area_normalization=areas.MODES[mode],
                          law=result["law"].replace("A0_k*(stored_k/n0_k)^(2/3)", "A_specific_k"),
                          cap_integration=("fixed face over step" if mode == "A2" else
                                           "shrinking sphere, fixed exposure over step"))
            result["units"].update({"M and M0": "mol per particle", "M/M0": "dimensionless"})
            result["initial_area_allocation"] = rc.get("initial_area_allocation", "shell_faces")
        return result

    # -- transactional state -------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        snap = super().snapshot()
        snap[STATE_KEY] = copy.deepcopy({
            "schema_version": SCHEMA_VERSION,
            "initial_references": self._rc_initial_refs,
            "rate_control_log": self.rate_control_log,
        })
        return snap

    def restore(self, snapshot: dict[str, Any]) -> None:
        extra = copy.deepcopy(snapshot.get(STATE_KEY))
        if not isinstance(extra, dict):
            raise ValueError(f"snapshot is missing {STATE_KEY} state")
        if extra.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"snapshot {STATE_KEY} schema mismatch: "
                f"{extra.get('schema_version')!r}")
        refs = extra.get("initial_references")
        log = extra.get("rate_control_log")
        if not isinstance(refs, dict) or not isinstance(log, list):
            raise ValueError(f"snapshot {STATE_KEY} state is malformed")
        base = {k: v for k, v in snapshot.items() if k != STATE_KEY}
        super().restore(base)
        self._rc_initial_refs = copy.deepcopy(refs)
        self.rate_control_log = copy.deepcopy(log)

    def checkpoint(self) -> dict[str, Any]:
        ck = super().checkpoint()
        ck[STATE_KEY] = copy.deepcopy({
            "schema_version": SCHEMA_VERSION,
            "config": self.rate_control_public_config(),
            "initial_references": self._rc_initial_refs,
            "rate_control_log": self.rate_control_log,
        })
        return ck

    def restore_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        extra = checkpoint.get(STATE_KEY)
        if not isinstance(extra, dict):
            raise ValueError(f"checkpoint is missing {STATE_KEY} state")
        if extra.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"checkpoint {STATE_KEY} schema mismatch: "
                f"{extra.get('schema_version')!r}")
        if extra.get("config") != self.rate_control_public_config():
            raise ValueError(f"checkpoint {STATE_KEY} configuration differs")
        refs = extra.get("initial_references")
        log = extra.get("rate_control_log")
        if not isinstance(refs, dict) or not isinstance(log, list):
            raise ValueError(f"checkpoint {STATE_KEY} state is malformed")
        base = {k: v for k, v in checkpoint.items() if k != STATE_KEY}
        super().restore_checkpoint(base)
        self._rc_initial_refs = copy.deepcopy(refs)
        self.rate_control_log = copy.deepcopy(log)

    # -- per-step caps -------------------------------------------------------
    def step_phase_caps(self, dt: float) -> dict[str, tuple[float, float]]:
        rc = self.rate_control
        mode = rc.get("area_model", "A0")
        dt_f = float(dt)
        if not (math.isfinite(dt_f) and dt_f > 0.0):
            raise RuntimeError(f"dt must be finite and positive for rate cap, got {dt!r}")
        t0 = float(self.time_s)
        if not math.isfinite(t0):
            raise RuntimeError(f"non-finite model time for rate cap: {t0!r}")
        lc = rc["local_conversion"]
        ld = rc["local_diffusion"]
        pending_refs: dict[str, dict[str, float]] = {}
        caps: dict[str, tuple[float, float]] = {}
        rows: list[dict[str, Any]] = []

        def get_reference(domain: str, *, stored: float, cap_kg: float,
                          r_out: float) -> dict[str, float]:
            ref = self._rc_initial_refs.get(domain)
            if ref is None:
                ref = pending_refs.get(domain)
            if ref is None:
                if not (math.isfinite(cap_kg) and cap_kg > 0.0):
                    raise RuntimeError(
                        f"invalid shell capacity for {domain}: {cap_kg!r}")
                if not (math.isfinite(r_out) and r_out > 0.0):
                    raise RuntimeError(
                        f"invalid outer face radius for {domain}: {r_out!r}")
                area0 = (allocated[domain] / cap_kg if allocated else
                         4.0 * math.pi * r_out * r_out * rc["area_roughness"] / cap_kg)
                if not (math.isfinite(area0) and (area0 > 0.0 or (area0 == 0.0 and stored == 0.0))):
                    raise RuntimeError(
                        f"invalid initial specific area for {domain}: {area0!r}")
                m0 = float(stored) * float(cap_kg)
                if not (math.isfinite(m0) and m0 >= 0.0):
                    raise RuntimeError(
                        f"invalid initial per-particle Hematite inventory for "
                        f"{domain}: {m0!r}")
                ref = {
                    "n0_mol_per_kgw": float(stored),
                    "cap0_kg_water_per_particle": float(cap_kg),
                    "r_out0_m": float(r_out),
                    "A0_m2_per_kgw": float(area0),
                    "M0_mol_per_particle": float(m0),
                }
                pending_refs[domain] = ref
            return ref

        def conversion_factor(x: float) -> float:
            if not lc["enabled"]:
                return 1.0
            return 1.0 / (1.0 + (x / lc["x_star"]) ** lc["exponent"])

        def diffusion_factor(delta: float) -> float:
            if not ld["enabled"]:
                return 1.0
            return 1.0 / (
                1.0 + rc["k0_mol_m2_s"] * delta
                / (ld["D_layer_m2_s"] * ld["c_ref_mol_m3"]))

        for item in self.classes:
            faces = item["geometry"].faces_m
            allocated = {}
            if rc.get("initial_area_allocation") == "grain_by_moles" and not self._rc_initial_refs:
                mol = {str(s.domain): areas.inventory(float(phase_amounts(s.raw).get("Hematite", 0.0)),
                                                      float(cap))
                       for s, cap in zip(item["states"], item["capacities"], strict=True)}
                allocated = areas.grain_allocation(mol, float(faces[-1]), rc["area_roughness"])
            for k, state in enumerate(item["states"]):
                domain = str(state.domain)
                phases = phase_amounts(state.raw)
                stored = float(phases.get("Hematite", 0.0))
                if not math.isfinite(stored) or stored < 0.0:
                    raise RuntimeError(
                        f"invalid stored Hematite amount: {domain} {stored!r}")
                if k >= len(item["capacities"]) or k + 1 >= len(faces):
                    raise RuntimeError(
                        f"missing capacity/outer face for {domain} shell {k}")
                cap_kg = float(item["capacities"][k])
                if not (math.isfinite(cap_kg) and cap_kg > 0.0):
                    raise RuntimeError(
                        f"invalid current shell capacity for {domain}: {cap_kg!r}")
                r_out = float(faces[k + 1])
                ref = get_reference(domain, stored=stored, cap_kg=cap_kg,
                                    r_out=r_out)
                n0 = float(ref["n0_mol_per_kgw"])
                cap0 = float(ref["cap0_kg_water_per_particle"])
                r_out0 = float(ref["r_out0_m"])
                area0 = float(ref["A0_m2_per_kgw"])
                m0 = float(ref["M0_mol_per_particle"])
                if stored == 0.0:
                    if m0 > 0.0:
                        f_raw = 0.0
                        f_val = 0.0
                        conversion = 1.0
                        delta_layer = r_out0 if ld["enabled"] else 0.0
                        d_conv = conversion_factor(1.0)
                        d_diff = diffusion_factor(delta_layer)
                    else:
                        f_raw = None
                        f_val = 0.0
                        conversion = None
                        delta_layer = None
                        d_conv = 1.0
                        d_diff = 1.0
                    caps[domain] = (0.0, 0.0)
                    rows.append({
                        "domain": domain, "shell_index": int(k),
                        "stored_mol_per_kgw": 0.0,
                        "n0_mol_per_kgw": n0,
                        "cap_kg_water_per_particle": cap_kg,
                        "cap0_kg_water_per_particle": cap0,
                        "r_out0_m": r_out0,
                        "A0_m2_per_kgw": area0,
                        "area_now_m2_per_kgw": 0.0,
                        "ratio_n_over_n0": (0.0 if n0 > 0.0 else None),
                        "M_mol_per_particle": 0.0,
                        "M0_mol_per_particle": m0,
                        "f_raw": f_raw,
                        "f": f_val,
                        "over_initial": False,
                        "zero_inventory": True,
                        "conversion": conversion,
                        "d_conv": float(d_conv),
                        "delta_layer_m": delta_layer,
                        "d_diff": float(d_diff),
                        "u": 0.0,
                        "SI_Hematite": None, "pH": None,
                        "pH_factor": 1.0,
                        "k_eff_mol_m2_s": 0.0,
                        "permitted_mol_per_kgw": 0.0,
                        "permitted_fraction_of_stored": 0.0,
                    })
                    continue
                if not (n0 > 0.0) or not (m0 > 0.0):
                    raise RuntimeError(
                        f"Hematite is present in domain {domain} (stored={stored}) "
                        "but its frozen initial reference n0 or M0 is zero; the "
                        "dissolution law has no initial surface/conversion reference")
                ratio = stored / n0
                accessible = (areas.exposure(phases, self.molar_volumes_m3_per_mol)
                              if mode == "A3" else 1.0)
                area_now = areas.specific_area(
                    mode, initial_m2_kg=area0, capacity0_kg=cap0, capacity_kg=cap_kg,
                    stored_mol_kg=stored, stored0_mol_kg=n0, radius_m=r_out,
                    roughness=rc["area_roughness"], accessible=accessible)
                # Conserved per-particle inventory state variable.
                inventory = stored * cap_kg
                if not (math.isfinite(inventory) and inventory >= 0.0):
                    raise RuntimeError(
                        f"invalid per-particle Hematite inventory for {domain}: "
                        f"{inventory!r}")
                f_raw = inventory / m0
                if not math.isfinite(f_raw):
                    raise RuntimeError(
                        f"non-finite fractional inventory for {domain}: {f_raw!r}")
                over_initial = bool(f_raw > 1.0)
                f_val = min(1.0, max(0.0, f_raw))
                conversion = 1.0 - f_val
                d_conv = conversion_factor(conversion)
                delta_layer = 0.0
                if ld["enabled"]:
                    delta_layer = r_out0 * (1.0 - f_val ** (1.0 / 3.0))
                d_diff = diffusion_factor(delta_layer)
                si_value = _require_diag_float(state, "SI_Hematite", domain)
                if si_value >= 0.0:
                    u = 0.0
                else:
                    sat = 10.0 ** si_value if si_value > -308.0 else 0.0
                    u = min(1.0, max(0.0, 1.0 - sat))
                if not math.isfinite(u):
                    raise RuntimeError(
                        f"invalid saturation factor u for {domain}: SI={si_value!r}")
                ph_value = _require_diag_float(state, "pH", domain)
                if rc.get("pH_mode") == "pk2004_acid_neutral_relative_v1":
                    c_pH = pk2004_relative_ph_factor(ph_value)
                elif rc["pH_exponent"] != 0.0:
                    exponent = rc["pH_exponent"] * (rc["pH_ref"] - ph_value)
                    if not math.isfinite(exponent):
                        raise RuntimeError(
                            f"non-finite pH exponent for {domain}: {exponent!r}")
                    if exponent > 300.0:
                        raise RuntimeError(
                            f"pH factor overflow for {domain}: exponent={exponent!r}")
                    c_pH = 10.0 ** exponent if exponent > -323.0 else 0.0
                else:
                    c_pH = 1.0
                if not (math.isfinite(c_pH) and c_pH >= 0.0):
                    raise RuntimeError(
                        f"invalid pH factor for {domain}: {c_pH!r}")
                k_eff = (rc["k0_mol_m2_s"] * d_conv * d_diff * c_pH)
                if not (math.isfinite(k_eff) and k_eff >= 0.0):
                    raise RuntimeError(
                        f"invalid effective rate constant for {domain}: {k_eff!r}")
                if mode == "A2":
                    permitted = min(stored, area_now * k_eff * u * dt_f)
                else:
                    permitted = permitted_amount(stored, area_now * k_eff, u, dt_f)
                if not (math.isfinite(permitted) and 0.0 <= permitted <= stored + 1e-6 * max(1.0, stored)):
                    raise RuntimeError(
                        f"invalid permitted amount for {domain}: {permitted!r} "
                        f"(stored={stored})")
                permitted = min(stored, max(0.0, float(permitted)))
                caps[domain] = (float(stored), float(permitted))
                rows.append({
                    "domain": domain, "shell_index": int(k),
                    "stored_mol_per_kgw": float(stored),
                    "n0_mol_per_kgw": n0,
                    "cap_kg_water_per_particle": cap_kg,
                    "cap0_kg_water_per_particle": cap0,
                    "r_out0_m": r_out0,
                    "A0_m2_per_kgw": area0,
                    "area_now_m2_per_kgw": float(area_now),
                    **({"exposed_fraction": accessible} if mode == "A3" else {}),
                    "ratio_n_over_n0": float(ratio),
                    "M_mol_per_particle": float(inventory),
                    "M0_mol_per_particle": m0,
                    "f_raw": float(f_raw),
                    "f": float(f_val),
                    "over_initial": over_initial,
                    "zero_inventory": False,
                    "conversion": float(conversion),
                    "d_conv": float(d_conv),
                    "delta_layer_m": float(delta_layer),
                    "d_diff": float(d_diff),
                    "SI_Hematite": float(si_value), "u": float(u),
                    "pH": float(ph_value), "pH_factor": float(c_pH),
                    "k_eff_mol_m2_s": float(k_eff),
                    "permitted_mol_per_kgw": float(permitted),
                    "permitted_fraction_of_stored": float(permitted / stored),
                })

        self._rc_initial_refs.update(pending_refs)
        if "area_model" in rc:
            for row in rows:
                cap = row["cap_kg_water_per_particle"]
                row.update(area_proxy_m2=row["area_now_m2_per_kgw"] * cap,
                           permitted_mol_per_particle=row["permitted_mol_per_kgw"] * cap,
                           net_progress=None if row["f_raw"] is None else 1 - row["f_raw"])
        self.rate_control_log.append({
            "schema_version": SCHEMA_VERSION,
            "time_s": t0, "dt_s": dt_f,
            "time_day": t0 / SECONDS_PER_DAY,
            "k0_mol_m2_s": rc["k0_mol_m2_s"],
            "area_roughness": rc["area_roughness"],
            "pH_exponent": rc["pH_exponent"],
            "pH_ref": rc["pH_ref"],
            **({"pH_mode": rc["pH_mode"]} if "pH_mode" in rc else {}),
            "local_conversion": copy.deepcopy(lc),
            "local_diffusion": copy.deepcopy(ld),
            **({"area_model": mode} if "area_model" in rc else {}),
            "area_normalization_control_variable": (areas.MODES[mode] if "area_model" in rc
                else "A_k=A0_k*(stored_k/n0_k)^(2/3), unchanged from rate_control_v2"),
            "shells": rows,
        })
        return caps


__all__ = [
    "SECONDS_PER_DAY", "SCHEMA_VERSION", "METADATA_TYPE", "STATE_KEY",
    "parse_rate_control", "Stage10RateControlledVesselV3",
]
