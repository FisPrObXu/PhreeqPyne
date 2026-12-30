"""Engine-neutral portable chemical inventory view and backend comparison."""
from __future__ import annotations

from hashlib import sha256
from math import fsum, isfinite

from .equilibrium import LocalState

STATE_SCHEMA = "phreeqpyne.engine_neutral_state.v1"
STATE_INTERFACE_CAVEAT = (
    "Synthetic interface verification only: the payload is a portable inventory "
    "view and comparison contract for future backends, not an engine restart token "
    "and not a GEMS3K adapter. No PHREEQC or GEMS3K equilibrium calculation is "
    "performed here, no production entry is replaced, and results are not "
    "experimental validation or fit."
)


def _number(value, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    value = float(value)
    if not isfinite(value) or (nonnegative and value < 0.0):
        raise ValueError(f"{label} must be finite" + (" non-negative" if nonnegative else ""))
    return value


def _mapping(values, label: str, *, nonnegative: bool) -> dict[str, float]:
    if not isinstance(values, dict):
        raise ValueError(f"{label} must be a mapping")
    return {
        str(key): _number(value, f"{label}[{key}]", nonnegative=nonnegative)
        for key, value in sorted(values.items(), key=lambda item: str(item[0]))
    }


def element_totals_from_inventory(
    aqueous_mol: dict[str, float],
    phases_mol: dict[str, float],
    solids: dict[str, dict[str, float]],
) -> dict[str, float]:
    elements = set(aqueous_mol)
    for composition in solids.values():
        elements.update(composition)
    totals = {}
    for element in sorted(elements):
        terms = [aqueous_mol.get(element, 0.0)]
        for phase, moles in phases_mol.items():
            coefficient = solids.get(phase, {}).get(element, 0.0)
            if coefficient:
                terms.append(moles * coefficient)
        totals[element] = fsum(terms)
    return totals


def state_to_payload(state: LocalState) -> dict:
    if not isinstance(state, LocalState):
        raise ValueError("state must be a LocalState")
    basis, region = state.basis, state.region
    solids = {
        phase: {element: float(value) for element, value in sorted(composition.items())}
        for phase, composition in sorted(basis.solids.items())
    }
    aqueous = _mapping(dict(region.aqueous_mol), "aqueous_mol", nonnegative=True)
    phases = _mapping(dict(region.phases_mol), "phases_mol", nonnegative=True)
    diagnostics = _mapping(dict(region.diagnostics), "diagnostics", nonnegative=False)
    if set(phases) != set(solids):
        raise ValueError("phase inventory does not match solid basis")
    totals = element_totals_from_inventory(aqueous, phases, solids)
    return {
        "schema": STATE_SCHEMA,
        "basis": {
            "engine": basis.engine,
            "engine_sha256": basis.engine_sha256,
            "database_sha256": basis.database_sha256,
            "solids": solids,
        },
        "region": {
            "name": region.name,
            "temperature_K": float(region.temperature_K),
            "pressure_Pa": float(region.pressure_Pa),
            "water_kg": float(region.water_kg),
            "charge_eq": float(region.charge_eq),
            "radii_m": None if region.radii_m is None else [float(v) for v in region.radii_m],
            "aqueous_mol": aqueous,
            "phases_mol": phases,
            "diagnostics": diagnostics,
        },
        "reference_kg": float(state.reference_kg),
        "element_totals_mol": totals,
        "native_state_sha256": sha256(state.native_state).hexdigest(),
        "native_state_portable": False,
        "caveat": STATE_INTERFACE_CAVEAT,
    }


def validate_payload(payload: dict, *, rel_tol: float = 1e-12) -> dict:
    if not isinstance(payload, dict) or payload.get("schema") != STATE_SCHEMA:
        raise ValueError("unsupported chemical state schema")
    basis = payload.get("basis")
    region = payload.get("region")
    if not isinstance(basis, dict) or not isinstance(region, dict):
        raise ValueError("payload requires basis and region mappings")
    if not isinstance(basis.get("engine"), str) or not basis["engine"]:
        raise ValueError("missing engine name")
    for key in ("engine_sha256", "database_sha256"):
        value = basis.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"invalid {key}")
    solids_raw = basis.get("solids")
    if not isinstance(solids_raw, dict) or not solids_raw:
        raise ValueError("missing solid basis")
    solids = {}
    for phase, composition in solids_raw.items():
        if not isinstance(composition, dict) or not composition:
            raise ValueError("invalid phase composition")
        solids[str(phase)] = {
            str(element): _number(value, f"solids[{phase}][{element}]", nonnegative=True)
            for element, value in composition.items()
        }
    if not isinstance(region.get("name"), str) or not region["name"]:
        raise ValueError("missing region name")
    _number(region.get("temperature_K"), "temperature_K", nonnegative=True)
    _number(region.get("pressure_Pa"), "pressure_Pa", nonnegative=True)
    _number(region.get("water_kg"), "water_kg", nonnegative=True)
    _number(region.get("charge_eq"), "charge_eq")
    _number(payload.get("reference_kg"), "reference_kg", nonnegative=True)
    if payload["reference_kg"] <= 0.0:
        raise ValueError("reference_kg must be positive")
    radii = region.get("radii_m")
    if radii is not None:
        if not isinstance(radii, list) or len(radii) != 2:
            raise ValueError("radii_m must contain two entries")
        low = _number(radii[0], "radii_m[0]", nonnegative=True)
        high = _number(radii[1], "radii_m[1]", nonnegative=True)
        if not low < high:
            raise ValueError("radii_m must increase")
    aqueous = _mapping(region.get("aqueous_mol"), "aqueous_mol", nonnegative=True)
    phases = _mapping(region.get("phases_mol"), "phases_mol", nonnegative=True)
    _mapping(region.get("diagnostics"), "diagnostics", nonnegative=False)
    if not {"H", "O"} <= set(aqueous):
        raise ValueError("aqueous inventory must include H and O")
    if set(phases) != set(solids):
        raise ValueError("phase inventory does not match solid basis")
    reported = _mapping(payload.get("element_totals_mol"), "element_totals_mol",
                        nonnegative=True)
    computed = element_totals_from_inventory(aqueous, phases, solids)
    if set(reported) != set(computed):
        raise ValueError("element total keys do not match inventory")
    for element, expected in computed.items():
        actual = reported[element]
        if abs(actual - expected) > rel_tol * max(abs(expected), 1.0):
            raise ValueError(f"element total mismatch for {element}")
    native_hash = payload.get("native_state_sha256")
    if not isinstance(native_hash, str) or len(native_hash) != 64:
        raise ValueError("invalid native_state_sha256")
    if payload.get("native_state_portable") is not False:
        raise ValueError("native state must be declared non-portable")
    return payload


def _diff_maps(left: dict[str, float], right: dict[str, float]) -> dict[str, dict]:
    result = {}
    for key in sorted(set(left) | set(right)):
        a = left.get(key)
        b = right.get(key)
        delta = None if a is None or b is None else b - a
        relative = (
            None if delta is None or a == 0.0 else delta / abs(a))
        result[key] = {"left": a, "right": b, "delta": delta, "relative_delta": relative}
    return result


def compare_payloads(left: dict, right: dict) -> dict:
    validate_payload(left)
    validate_payload(right)
    lreg, rreg = left["region"], right["region"]
    return {
        "schema": STATE_SCHEMA,
        "same_basis": left["basis"] == right["basis"],
        "left_basis": {
            "engine": left["basis"]["engine"],
            "engine_sha256": left["basis"]["engine_sha256"],
            "database_sha256": left["basis"]["database_sha256"],
        },
        "right_basis": {
            "engine": right["basis"]["engine"],
            "engine_sha256": right["basis"]["engine_sha256"],
            "database_sha256": right["basis"]["database_sha256"],
        },
        "elements": _diff_maps(left["element_totals_mol"], right["element_totals_mol"]),
        "aqueous_mol": _diff_maps(lreg["aqueous_mol"], rreg["aqueous_mol"]),
        "phases_mol": _diff_maps(lreg["phases_mol"], rreg["phases_mol"]),
        "water_kg_delta": rreg["water_kg"] - lreg["water_kg"],
        "charge_eq_delta": rreg["charge_eq"] - lreg["charge_eq"],
        "temperature_K_delta": rreg["temperature_K"] - lreg["temperature_K"],
        "pressure_Pa_delta": rreg["pressure_Pa"] - lreg["pressure_Pa"],
        "diagnostics": _diff_maps(lreg["diagnostics"], rreg["diagnostics"]),
        "native_state_sha256_same": (
            left["native_state_sha256"] == right["native_state_sha256"]),
        "native_state_not_compared": True,
        "caveat": STATE_INTERFACE_CAVEAT,
    }
