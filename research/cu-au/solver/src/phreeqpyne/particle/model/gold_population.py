"""Versioned sectional gold particle population model (synthetic, default off).

This module is a standalone numerical model for the section 4.4 gold particle
population analysis.  It does not alter the reactive-transport chemistry
kernel or any existing disabled/default-off trajectory.  A scenario must carry
the explicit versioned schema and ``enabled=True`` before a population object
can be constructed.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from math import isfinite, pi
from typing import Any

import numpy as np

SCHEMA_VERSION = "gold_population_sectional_v1"
CHECKPOINT_SCHEMA_VERSION = "gold_population_sectional_v1_checkpoint"
METADATA_TYPE = SCHEMA_VERSION

GOLD_MOLAR_MASS_G_PER_MOL = 196.96657
GOLD_MOLAR_MASS_KG_PER_MOL = 0.19696657
GOLD_DENSITY_G_CM3 = 19.3
K_BOLTZMANN = 1.380649e-23

GROWTH_LAWS = (
    "area_proportional",
    "mass_proportional",
    "radius_proportional",
    "number_uniform",
)
DISSOLUTION_LAWS = (
    "area_proportional",
    "mass_proportional",
    "radius_proportional",
    "number_uniform",
    "smallest_first",
)
AGGREGATION_KERNELS = ("none", "constant", "brownian")

_CONFIG_KEYS = frozenset({
    "enabled",
    "schema_version",
    "seed_radius_um",
    "nucleation_fraction",
    "growth_law",
    "dissolution_law",
    "aggregation_kernel",
    "aggregation_constant_m3_per_s",
    "sticking_efficiency",
    "effective_volume_m3",
    "temperature_K",
    "viscosity_Pa_s",
    "density_g_cm3",
    "bins_per_decade",
    "max_fractional_loss_per_substep",
    "max_aggregation_substeps",
    "grid_min_mol",
    "grid_max_mol",
    "label",
    "note",
})
_SNAPSHOT_KEYS = frozenset({
    "schema_version",
    "config",
    "grid",
    "boundary",
    "time_s",
    "initialized",
    "cumulative",
    "mass_closure_error_max_mol",
    "steps",
})
_CUMULATIVE_KEYS = frozenset({
    "external_increment_mol",
    "nucleation_mass_mol",
    "nucleation_count",
    "growth_mass_mol",
    "dissolution_mass_mol",
    "aggregation_events",
    "subgrid_routed_mass_mol",
    "subgrid_routed_count",
    "overflow_routed_mass_mol",
    "overflow_routed_count",
})
_BOUNDARY_KEYS = frozenset({
    "subgrid_mass_mol",
    "subgrid_count",
    "overflow_mass_mol",
    "overflow_count",
})

LIMITATIONS = (
    "Synthetic, uncalibrated sectional population model for conditional "
    "sensitivity and data-bound analysis only. Seed radius, nucleation "
    "fraction, growth/dissolution laws, aggregation kernel, effective volume, "
    "temperature and viscosity are scenario assumptions, not measured or "
    "calibrated values. The equivalent sphere diameter is a conditional "
    "geometric quantity, not a measured grain size, detection limit or "
    "nucleation threshold; two-dimensional counts are not three-dimensional "
    "particle numbers. Below-grid and above-grid mass/count are routed to "
    "explicit terminal boundary reservoirs rather than distorting particle "
    "sizes. This module does not establish observable local gold particles."
)


class AggregationStiffError(RuntimeError):
    """Raised when aggregation requires more substeps than configured."""


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if positive and number <= 0.0:
        raise ValueError(f"{name} must be positive")
    if not positive and number < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def mass_mol_from_radius_um(
        radius_um: float, density_g_cm3: float = GOLD_DENSITY_G_CM3) -> float:
    radius = _number(radius_um, "radius_um", positive=True)
    density = _number(density_g_cm3, "density_g_cm3", positive=True)
    r_m = radius * 1.0e-6
    volume_m3 = (4.0 / 3.0) * pi * r_m ** 3
    mass_kg = volume_m3 * density * 1000.0
    return mass_kg / GOLD_MOLAR_MASS_KG_PER_MOL


def radius_um_from_mass_mol(
        mass_mol: float, density_g_cm3: float = GOLD_DENSITY_G_CM3) -> float:
    mass = _number(mass_mol, "mass_mol")
    density = _number(density_g_cm3, "density_g_cm3", positive=True)
    if mass == 0.0:
        return 0.0
    volume_m3 = mass * GOLD_MOLAR_MASS_KG_PER_MOL / (density * 1000.0)
    return ((3.0 * volume_m3) / (4.0 * pi)) ** (1.0 / 3.0) * 1.0e6


@dataclass
class PopulationScenario:
    enabled: bool = False
    schema_version: str = SCHEMA_VERSION
    seed_radius_um: float = 1.0e-3
    nucleation_fraction: float = 0.0
    growth_law: str = "area_proportional"
    dissolution_law: str = "area_proportional"
    aggregation_kernel: str = "none"
    aggregation_constant_m3_per_s: float = 0.0
    sticking_efficiency: float = 1.0
    effective_volume_m3: float = 6.054110842855328e-14
    temperature_K: float = 513.15
    viscosity_Pa_s: float = 1.1e-4
    density_g_cm3: float = GOLD_DENSITY_G_CM3
    bins_per_decade: int = 8
    max_fractional_loss_per_substep: float = 0.2
    max_aggregation_substeps: int = 50000
    grid_min_mol: float | None = None
    grid_max_mol: float | None = None
    label: str = "synthetic_uncalibrated_scenario"
    note: str = "synthetic_uncalibrated_scenario"

    def validate(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be boolean")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {SCHEMA_VERSION!r}")
        if not self.enabled:
            raise ValueError(
                "gold population scenario is disabled; enable it explicitly "
                f"with schema_version={SCHEMA_VERSION!r}")
        seed = _number(self.seed_radius_um, "seed_radius_um", positive=True)
        nucleation = _number(
            self.nucleation_fraction, "nucleation_fraction")
        if nucleation > 1.0:
            raise ValueError("nucleation_fraction must be within [0, 1]")
        if self.growth_law not in GROWTH_LAWS:
            raise ValueError(f"unknown growth_law {self.growth_law!r}")
        if self.dissolution_law not in DISSOLUTION_LAWS:
            raise ValueError(
                f"unknown dissolution_law {self.dissolution_law!r}")
        if self.aggregation_kernel not in AGGREGATION_KERNELS:
            raise ValueError(
                f"unknown aggregation_kernel {self.aggregation_kernel!r}")
        constant = _number(
            self.aggregation_constant_m3_per_s,
            "aggregation_constant_m3_per_s")
        if self.aggregation_kernel == "constant" and constant < 0.0:
            raise ValueError(
                "aggregation_constant_m3_per_s must be nonnegative")
        sticking = _number(self.sticking_efficiency, "sticking_efficiency")
        if sticking > 1.0:
            raise ValueError("sticking_efficiency must be within [0, 1]")
        _number(self.effective_volume_m3, "effective_volume_m3", positive=True)
        _number(self.temperature_K, "temperature_K", positive=True)
        _number(self.viscosity_Pa_s, "viscosity_Pa_s", positive=True)
        _number(self.density_g_cm3, "density_g_cm3", positive=True)
        _integer(self.bins_per_decade, "bins_per_decade")
        max_loss = _number(
            self.max_fractional_loss_per_substep,
            "max_fractional_loss_per_substep", positive=True)
        if max_loss > 0.5:
            raise ValueError(
                "max_fractional_loss_per_substep must be in (0, 0.5]")
        _integer(self.max_aggregation_substeps,
                 "max_aggregation_substeps")
        if self.grid_min_mol is not None:
            _number(self.grid_min_mol, "grid_min_mol", positive=True)
        if self.grid_max_mol is not None:
            _number(self.grid_max_mol, "grid_max_mol", positive=True)
        _string(self.label, "label")
        _string(self.note, "note")
        if not (seed > 0.0):
            raise ValueError("seed_radius_um must be positive")

    def public_config(self) -> dict[str, Any]:
        self.validate()
        return {
            "enabled": True,
            "schema_version": SCHEMA_VERSION,
            "seed_radius_um": float(self.seed_radius_um),
            "nucleation_fraction": float(self.nucleation_fraction),
            "growth_law": self.growth_law,
            "dissolution_law": self.dissolution_law,
            "aggregation_kernel": self.aggregation_kernel,
            "aggregation_constant_m3_per_s": float(
                self.aggregation_constant_m3_per_s),
            "sticking_efficiency": float(self.sticking_efficiency),
            "effective_volume_m3": float(self.effective_volume_m3),
            "temperature_K": float(self.temperature_K),
            "viscosity_Pa_s": float(self.viscosity_Pa_s),
            "density_g_cm3": float(self.density_g_cm3),
            "bins_per_decade": int(self.bins_per_decade),
            "max_fractional_loss_per_substep": float(
                self.max_fractional_loss_per_substep),
            "max_aggregation_substeps": int(self.max_aggregation_substeps),
            "grid_min_mol": (None if self.grid_min_mol is None
                             else float(self.grid_min_mol)),
            "grid_max_mol": (None if self.grid_max_mol is None
                             else float(self.grid_max_mol)),
            "label": self.label,
            "note": self.note,
        }


def parse_gold_population_config(raw: Any) -> dict[str, Any]:
    """Strictly validate a versioned, explicitly enabled population block."""
    if not isinstance(raw, dict):
        raise ValueError("gold_population block must be an object")
    if raw.get("enabled") is False:
        if set(raw) != {"enabled"}:
            raise ValueError(
                "disabled gold_population block must contain only enabled=false")
        return {
            "enabled": False,
            "schema_version": SCHEMA_VERSION,
            "synthetic": True,
            "calibrated": False,
        }
    if raw.get("enabled") is not True:
        raise ValueError("gold_population.enabled must be boolean")
    unknown = sorted(set(raw) - _CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown gold_population key(s): {unknown}")
    missing = sorted(_CONFIG_KEYS - set(raw))
    if missing:
        raise ValueError(f"gold_population block missing key(s): {missing}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"gold_population.schema_version must be {SCHEMA_VERSION!r}; "
            f"got {raw.get('schema_version')!r}")
    scenario = PopulationScenario(
        enabled=True,
        schema_version=raw["schema_version"],
        seed_radius_um=raw["seed_radius_um"],
        nucleation_fraction=raw["nucleation_fraction"],
        growth_law=raw["growth_law"],
        dissolution_law=raw["dissolution_law"],
        aggregation_kernel=raw["aggregation_kernel"],
        aggregation_constant_m3_per_s=raw["aggregation_constant_m3_per_s"],
        sticking_efficiency=raw["sticking_efficiency"],
        effective_volume_m3=raw["effective_volume_m3"],
        temperature_K=raw["temperature_K"],
        viscosity_Pa_s=raw["viscosity_Pa_s"],
        density_g_cm3=raw["density_g_cm3"],
        bins_per_decade=raw["bins_per_decade"],
        max_fractional_loss_per_substep=raw[
            "max_fractional_loss_per_substep"],
        max_aggregation_substeps=raw["max_aggregation_substeps"],
        grid_min_mol=raw["grid_min_mol"],
        grid_max_mol=raw["grid_max_mol"],
        label=raw["label"],
        note=raw["note"],
    )
    scenario.validate()
    return scenario.public_config()


def scenario_from_config(parsed: dict[str, Any]) -> PopulationScenario:
    if not isinstance(parsed, dict) or parsed.get("enabled") is not True:
        raise ValueError(
            "gold population is disabled; explicit enabled config required")
    if parsed.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("gold population schema mismatch")
    scenario = PopulationScenario(
        enabled=True,
        schema_version=parsed["schema_version"],
        seed_radius_um=parsed["seed_radius_um"],
        nucleation_fraction=parsed["nucleation_fraction"],
        growth_law=parsed["growth_law"],
        dissolution_law=parsed["dissolution_law"],
        aggregation_kernel=parsed["aggregation_kernel"],
        aggregation_constant_m3_per_s=parsed["aggregation_constant_m3_per_s"],
        sticking_efficiency=parsed["sticking_efficiency"],
        effective_volume_m3=parsed["effective_volume_m3"],
        temperature_K=parsed["temperature_K"],
        viscosity_Pa_s=parsed["viscosity_Pa_s"],
        density_g_cm3=parsed["density_g_cm3"],
        bins_per_decade=parsed["bins_per_decade"],
        max_fractional_loss_per_substep=parsed[
            "max_fractional_loss_per_substep"],
        max_aggregation_substeps=parsed["max_aggregation_substeps"],
        grid_min_mol=parsed["grid_min_mol"],
        grid_max_mol=parsed["grid_max_mol"],
        label=parsed["label"],
        note=parsed["note"],
    )
    if scenario.public_config() != parsed:
        raise ValueError("gold population config not canonical")
    return scenario


def population_metadata(parsed: dict[str, Any]) -> dict[str, Any]:
    enabled = parsed.get("enabled") is True
    return {
        "type": METADATA_TYPE,
        "schema_version": SCHEMA_VERSION,
        "enabled": enabled,
        "synthetic": True,
        "calibrated": False,
        "default_off_preserves_history": True,
        "integration_scope": (
            "standalone section 4.4 analysis module; not wired into the "
            "reactive-transport solver, bath_gold_v2, or any reactor "
            "trajectory"),
        "boundary_policy": (
            "below-grid residuals and above-grid aggregates are routed to "
            "explicit terminal subgrid/overflow boundary reservoirs with "
            "conserved mass and count; no particle-size distortion"),
        "limitations": LIMITATIONS,
    }


def _finite_number(value: Any, name: str, *, positive: bool = False,
                   nonnegative: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and number < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return number


class SectionalGoldPopulation:
    """Sectional bin counts per representative grain with conserved boundaries."""

    def __init__(self, scenario: PopulationScenario, *,
                 grid_max_mol: float,
                 grid_min_mol: float | None = None):
        scenario.validate()
        self.scenario = copy.deepcopy(scenario)
        self.seed_mass_mol = mass_mol_from_radius_um(
            self.scenario.seed_radius_um, self.scenario.density_g_cm3)
        max_mass = _finite_number(grid_max_mol, "grid_max_mol", positive=True)
        if max_mass <= self.seed_mass_mol * (1.0 + 1.0e-12):
            raise ValueError("grid_max_mol must exceed seed particle mass")
        min_mass = scenario.grid_min_mol if grid_min_mol is None else grid_min_mol
        if min_mass is None:
            min_mass = min(
                self.seed_mass_mol / 100.0, max_mass * 1.0e-12)
        min_mass = _finite_number(min_mass, "grid_min_mol", positive=True)
        if min_mass >= self.seed_mass_mol:
            raise ValueError("grid_min_mol must be below seed particle mass")
        decades = math.log10(max_mass / min_mass)
        n_nodes = max(
            16, int(math.ceil(decades * self.scenario.bins_per_decade)) + 1)
        self.m_nodes = np.geomspace(min_mass, max_mass, n_nodes)
        self.grid_min_mol = float(min_mass)
        self.grid_max_mol = float(max_mass)
        self.n = np.zeros(n_nodes, dtype=float)
        self.subgrid_mass_mol = 0.0
        self.subgrid_count = 0.0
        self.overflow_mass_mol = 0.0
        self.overflow_count = 0.0
        self.time_s = 0.0
        self.steps: list[dict[str, Any]] = []
        self.cumulative = {key: 0.0 for key in _CUMULATIVE_KEYS}
        self.mass_closure_error_max_mol = 0.0
        self.initialized = False

    @property
    def resolved_count(self) -> float:
        return float(np.sum(self.n))

    @property
    def resolved_mass_mol(self) -> float:
        return float(np.sum(self.n * self.m_nodes))

    @property
    def total_count(self) -> float:
        return self.resolved_count + self.subgrid_count + self.overflow_count

    @property
    def total_mass_mol(self) -> float:
        return (self.resolved_mass_mol + self.subgrid_mass_mol
                + self.overflow_mass_mol)

    def _active_mask(self) -> np.ndarray:
        total = self.resolved_count
        if total <= 0.0:
            return np.zeros_like(self.n, dtype=bool)
        cutoff = max(1.0e-300, total * 1.0e-14)
        return self.n > cutoff

    def _route_parcel(self, target: np.ndarray, count: float,
                      mass_mol: float) -> str:
        """Split a parcel on adjacent nodes or route it to a boundary pool."""
        if not (isfinite(count) and isfinite(mass_mol)):
            raise ValueError("parcel count/mass must be finite")
        if count < 0.0 or mass_mol < 0.0:
            raise ValueError("parcel count/mass must be nonnegative")
        if count == 0.0:
            if mass_mol > 0.0:
                raise ValueError("positive mass with zero parcel count")
            return "empty"
        mean_m = mass_mol / count
        if mean_m < self.grid_min_mol:
            self.subgrid_mass_mol += mass_mol
            self.subgrid_count += count
            self.cumulative["subgrid_routed_mass_mol"] += mass_mol
            self.cumulative["subgrid_routed_count"] += count
            return "subgrid"
        if mean_m > self.grid_max_mol * (1.0 + 1.0e-12):
            self.overflow_mass_mol += mass_mol
            self.overflow_count += count
            self.cumulative["overflow_routed_mass_mol"] += mass_mol
            self.cumulative["overflow_routed_count"] += count
            return "overflow"
        mean_m = min(max(mean_m, self.grid_min_mol), self.grid_max_mol)
        idx = int(np.searchsorted(self.m_nodes, mean_m, side="right") - 1)
        idx = max(0, min(idx, len(self.m_nodes) - 2))
        lo = self.m_nodes[idx]
        hi = self.m_nodes[idx + 1]
        w_hi = (mean_m - lo) / (hi - lo)
        target[idx] += count * (1.0 - w_hi)
        target[idx + 1] += count * w_hi
        return "resolved"

    def initialize_monodisperse(
            self, count_per_grain: float, total_mass_mol: float) -> None:
        if self.initialized:
            raise ValueError("population already initialized")
        count = _number(count_per_grain, "count_per_grain")
        mass = _number(total_mass_mol, "total_mass_mol")
        if (count == 0.0) != (mass == 0.0):
            raise ValueError(
                "count_per_grain and total_mass_mol must both be zero or both positive")
        if mass > 0.0:
            mean_m = mass / count
            if mean_m < self.grid_min_mol * (1.0 - 1.0e-12):
                raise ValueError(
                    "initial mean particle mass is below grid resolution")
            if mean_m > self.grid_max_mol * (1.0 + 1.0e-12):
                raise ValueError(
                    "initial mean particle mass exceeds grid maximum")
        self.n[:] = 0.0
        if mass > 0.0:
            route = self._route_parcel(self.n, count, mass)
            if route != "resolved":
                raise ValueError(
                    "initial particle state must lie inside resolved grid")
        self.initialized = True

    def _weighted_weights(
            self, law: str, active_n: np.ndarray,
            active_m: np.ndarray) -> np.ndarray:
        if law == "area_proportional":
            return active_n * np.power(active_m, 2.0 / 3.0)
        if law == "mass_proportional":
            return active_n * active_m
        if law == "radius_proportional":
            return active_n * np.power(active_m, 1.0 / 3.0)
        if law == "number_uniform":
            return active_n
        raise ValueError(f"no weights for law {law!r}")

    def _dissolution_losses(self, target_mass_mol: float) -> np.ndarray:
        law = self.scenario.dissolution_law
        active = self.n > 0.0
        mass = self.n * self.m_nodes
        losses = np.zeros_like(self.n)
        tolerance = max(
            1.0e-300, 1.0e-15 * max(target_mass_mol, self.resolved_mass_mol))
        if law == "smallest_first":
            remaining = float(target_mass_mol)
            for idx in np.flatnonzero(active):
                if remaining <= 0.0:
                    break
                take = min(float(mass[idx]), remaining)
                losses[idx] = take
                remaining -= take
            if remaining > tolerance:
                raise RuntimeError(
                    "smallest_first dissolution allocation did not close")
        else:
            weights = np.zeros_like(self.n)
            weights[active] = self._weighted_weights(
                law, self.n[active], self.m_nodes[active])
            available = active & (weights > 0.0)
            remaining = float(target_mass_mol)
            while remaining > tolerance and np.any(available):
                total_weights = float(np.sum(weights[available]))
                if total_weights <= 0.0:
                    break
                lam = remaining / total_weights
                saturated = available & (lam * weights >= mass)
                if not np.any(saturated):
                    losses[available] = lam * weights[available]
                    remaining = 0.0
                    break
                losses[saturated] = mass[saturated]
                remaining -= float(np.sum(mass[saturated]))
                available = available & ~saturated
            if remaining > tolerance:
                raise RuntimeError(
                    f"dissolution allocation residual {remaining}")
        diff = float(target_mass_mol) - float(np.sum(losses))
        if diff > 0.0:
            room = mass - losses
            idx = int(np.argmax(room))
            losses[idx] += min(diff, float(room[idx]))
        elif diff < 0.0:
            idx = int(np.argmax(losses))
            losses[idx] = max(0.0, losses[idx] + diff)
        if abs(target_mass_mol - float(np.sum(losses))) > tolerance:
            raise RuntimeError("dissolution allocation could not close mass")
        return losses

    def _aggregation_beta(self, active_m: np.ndarray) -> np.ndarray:
        kernel = self.scenario.aggregation_kernel
        n = len(active_m)
        if kernel == "constant":
            return np.full(
                (n, n), float(self.scenario.aggregation_constant_m3_per_s))
        if kernel == "brownian":
            radius_m = np.array([
                radius_um_from_mass_mol(
                    float(m), self.scenario.density_g_cm3) * 1.0e-6
                for m in active_m
            ])
            prefactor = self.scenario.sticking_efficiency * (
                2.0 * K_BOLTZMANN * self.scenario.temperature_K /
                (3.0 * self.scenario.viscosity_Pa_s))
            return prefactor * (
                (radius_m[:, None] + radius_m[None, :])
                * (1.0 / radius_m[:, None] + 1.0 / radius_m[None, :])
            )
        raise ValueError(f"aggregation kernel not available: {kernel!r}")

    def aggregation_timescale_s(self) -> float | None:
        if (self.scenario.aggregation_kernel == "none"
                or self.resolved_count <= 0.0):
            return None
        active = self._active_mask()
        if not np.any(active):
            return None
        mass_active = self.m_nodes[active]
        count_active = self.n[active]
        beta = self._aggregation_beta(mass_active)
        loss_rate = (beta @ count_active) / self.scenario.effective_volume_m3
        maximum = float(np.max(loss_rate))
        return None if maximum <= 0.0 else 1.0 / maximum

    def _aggregate(self, dt_s: float) -> float:
        if (self.scenario.aggregation_kernel == "none"
                or self.resolved_count <= 0.0):
            return 0.0
        dt_remaining = float(dt_s)
        total_events = 0.0
        mass_before = self.total_mass_mol
        count_before = self.total_count
        substeps = 0
        while dt_remaining > 1.0e-15 and self.resolved_count > 0.0:
            active_idx = np.flatnonzero(self._active_mask())
            if len(active_idx) == 0:
                break
            mass_active = self.m_nodes[active_idx]
            count_active = self.n[active_idx]
            beta = self._aggregation_beta(mass_active)
            loss_rate = (
                beta @ count_active) / self.scenario.effective_volume_m3
            lam_max = float(np.max(loss_rate))
            if lam_max <= 0.0:
                break
            dt_sub = min(
                dt_remaining,
                self.scenario.max_fractional_loss_per_substep / lam_max)
            if substeps >= self.scenario.max_aggregation_substeps:
                raise AggregationStiffError(
                    f"aggregation needs more than "
                    f"{self.scenario.max_aggregation_substeps} substeps; "
                    f"timescale_s={1.0 / lam_max:.3e}, "
                    f"remaining_dt_s={dt_remaining:.3e}")
            events = beta * np.outer(count_active, count_active) * (
                dt_sub / self.scenario.effective_volume_m3)
            rows, cols = np.triu_indices(len(active_idx))
            event_values = events[rows, cols].copy()
            diagonal = rows == cols
            event_values[diagonal] *= 0.5
            positive = event_values > 0.0
            if not np.any(positive):
                dt_remaining -= dt_sub
                substeps += 1
                continue
            i_idx = rows[positive]
            j_idx = cols[positive]
            ev = event_values[positive]
            removal_active = np.zeros_like(count_active)
            np.add.at(removal_active, i_idx, ev)
            np.add.at(removal_active, j_idx, ev)
            merge_mass = mass_active[i_idx] + mass_active[j_idx]
            new_n = self.n.copy()
            new_n[active_idx] -= removal_active
            grid_top = self.grid_max_mol
            overflow = merge_mass > grid_top * (1.0 + 1.0e-12)
            if np.any(~overflow):
                mass_in = np.minimum(merge_mass[~overflow], grid_top)
                events_in = ev[~overflow]
                bin_index = np.searchsorted(
                    self.m_nodes, mass_in, side="right") - 1
                bin_index = np.clip(bin_index, 0, len(self.m_nodes) - 2)
                lo = self.m_nodes[bin_index]
                hi = self.m_nodes[bin_index + 1]
                w_hi = (mass_in - lo) / (hi - lo)
                np.add.at(new_n, bin_index, events_in * (1.0 - w_hi))
                np.add.at(new_n, bin_index + 1, events_in * w_hi)
            if np.any(overflow):
                mass_over = merge_mass[overflow]
                events_over = ev[overflow]
                routed_mass = float(np.sum(mass_over * events_over))
                routed_count = float(np.sum(events_over))
                self.overflow_mass_mol += routed_mass
                self.overflow_count += routed_count
                self.cumulative["overflow_routed_mass_mol"] += routed_mass
                self.cumulative["overflow_routed_count"] += routed_count
            minimum_new = float(np.min(new_n))
            if minimum_new < -1.0e-10 * max(1.0, self.resolved_count):
                raise RuntimeError(
                    f"negative particle count after aggregation: {minimum_new}")
            new_n = np.maximum(new_n, 0.0)
            self.n = new_n
            total_events += float(np.sum(ev))
            dt_remaining -= dt_sub
            substeps += 1
        mass_after = self.total_mass_mol
        count_after = self.total_count
        mass_scale = max(abs(mass_before), abs(mass_after), 1.0e-30)
        count_scale = max(abs(count_before), abs(count_after), 1.0)
        if abs(mass_after - mass_before) > 1.0e-10 * mass_scale:
            raise RuntimeError(
                f"aggregation mass closure error "
                f"{mass_after - mass_before} for scale {mass_scale}")
        count_loss = count_before - count_after
        if abs(count_loss - total_events) > 1.0e-10 * count_scale:
            raise RuntimeError(
                f"aggregation count closure error "
                f"{count_loss - total_events} for scale {count_scale}")
        self.cumulative["aggregation_events"] += total_events
        return total_events

    def _snapshot_state(self) -> dict[str, Any]:
        return {
            "n": self.n.copy(),
            "subgrid_mass_mol": self.subgrid_mass_mol,
            "subgrid_count": self.subgrid_count,
            "overflow_mass_mol": self.overflow_mass_mol,
            "overflow_count": self.overflow_count,
            "time_s": self.time_s,
            "steps_length": len(self.steps),
            "cumulative": dict(self.cumulative),
            "mass_closure_error_max_mol": self.mass_closure_error_max_mol,
            "initialized": self.initialized,
        }

    def _restore_state(self, state: dict[str, Any]) -> None:
        self.n = state["n"].copy()
        self.subgrid_mass_mol = state["subgrid_mass_mol"]
        self.subgrid_count = state["subgrid_count"]
        self.overflow_mass_mol = state["overflow_mass_mol"]
        self.overflow_count = state["overflow_count"]
        self.time_s = state["time_s"]
        del self.steps[state["steps_length"]:]
        self.cumulative = dict(state["cumulative"])
        self.mass_closure_error_max_mol = state["mass_closure_error_max_mol"]
        self.initialized = state["initialized"]

    def apply_mass_increment(self, delta_mol: float, dt_s: float) -> dict[str, Any]:
        delta = _finite_number(delta_mol, "delta_mol", nonnegative=False)
        dt = _finite_number(dt_s, "dt_s", positive=True)
        if not self.initialized and delta < 0.0:
            raise ValueError(
                "cannot dissolve before population initialization")
        state_before = self._snapshot_state()
        if not self.initialized:
            self.initialized = True
        try:
            return self._apply_mass_increment_inner(delta, dt)
        except Exception:
            self._restore_state(state_before)
            raise

    def _apply_mass_increment_inner(
            self, delta: float, dt: float) -> dict[str, Any]:
        mass_before = self.total_mass_mol
        count_before = self.total_count
        nucleation_mass = 0.0
        growth_mass = 0.0
        dissolution_mass = 0.0
        first_seed = False
        if delta > 0.0:
            if self.resolved_count <= 0.0:
                nucleation_mass = delta
                first_seed = True
            else:
                nucleation_mass = self.scenario.nucleation_fraction * delta
                growth_mass = delta - nucleation_mass
            new_n = self.n.copy()
            if growth_mass > 0.0:
                active = self._active_mask()
                if not np.any(active):
                    active = self.n > 0.0
                active_idx = np.flatnonzero(active)
                active_mass = self.m_nodes[active_idx]
                active_count = self.n[active_idx]
                weights = self._weighted_weights(
                    self.scenario.growth_law, active_count, active_mass)
                weight_sum = float(np.sum(weights))
                if weight_sum <= 0.0:
                    raise RuntimeError("growth weights sum to zero")
                delta_masses = float(growth_mass) * weights / weight_sum
                new_n[active_idx] = 0.0
                for idx, delta_mass in zip(active_idx, delta_masses):
                    new_mass = (
                        float(self.n[idx]) * float(self.m_nodes[idx])
                        + float(delta_mass))
                    self._route_parcel(
                        new_n, float(self.n[idx]), new_mass)
            if nucleation_mass > 0.0:
                new_count = nucleation_mass / self.seed_mass_mol
                self._route_parcel(new_n, new_count, nucleation_mass)
            self.n = new_n
            self.cumulative["external_increment_mol"] += delta
            self.cumulative["nucleation_mass_mol"] += nucleation_mass
            self.cumulative["growth_mass_mol"] += growth_mass
            self.cumulative["nucleation_count"] += (
                nucleation_mass / self.seed_mass_mol
                if nucleation_mass > 0.0 else 0.0)
        elif delta < 0.0:
            dissolution_mass = -delta
            resolved_mass = self.resolved_mass_mol
            if dissolution_mass > resolved_mass * (1.0 + 1.0e-12):
                raise ValueError(
                    f"dissolution magnitude {dissolution_mass} exceeds "
                    f"resolved grid solid Au {resolved_mass}; terminal "
                    "subgrid/overflow boundary reservoirs are not reactive")
            if dissolution_mass > resolved_mass:
                dissolution_mass = resolved_mass
            losses = self._dissolution_losses(dissolution_mass)
            new_n = np.zeros_like(self.n)
            for idx in np.flatnonzero(self.n > 0.0):
                count_i = float(self.n[idx])
                mass_i = count_i * float(self.m_nodes[idx])
                loss_i = float(losses[idx])
                residual = max(0.0, mass_i - loss_i)
                if residual > 0.0:
                    self._route_parcel(new_n, count_i, residual)
            self.n = new_n
            self.cumulative["external_increment_mol"] -= dissolution_mass
            self.cumulative["dissolution_mass_mol"] += dissolution_mass
        self.time_s += dt
        aggregation_events = self._aggregate(dt)
        mass_after = self.total_mass_mol
        expected_mass = mass_before + delta
        closure_error = mass_after - expected_mass
        self.mass_closure_error_max_mol = max(
            self.mass_closure_error_max_mol, abs(closure_error))
        scale = max(abs(mass_after), abs(expected_mass), 1.0e-30)
        if abs(closure_error) > 1.0e-11 * scale:
            raise RuntimeError(
                f"post-step mass closure error {closure_error} "
                f"for scale {scale}")
        count_after = self.total_count
        record: dict[str, Any] = {
            "time_s": self.time_s,
            "dt_s": dt,
            "delta_mol": delta,
            "total_mass_mol": mass_after,
            "total_count_per_grain": count_after,
            "resolved_mass_mol": self.resolved_mass_mol,
            "resolved_count_per_grain": self.resolved_count,
            "nucleation_mass_mol": nucleation_mass,
            "growth_mass_mol": growth_mass,
            "dissolution_mass_mol": dissolution_mass,
            "aggregation_events": aggregation_events,
            "first_seed_step": first_seed,
            "count_change": count_after - count_before,
            "mass_closure_error_mol": closure_error,
        }
        record.update(self.state_diagnostics())
        self.steps.append(record)
        return record

    def state_diagnostics(self) -> dict[str, Any]:
        resolved_count = self.resolved_count
        total_count = self.total_count
        total_mass = self.total_mass_mol
        volume_total_um3 = (
            total_mass * GOLD_MOLAR_MASS_KG_PER_MOL
            / (self.scenario.density_g_cm3 * 1000.0) * 1.0e18
        )
        d_equiv_all = (
            (6.0 * volume_total_um3 / (pi * total_count)) ** (1.0 / 3.0)
            if total_count > 0.0 and total_mass > 0.0 else 0.0
        )
        boundary = {
            "subgrid_mass_mol": self.subgrid_mass_mol,
            "subgrid_count": self.subgrid_count,
            "overflow_mass_mol": self.overflow_mass_mol,
            "overflow_count": self.overflow_count,
        }
        if resolved_count <= 0.0 or self.resolved_mass_mol <= 0.0:
            diagnostics = {
                "occupied_bins": 0,
                "d_equiv_um": 0.0,
                "d_equiv_all_tracked_um": float(d_equiv_all),
                "d_number_mean_um": 0.0,
                "d_volume_weighted_mean_um": 0.0,
                "d_volume_p10_um": 0.0,
                "d_volume_p50_um": 0.0,
                "d_volume_p90_um": 0.0,
                "d_min_occupied_um": 0.0,
                "d_max_occupied_um": 0.0,
                "d_number_relative_std": 0.0,
                "au_particle_volume_um3_per_grain": float(volume_total_um3),
            }
            diagnostics.update(boundary)
            return diagnostics
        active = self._active_mask()
        mass_active = self.m_nodes[active]
        count_active = self.n[active]
        diameter_active = 2.0 * np.array([
            radius_um_from_mass_mol(
                float(mass), self.scenario.density_g_cm3)
            for mass in mass_active
        ])
        resolved_volume_um3 = (
            self.resolved_mass_mol * GOLD_MOLAR_MASS_KG_PER_MOL
            / (self.scenario.density_g_cm3 * 1000.0) * 1.0e18
        )
        d_equiv = (6.0 * resolved_volume_um3 / (
            pi * resolved_count)) ** (1.0 / 3.0)
        number_mean = float(
            np.sum(count_active * diameter_active) / resolved_count)
        volume_weights = count_active * np.power(diameter_active, 3.0)
        volume_sum = float(np.sum(volume_weights))
        volume_weighted = (
            float(np.sum(volume_weights * diameter_active) / volume_sum)
            if volume_sum > 0.0 else 0.0)
        cdf = (
            np.cumsum(volume_weights) / volume_sum
            if volume_sum > 0.0 else np.zeros_like(volume_weights))

        def weighted_quantile(q: float) -> float:
            if volume_sum <= 0.0:
                return 0.0
            index = int(np.searchsorted(cdf, q, side="left"))
            index = min(index, len(diameter_active) - 1)
            return float(diameter_active[index])

        standard_deviation = float(np.sqrt(
            np.sum(count_active * (diameter_active - number_mean) ** 2)
            / resolved_count))
        diagnostics = {
            "occupied_bins": int(len(diameter_active)),
            "d_equiv_um": float(d_equiv),
            "d_equiv_all_tracked_um": float(d_equiv_all),
            "d_number_mean_um": number_mean,
            "d_volume_weighted_mean_um": volume_weighted,
            "d_volume_p10_um": weighted_quantile(0.10),
            "d_volume_p50_um": weighted_quantile(0.50),
            "d_volume_p90_um": weighted_quantile(0.90),
            "d_min_occupied_um": float(np.min(diameter_active)),
            "d_max_occupied_um": float(np.max(diameter_active)),
            "d_number_relative_std": (
                0.0 if number_mean <= 0.0
                else standard_deviation / number_mean),
            "au_particle_volume_um3_per_grain": float(volume_total_um3),
        }
        diagnostics.update(boundary)
        return diagnostics

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "synthetic": True,
            "calibrated": False,
            "limitations": LIMITATIONS,
            "scenario": asdict(self.scenario),
            "grid_nodes": int(len(self.m_nodes)),
            "grid_min_mol": self.grid_min_mol,
            "grid_max_mol": self.grid_max_mol,
            "seed_mass_mol": self.seed_mass_mol,
            "time_s": self.time_s,
            "total_mass_mol": self.total_mass_mol,
            "total_count_per_grain": self.total_count,
            "resolved_mass_mol": self.resolved_mass_mol,
            "resolved_count_per_grain": self.resolved_count,
            "boundary": {
                "subgrid_mass_mol": self.subgrid_mass_mol,
                "subgrid_count": self.subgrid_count,
                "overflow_mass_mol": self.overflow_mass_mol,
                "overflow_count": self.overflow_count,
            },
            "cumulative": dict(self.cumulative),
            "mass_closure_error_max_mol": self.mass_closure_error_max_mol,
            "state": self.state_diagnostics(),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable, config-validated snapshot."""
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "config": self.scenario.public_config(),
            "grid": {
                "grid_min_mol": self.grid_min_mol,
                "grid_max_mol": self.grid_max_mol,
                "nodes": [float(value) for value in self.m_nodes],
                "counts": [float(value) for value in self.n],
            },
            "boundary": {
                "subgrid_mass_mol": float(self.subgrid_mass_mol),
                "subgrid_count": float(self.subgrid_count),
                "overflow_mass_mol": float(self.overflow_mass_mol),
                "overflow_count": float(self.overflow_count),
            },
            "time_s": float(self.time_s),
            "initialized": bool(self.initialized),
            "cumulative": {
                key: float(value) for key, value in self.cumulative.items()},
            "mass_closure_error_max_mol": float(
                self.mass_closure_error_max_mol),
            "steps": copy.deepcopy(self.steps),
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restore an exact snapshot after strict schema/config validation."""
        if not isinstance(snapshot, dict):
            raise ValueError("snapshot must be an object")
        unknown = sorted(set(snapshot) - _SNAPSHOT_KEYS)
        if unknown:
            raise ValueError(f"unknown snapshot key(s): {unknown}")
        missing = sorted(_SNAPSHOT_KEYS - set(snapshot))
        if missing:
            raise ValueError(f"snapshot missing key(s): {missing}")
        if snapshot.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("snapshot schema_version mismatch")
        config = snapshot.get("config")
        if config != self.scenario.public_config():
            raise ValueError("snapshot configuration differs from scenario")
        grid = snapshot.get("grid")
        if not isinstance(grid, dict) or set(grid) != {
                "grid_min_mol", "grid_max_mol", "nodes", "counts"}:
            raise ValueError("snapshot grid block is invalid")
        grid_min = _finite_number(
            grid["grid_min_mol"], "snapshot grid_min_mol", positive=True)
        grid_max = _finite_number(
            grid["grid_max_mol"], "snapshot grid_max_mol", positive=True)
        if abs(grid_min - self.grid_min_mol) > 1.0e-13 * max(
                abs(self.grid_min_mol), 1.0e-300):
            raise ValueError("snapshot grid_min_mol differs")
        if abs(grid_max - self.grid_max_mol) > 1.0e-13 * max(
                abs(self.grid_max_mol), 1.0e-300):
            raise ValueError("snapshot grid_max_mol differs")
        nodes_raw = grid["nodes"]
        counts_raw = grid["counts"]
        if not isinstance(nodes_raw, list) or not isinstance(counts_raw, list):
            raise ValueError("snapshot grid nodes/counts must be lists")
        if len(nodes_raw) != len(self.m_nodes) or len(counts_raw) != len(self.n):
            raise ValueError("snapshot grid shape mismatch")
        nodes = np.array([
            _finite_number(value, "snapshot node", positive=True)
            for value in nodes_raw], dtype=float)
        counts = np.array([
            _finite_number(value, "snapshot count")
            for value in counts_raw], dtype=float)
        if not np.allclose(nodes, self.m_nodes, rtol=1.0e-13, atol=0.0):
            raise ValueError("snapshot grid nodes differ from configured grid")
        boundary = snapshot.get("boundary")
        if not isinstance(boundary, dict) or set(boundary) != _BOUNDARY_KEYS:
            raise ValueError("snapshot boundary block is invalid")
        boundary_values = {
            key: _finite_number(boundary[key], f"snapshot boundary {key}")
            for key in _BOUNDARY_KEYS
        }
        cumulative_raw = snapshot.get("cumulative")
        if (not isinstance(cumulative_raw, dict)
                or set(cumulative_raw) != _CUMULATIVE_KEYS):
            raise ValueError("snapshot cumulative block is invalid")
        cumulative = {
            key: _finite_number(cumulative_raw[key], f"snapshot cumulative {key}")
            for key in _CUMULATIVE_KEYS
        }
        time_s = _finite_number(snapshot.get("time_s"), "snapshot time_s")
        initialized = snapshot.get("initialized")
        if type(initialized) is not bool:
            raise ValueError("snapshot initialized must be boolean")
        closure_error = _finite_number(
            snapshot.get("mass_closure_error_max_mol"),
            "snapshot mass_closure_error_max_mol")
        steps = snapshot.get("steps")
        if not isinstance(steps, list):
            raise ValueError("snapshot steps must be a list")
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("snapshot step must be an object")
        self.n = counts
        self.subgrid_mass_mol = boundary_values["subgrid_mass_mol"]
        self.subgrid_count = boundary_values["subgrid_count"]
        self.overflow_mass_mol = boundary_values["overflow_mass_mol"]
        self.overflow_count = boundary_values["overflow_count"]
        self.time_s = time_s
        self.initialized = initialized
        self.cumulative = cumulative
        self.mass_closure_error_max_mol = closure_error
        self.steps = copy.deepcopy(steps)

    @classmethod
    def from_snapshot(
            cls, snapshot: dict[str, Any], scenario: PopulationScenario, *,
            grid_max_mol: float, grid_min_mol: float | None = None
    ) -> "SectionalGoldPopulation":
        population = cls(
            scenario, grid_max_mol=grid_max_mol, grid_min_mol=grid_min_mol)
        population.restore(snapshot)
        return population


def run_mass_forcing(
        time_s: np.ndarray, solid_mol_per_grain: np.ndarray,
        scenario: PopulationScenario, *,
        grid_max_mol: float | None = None,
        grid_min_mol: float | None = None
) -> tuple[SectionalGoldPopulation, list[dict[str, Any]]]:
    times = np.asarray(time_s, dtype=float)
    solid = np.asarray(solid_mol_per_grain, dtype=float)
    if times.ndim != 1 or solid.ndim != 1 or len(times) != len(solid):
        raise ValueError("time and solid arrays must be equal-length 1-D")
    if len(times) < 2:
        raise ValueError("at least two time points required")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(solid)):
        raise ValueError("time and solid must be finite")
    if times[0] != 0.0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("time_s must start at 0 and strictly increase")
    if solid[0] != 0.0:
        raise ValueError("this driver expects zero initial solid Au")
    if np.any(solid < 0.0):
        raise ValueError("solid Au must be nonnegative")
    if grid_max_mol is None:
        seed_mass = mass_mol_from_radius_um(
            scenario.seed_radius_um, scenario.density_g_cm3)
        grid_max_mol = max(float(np.max(solid)) * 1.25, seed_mass * 1.25)
    population = SectionalGoldPopulation(
        scenario, grid_max_mol=grid_max_mol, grid_min_mol=grid_min_mol)
    history: list[dict[str, Any]] = []
    for index in range(1, len(times)):
        dt = float(times[index] - times[index - 1])
        delta = float(solid[index] - solid[index - 1])
        history.append(population.apply_mass_increment(delta, dt))
    return population, history
