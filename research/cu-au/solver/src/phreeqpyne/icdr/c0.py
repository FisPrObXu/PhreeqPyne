"""C0: two-way coupled finite bath / mineral reaction / transport acceptance case.

What makes C0 different from Case A
-----------------------------------
Case A is a single scenario.  C0 is a *controlled set* of four runs that share one
geometry, one initial inventory, one step sequence and one physical end time, and
differ only in which coupling channel is active:

======  ======================  =========================  ======================
name    boundary                mineral reaction           transport
======  ======================  =========================  ======================
C0      finite bath (reactive)  yes                        yes
C0-T0   finite bath (reactive)  yes                        no (D_eff = 0)
C0-R0   finite bath (inert)     no                         yes
C0-BF   fixed bath composition  yes                        yes
======  ======================  =========================  ======================

C0-T0 isolates the chemistry, C0-R0 isolates the transport, and C0-BF removes the
feedback of the boundary layer on the particle.  The difference between C0 and
each of them is the measured contribution of the corresponding channel, which is
what "two-way coupling" has to mean quantitatively.

The Calcite ledger
------------------
For every accepted step the report carries

* ``calcite_before_mol``  - inventory at the start of the step (accepted state);
* ``calcite_after_mol``   - inventory after the reaction pass;
* ``calcite_reacted_reported_mol`` - what PHREEQC reported as the phase delta;
* ``calcite_residual_mol`` - inventory change minus the reported delta.

The truth of the step is the *inventory* change; the reported delta is PHREEQC's
six-significant-digit selected output.  Their difference is the ledger residual
and it is reported, never hidden inside "material reacted".

Declared limitations
--------------------
* No Darcy flow, no pressure field, no advective water balance.
* Porosity is constant: reaction does not feed back into pore geometry.
* Coupling is first-order sequential splitting (implicit transport, then local
  equilibrium reaction) for one pass per step.  The reported time-step study
  measures the resulting error instead of assuming it is small.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .case_a import (
    ELEMENTS,
    PHASES,
    CaseAConfig,
    _front_radius,
    _read_checkpoint,
    _write_checkpoint,
    build_model,
    initial_bath,
    initial_phases,
    initial_totals,
)
from .coupling import ParticleState

LEDGER_NOTE = (
    "PHREEQC reports phase deltas with about six significant digits; the accepted "
    "inventory change is the reference and the difference is reported as the "
    "ledger residual"
)


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    boundary: str
    react: bool
    transport: bool
    description: str

    def kernel_diffusivity(self, base: float) -> float:
        return base if self.transport else 0.0


VARIANTS: tuple[Variant, ...] = (
    Variant("C0", "finite", True, True,
            "full coupling: finite reactive boundary layer, mineral reaction, transport"),
    Variant("C0-T0", "finite", True, False,
            "transport switched off (D_eff = 0); chemistry only, shells are isolated"),
    Variant("C0-R0", "finite", False, True,
            "mineral reaction switched off; pure transport and boundary-layer mixing"),
    Variant("C0-BF", "fixed", True, True,
            "external bath composition held fixed; the particle sees a reservoir"),
)


@dataclass(slots=True)
class C0Config:
    """Shared geometry and initial inventory; every variant uses exactly this.

    The boundary layer is a thin film of ``bath_volume_m3 / outer_area ~ 20 um``
    around a 200 um particle, holding ``1e-8 kg`` of water.  That is the only
    thickness at which a *finite* boundary layer can actually become limited by
    the particle: with a 1e-3 kg reservoir the bath concentration stays five
    decades below the particle and the finite and fixed cases become
    indistinguishable.  The film size is therefore a modelling choice that is
    reported, not a numerical trick.
    """

    n_shells: int = 12
    radius_m: float = 2.0e-4
    porosity: float = 0.20
    effective_diffusivity_m2_s: float = 1.0e-10
    mineral_volume_fraction: float = 1.0e-4
    mineral_shells: int | None = 6
    initial_ca_mol_per_kgw: float = 5.0e-5
    initial_c_mol_per_kgw: float = 5.0e-5
    bath_water_kg: float = 1.0e-8
    bath_volume_m3: float = 1.0e-11
    dt_s: float = 0.125
    n_steps: int = 480
    checkpoint_every: int = 10
    temperature_c: float = 25.0
    pe: float = 4.0

    def case(self) -> CaseAConfig:
        return CaseAConfig(
            radius_m=self.radius_m,
            n_shells=self.n_shells,
            porosity=self.porosity,
            effective_diffusivity_m2_s=self.effective_diffusivity_m2_s,
            mineral_volume_fraction=self.mineral_volume_fraction,
            mineral_shells=self.mineral_shells,
            initial_ca_mol_per_kgw=self.initial_ca_mol_per_kgw,
            initial_c_mol_per_kgw=self.initial_c_mol_per_kgw,
            initial_cl_mol_per_kgw=0.0,
            bath_ca_mol_per_kgw=0.0,
            bath_c_mol_per_kgw=0.0,
            bath_cl_mol_per_kgw=0.0,
            bath_water_kg=self.bath_water_kg,
            bath_volume_m3=self.bath_volume_m3,
            temperature_c=self.temperature_c,
            pe=self.pe,
            total_time_s=self.dt_s * self.n_steps,
            initial_dt_s=self.dt_s,
            max_dt_s=self.dt_s,
            min_dt_s=self.dt_s,
            growth_factor=1.0,
            shrink_factor=0.5,
            max_rejections_per_step=6,
            profile_times_s=(),
            checkpoint_every=self.checkpoint_every,
        )

    @property
    def physical_time_s(self) -> float:
        return self.dt_s * self.n_steps


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _calcite_total(state: ParticleState) -> float:
    return sum(row.get("Calcite", 0.0) for row in state.phases)


def run_variant(
    config: C0Config,
    variant: Variant,
    *,
    database: Path,
    dll: Path,
    outdir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one C0 variant with a fixed step and record the full ledger."""

    case = config.case()
    case.effective_diffusivity_m2_s = variant.kernel_diffusivity(
        config.effective_diffusivity_m2_s
    )
    model, kernel = build_model(
        case, database, dll, boundary=variant.boundary, react=variant.react
    )
    checkpoint_path = (outdir / f"{variant.name}_checkpoint.json") if outdir else None
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()

    with kernel:
        if resume and checkpoint_path is not None and checkpoint_path.is_file():
            state, _ = _read_checkpoint(checkpoint_path)
            model.restore(state)
            t_recorded = state.time_s
        else:
            state = model.initial_state(
                initial_totals(case), initial_phases(case), initial_bath(case),
                ph=7.0, pe=case.pe,
            )
            t_recorded = 0.0

        inventory_initial = model.element_inventory(state)
        calcite_initial = _calcite_total(state)
        cumulative_reacted = 0.0

        for _ in range(config.n_steps):
            dt = config.dt_s
            candidate, report = model.step(state, dt)
            if not report.accepted:
                rows.append(
                    {
                        "time_s": state.time_s,
                        "dt_s": dt,
                        "accepted": False,
                        "reason": report.reason,
                    }
                )
                break
            before_solid = report.solid_inventory_before.get("Calcite", 0.0)
            after_solid = report.solid_inventory_after.get("Calcite", 0.0)
            reported = report.reacted_moles.get("Calcite", 0.0)
            cumulative_reacted += reported
            state = candidate
            rows.append(
                {
                    "time_s": state.time_s,
                    "dt_s": dt,
                    "accepted": True,
                    "calcite_before_mol": before_solid,
                    "calcite_after_mol": after_solid,
                    "calcite_change_mol": after_solid - before_solid,
                    "calcite_reacted_reported_mol": reported,
                    "calcite_residual_mol": report.phase_residual.get("Calcite", 0.0),
                    "cumulative_calcite_reacted_mol": cumulative_reacted,
                    "bath_ca_mol_per_kgw": state.bath_totals[0],
                    "bath_c_mol_per_kgw": state.bath_totals[1],
                    "bath_ph": state.bath_ph,
                    "ph_inner": state.ph[0],
                    "ph_outer": state.ph[-1],
                    "ph_min": min(state.ph),
                    "ph_max": max(state.ph),
                    "ca_inner_mol_per_kgw": state.totals[0][0],
                    "ca_outer_mol_per_kgw": state.totals[-1][0],
                    "c_inner_mol_per_kgw": state.totals[0][1],
                    "c_outer_mol_per_kgw": state.totals[-1][1],
                    "cumulative_export_ca_mol": state.cumulative_export[0],
                    "cumulative_export_c_mol": state.cumulative_export[1],
                    "bath_ca_mol": config.bath_water_kg * state.bath_totals[0],
                    "cell_ca_mol": sum(
                        w * row[0] for w, row in zip(case.shell_water_kg(), state.totals)
                    ),
                    "cell_c_mol": sum(
                        w * row[1] for w, row in zip(case.shell_water_kg(), state.totals)
                    ),
                    "ca_ledger_rel": report.ledger_residual.get("Ca", 0.0)
                    / max(abs(report.total_inventory_before.get("Ca", 0.0)), 1e-30),
                    "c_ledger_rel": report.ledger_residual.get("C", 0.0)
                    / max(abs(report.total_inventory_before.get("C", 0.0)), 1e-30),
                    "max_phase_residual_mol": max(
                        abs(value) for value in report.phase_residual.values()
                    ),
                }
            )
            if (
                checkpoint_path is not None
                and config.checkpoint_every
                and state.accepted_steps % config.checkpoint_every == 0
            ):
                _write_checkpoint(checkpoint_path, state, config.dt_s)
        elapsed = time.perf_counter() - started
        if checkpoint_path is not None:
            _write_checkpoint(checkpoint_path, state, config.dt_s)

        inventory_final = model.element_inventory(state)
        calcite_final = _calcite_total(state)
        calcite_change = calcite_final - calcite_initial

        conservation = {}
        for element in ELEMENTS:
            before = inventory_initial[element]
            after = inventory_final[element]
            scale = max(abs(before), abs(after), 1e-30)
            conservation[element] = {
                "initial_mol": before,
                "final_mol": after,
                "residual_mol": after - before,
                "relative_residual": (after - before) / scale,
            }

        summary = {
            "variant": variant.name,
            "description": variant.description,
            "boundary": variant.boundary,
            "reacts": variant.react,
            "transports": variant.transport,
            "config": asdict(config),
            "case": {
                "n_shells": case.n_shells,
                "radius_m": case.radius_m,
                "porosity": case.porosity,
                "effective_diffusivity_m2_s": case.effective_diffusivity_m2_s,
                "mineral_volume_fraction": case.mineral_volume_fraction,
                "mineral_shells": case.mineral_shells,
                "bath_water_kg": case.bath_water_kg,
                "bath_volume_m3": case.bath_volume_m3,
                "physical_time_s": config.physical_time_s,
                "dt_s": config.dt_s,
                "n_steps": config.n_steps,
            },
            "provenance": {
                "database": str(database),
                "database_sha256": _sha256(database),
                "iphreeqc_dll": str(dll),
                "iphreeqc_dll_sha256": _sha256(dll),
                "python": sys.version.split()[0],
            },
            "runtime": {
                "wall_seconds": elapsed,
                "accepted_steps": state.accepted_steps,
                "rejected_steps": state.rejected_steps,
                "final_time_s": state.time_s,
            },
            "calcite_ledger": {
                "initial_mol": calcite_initial,
                "final_mol": calcite_final,
                "inventory_change_mol": calcite_change,
                "reported_reacted_mol": cumulative_reacted,
                "residual_mol": calcite_change - cumulative_reacted,
                "residual_relative_to_change": (calcite_change - cumulative_reacted)
                / max(abs(calcite_change), 1e-30),
                "fraction_of_initial_dissolved": -calcite_change / max(calcite_initial, 1e-30),
                "note": LEDGER_NOTE,
            },
            "conservation": conservation,
            "final_state": {
                "ph": list(state.ph),
                "bath_ph": state.bath_ph,
                "bath_totals_mol_per_kgw": dict(zip(ELEMENTS, state.bath_totals)),
                "bath_ca_mol": config.bath_water_kg * state.bath_totals[0],
                "calcite_mol_per_shell": [
                    row.get("Calcite", 0.0) for row in state.phases
                ],
                "front_radius_m": _front_radius(case, state),
                "total_water_kg": sum(case.shell_water_kg()) + case.bath_water_kg,
            },
            "rows": rows,
            "t_recorded_s": t_recorded,
        }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        _write_csv(outdir / f"{variant.name}_ledger.csv", rows)
        payload = dict(summary)
        payload.pop("rows")
        (outdir / f"{variant.name}_summary.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
        )
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def compare_variants(results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the controlled comparison table across the four variants."""

    table = []
    for name, summary in results.items():
        ledger = summary["calcite_ledger"]
        final = summary["final_state"]
        rows = summary["rows"]
        table.append(
            {
                "variant": name,
                "boundary": summary["boundary"],
                "reacts": summary["reacts"],
                "transports": summary["transports"],
                "calcite_dissolved_mol": -ledger["inventory_change_mol"],
                "calcite_fraction_dissolved": ledger["fraction_of_initial_dissolved"],
                "bath_ca_mol_per_kgw": final["bath_totals_mol_per_kgw"]["Ca"],
                "bath_c_mol_per_kgw": final["bath_totals_mol_per_kgw"]["C"],
                "bath_ca_mol": final["bath_ca_mol"],
                "bath_ph": final["bath_ph"],
                "ph_inner": final["ph"][0],
                "ph_outer": final["ph"][-1],
                "front_radius_m": final["front_radius_m"],
                "cumulative_export_ca_mol": rows[-1]["cumulative_export_ca_mol"] if rows else 0.0,
                "max_element_relative_residual": max(
                    abs(value["relative_residual"])
                    for value in summary["conservation"].values()
                ),
                "max_step_ledger_residual_mol": max(
                    (abs(row.get("max_phase_residual_mol", 0.0)) for row in rows),
                    default=0.0,
                ),
                "wall_seconds": summary["runtime"]["wall_seconds"],
            }
        )
    return table


def check_shared_setup(results: dict[str, dict[str, Any]]) -> list[str]:
    """Every variant must use identical geometry, inventory and time settings."""

    problems: list[str] = []
    reference = None
    for name, summary in results.items():
        block = summary["case"]
        if reference is None:
            reference = (name, block)
            continue
        for key, value in block.items():
            if key == "effective_diffusivity_m2_s":
                continue  # the only permitted difference for C0-T0
            if reference[1][key] != value:
                problems.append(
                    f"{name}.{key} = {value!r} differs from {reference[0]}.{key} = "
                    f"{reference[1][key]!r}"
                )
    return problems


@dataclass(slots=True)
class AcceptanceResult:
    variants: dict[str, dict[str, Any]] = field(default_factory=dict)
    comparison: list[dict[str, Any]] = field(default_factory=list)
    setup_problems: list[str] = field(default_factory=list)
    attribution: list[dict[str, Any]] = field(default_factory=list)
    time_step_study: list[dict[str, Any]] = field(default_factory=list)
    grid_study: list[dict[str, Any]] = field(default_factory=list)
    restart: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float = 0.0

    @property
    def all_steps_accepted(self) -> bool:
        return all(
            summary["runtime"]["rejected_steps"] == 0
            and summary["runtime"]["accepted_steps"] == summary["config"]["n_steps"]
            for summary in self.variants.values()
        )

    @property
    def passed(self) -> bool:
        return (
            not self.setup_problems
            and bool(self.variants)
            and self.all_steps_accepted
            and self.restart.get("identical", False)
        )


def attribute_coupling(comparison: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Quantify what each coupling channel contributes relative to full coupling."""

    by_name = {row["variant"]: row for row in comparison}
    full = by_name.get("C0")
    if full is None:
        return []
    base = full["calcite_dissolved_mol"]
    lines: list[dict[str, Any]] = []
    for name, meaning in (
        ("C0-T0", "transport off: reaction cannot be fed from the interior"),
        ("C0-R0", "reaction off: transport alone cannot dissolve mineral"),
        ("C0-BF", "fixed bath: the boundary layer never becomes saturated"),
    ):
        row = by_name.get(name)
        if row is None:
            continue
        value = row["calcite_dissolved_mol"]
        lines.append(
            {
                "variant": name,
                "meaning": meaning,
                "calcite_dissolved_mol": value,
                "bath_ca_mol_per_kgw": row["bath_ca_mol_per_kgw"],
                "ratio_to_full_coupling": value / base if base else float("nan"),
            }
        )
    return lines


def run_time_step_study(
    config: C0Config,
    *,
    database: Path,
    dll: Path,
    steps: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5, 0.25, 0.125),
) -> list[dict[str, Any]]:
    """Same physical end time at several steps.

    Successive differences of the dissolved amount estimate the discretisation
    error without needing a reference solution; the ratio of consecutive
    differences is the observed order and must approach 1 for a first-order
    scheme.  Reporting it is the only honest way to state whether the split is
    converged.
    """

    rows: list[dict[str, Any]] = []
    end_time = config.physical_time_s
    for dt in steps:
        n_steps = int(round(end_time / dt))
        variant_config = C0Config(**{**asdict(config), "dt_s": dt, "n_steps": n_steps})
        summary = run_variant(
            variant_config, VARIANTS[0], database=database, dll=dll, outdir=None
        )
        ledger = summary["calcite_ledger"]
        rows.append(
            {
                "dt_s": dt,
                "n_steps": n_steps,
                "physical_time_s": variant_config.physical_time_s,
                "calcite_dissolved_mol": -ledger["inventory_change_mol"],
                "calcite_fraction_dissolved": ledger["fraction_of_initial_dissolved"],
                "bath_ca_mol_per_kgw": summary["final_state"]["bath_totals_mol_per_kgw"]["Ca"],
                "bath_ph": summary["final_state"]["bath_ph"],
                "max_element_relative_residual": max(
                    abs(value["relative_residual"])
                    for value in summary["conservation"].values()
                ),
                "wall_seconds": summary["runtime"]["wall_seconds"],
            }
        )
    for index, row in enumerate(rows):
        if index == 0:
            row["successive_difference_mol"] = None
            row["observed_order"] = None
            continue
        difference = abs(
            row["calcite_dissolved_mol"] - rows[index - 1]["calcite_dissolved_mol"]
        )
        row["successive_difference_mol"] = difference
        if index >= 2:
            previous = rows[index - 1]["successive_difference_mol"]
            row["observed_order"] = (
                float("inf") if difference == 0.0 else previous / difference
            )
        else:
            row["observed_order"] = None
    return rows


def run_grid_study(
    config: C0Config, *, database: Path, dll: Path, shell_counts: tuple[int, ...] = (6, 12, 24)
) -> list[dict[str, Any]]:
    """Same physical problem at three radial grids."""

    rows: list[dict[str, Any]] = []
    for n_shells in shell_counts:
        mineral_shells = max(1, int(round(n_shells * 0.5)))
        variant_config = C0Config(
            **{
                **asdict(config),
                "n_shells": n_shells,
                "mineral_shells": mineral_shells,
            }
        )
        summary = run_variant(
            variant_config, VARIANTS[0], database=database, dll=dll, outdir=None
        )
        ledger = summary["calcite_ledger"]
        rows.append(
            {
                "n_shells": n_shells,
                "mineral_shells": mineral_shells,
                "dt_s": variant_config.dt_s,
                "calcite_dissolved_mol": -ledger["inventory_change_mol"],
                "calcite_fraction_dissolved": ledger["fraction_of_initial_dissolved"],
                "bath_ca_mol_per_kgw": summary["final_state"]["bath_totals_mol_per_kgw"]["Ca"],
                "bath_ph": summary["final_state"]["bath_ph"],
                "max_element_relative_residual": max(
                    abs(value["relative_residual"])
                    for value in summary["conservation"].values()
                ),
                "wall_seconds": summary["runtime"]["wall_seconds"],
            }
        )
    return rows


def run_restart_test(
    config: C0Config, *, database: Path, dll: Path, outdir: Path
) -> dict[str, Any]:
    """Interrupt, save, reload into a fresh model and continue.

    The reloaded run must reproduce the uninterrupted run's inventories, not
    merely restart without an exception.
    """

    straight = run_variant(config, VARIANTS[0], database=database, dll=dll, outdir=None)
    half = max(1, config.n_steps // 2)
    first = C0Config(**{**asdict(config), "n_steps": half})
    outdir.mkdir(parents=True, exist_ok=True)
    run_variant(first, VARIANTS[0], database=database, dll=dll, outdir=outdir)
    # Continue from the checkpoint written by the interrupted run.
    second = C0Config(**{**asdict(config), "n_steps": config.n_steps - half})
    resumed = run_variant(
        second, VARIANTS[0], database=database, dll=dll, outdir=outdir, resume=True
    )

    def compare(key: str) -> dict[str, float]:
        a = straight[key]
        b = resumed[key]
        return {
            "uninterrupted": a,
            "restarted": b,
            "relative_difference": abs(a - b) / max(abs(a), abs(b), 1e-30),
        }

    straight_calcite = straight["calcite_ledger"]["final_mol"]
    resumed_calcite = resumed["calcite_ledger"]["final_mol"]
    straight_ca = straight["conservation"]["Ca"]["final_mol"]
    resumed_ca = resumed["conservation"]["Ca"]["final_mol"]
    straight_c = straight["conservation"]["C"]["final_mol"]
    resumed_c = resumed["conservation"]["C"]["final_mol"]
    differences = {
        "calcite": abs(straight_calcite - resumed_calcite)
        / max(abs(straight_calcite), 1e-30),
        "Ca": abs(straight_ca - resumed_ca) / max(abs(straight_ca), 1e-30),
        "C": abs(straight_c - resumed_c) / max(abs(straight_c), 1e-30),
    }
    worst = max(differences.values())
    return {
        "interrupt_step": half,
        "resumed_steps": config.n_steps - half,
        "final_time_uninterrupted_s": straight["runtime"]["final_time_s"],
        "final_time_restarted_s": resumed["runtime"]["final_time_s"],
        "final_time_difference_s": abs(
            straight["runtime"]["final_time_s"] - resumed["runtime"]["final_time_s"]
        ),
        "calcite_final_uninterrupted_mol": straight_calcite,
        "calcite_final_restarted_mol": resumed_calcite,
        "relative_differences": differences,
        "worst_relative_difference": worst,
        "identical": worst <= 1.0e-12
        and abs(
            straight["runtime"]["final_time_s"] - resumed["runtime"]["final_time_s"]
        )
        <= 1e-9,
        "tolerance_note": "1e-12 relative; the state is serialised as full-precision JSON",
    }


def run_acceptance(
    config: C0Config,
    *,
    database: Path,
    dll: Path,
    outdir: Path,
    time_steps: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5, 0.25, 0.125),
    shell_counts: tuple[int, ...] = (6, 12, 24),
) -> AcceptanceResult:
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = AcceptanceResult()
    for variant in VARIANTS:
        result.variants[variant.name] = run_variant(
            config, variant, database=database, dll=dll, outdir=outdir
        )
    result.comparison = compare_variants(result.variants)
    result.setup_problems = check_shared_setup(result.variants)
    result.time_step_study = run_time_step_study(
        config, database=database, dll=dll, steps=time_steps
    )
    result.grid_study = run_grid_study(
        config, database=database, dll=dll, shell_counts=shell_counts
    )
    result.restart = run_restart_test(config, database=database, dll=dll, outdir=outdir)
    result.attribution = attribute_coupling(result.comparison)
    result.wall_seconds = time.perf_counter() - started

    payload = {
        "case": "C0",
        "config": asdict(config),
        "variants": result.comparison,
        "setup_problems": result.setup_problems,
        "coupling_attribution": result.attribution,
        "time_step_study": result.time_step_study,
        "grid_study": result.grid_study,
        "restart": result.restart,
        "wall_seconds": result.wall_seconds,
        "passed": result.passed,
        "limitations": [
            "no Darcy flow / pressure field / advective water balance",
            "constant porosity; reaction does not feed back into pore geometry",
            "first-order sequential splitting: implicit transport then local equilibrium",
            "the boundary layer is a thin film (about 20 um for a 200 um particle); "
            "a 1e-3 kg reservoir never becomes limited by this particle",
        ],
    }
    (outdir / "c0_acceptance.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return result


def format_table(rows: list[dict[str, Any]], columns: list[tuple[str, str, str]]) -> str:
    header = "  ".join(f"{title:>{width}}" for title, _, width in columns)
    lines = [header, "  ".join("-" * width for _, _, width in columns)]
    for row in rows:
        cells = []
        for _, key, width in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                cells.append(f"{value:>{width}.6g}")
            elif isinstance(value, bool):
                cells.append(f"{str(value):>{width}}")
            else:
                cells.append(f"{str(value):>{width}}")
        lines.append("  ".join(cells))
    return "\n".join(lines)


def describe_calcite_step(config: C0Config) -> str:
    """Analytic scale estimate used to sanity-check the ledger magnitudes."""

    case = config.case()
    water = sum(case.shell_water_kg())
    pore = case.porosity * 4.0 / 3.0 * math.pi * case.radius_m ** 3
    loading = (
        case.mineral_volume_fraction
        * case.calcite_density_kg_m3
        / case.calcite_molar_mass_kg_mol
    )
    volumes = case.shell_volumes()
    loaded = case.mineral_shells if case.mineral_shells is not None else case.n_shells
    calcite = loading * sum(volumes[:loaded])
    return (
        f"pore volume {pore:.4e} m3, pore water {water:.4e} kg, "
        f"calcite inventory {calcite:.4e} mol, "
        f"fluid Ca capacity at 1e-4 mol/kgw = {1.0e-4 * water:.4e} mol"
    )
