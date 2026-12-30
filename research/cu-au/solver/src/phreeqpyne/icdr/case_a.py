"""Case A: finite boundary layer + spherical calcite particle + real PHREEQC chemistry.

This is the first *runnable* ICDR case of the platform.  It is deliberately named
``reactive-diffusion alpha``: there is **no** Darcy flow yet (stage B4), so the
only transport mechanism is effective pore diffusion and no pressure field or
water-mass balance for advection is solved.

Physical setup
--------------
* a spherical particle of radius ``radius_m`` discretised in ``n_shells``
  spherical finite volumes; porosity is uniform and constant (no pore-geometry
  feedback yet, that is B4);
* calcite is loaded at ``mineral_volume_fraction`` of the shell volume.  With
  ``mineral_shells`` set only the innermost shells carry it, which is what makes a
  reaction front possible because the outer shells must then be fed by transport;
  the default loads every shell;
* a finite boundary layer (bath) of ``bath_water_kg`` closes the system: nothing
  can leave it, so every element is conserved to ledger precision;
* every shell and the boundary layer are reacted with the official PHREEQC
  engine each step.  pH is solved from electroneutrality and carried forward;
  pe is a declared control.

Outputs (all written into ``--outdir``)
---------------------------------------
``case_a_timeseries.csv``  one row per attempted step;
``case_a_profiles.csv``    per-shell state at the recorded profile times;
``case_a_summary.json``    configuration, provenance hashes, conservation ledger;
``checkpoint.json``        restart state (written every ``checkpoint_every`` steps);
``figures/*.png|.svg``     pH history, mineral inventory, front advance, profiles,
                           and the conservation residual.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .chemistry import PhreeqcBatchReactor
from .coupling import ParticleState, ReactiveParticle
from .native import SphericalDiffusion

ELEMENTS: tuple[str, ...] = ("Ca", "C", "Cl")
PHASES: tuple[str, ...] = ("Calcite",)
CALCITE_STOICHIOMETRY = {"Calcite": {"Ca": 1.0, "C": 1.0}}


@dataclass(slots=True)
class CaseAConfig:
    """Everything that defines the case; serialised into the summary."""

    radius_m: float = 2.0e-4
    n_shells: int = 20
    porosity: float = 0.20
    effective_diffusivity_m2_s: float = 1.0e-10
    mineral_volume_fraction: float = 0.80
    mineral_shells: int | None = None
    """Number of innermost shells that carry mineral; ``None`` means all.

    A mineral inventory confined to the inner shells is what allows a reaction
    front to exist: the outer shells are fluid only, so dissolution must be fed
    by transport from the interior instead of being local everywhere.
    """

    calcite_density_kg_m3: float = 2710.0
    calcite_molar_mass_kg_mol: float = 0.1000869
    initial_ca_mol_per_kgw: float = 1.0e-3
    initial_c_mol_per_kgw: float = 2.0e-3
    initial_cl_mol_per_kgw: float = 0.0
    bath_ca_mol_per_kgw: float = 0.0
    bath_c_mol_per_kgw: float = 0.0
    bath_cl_mol_per_kgw: float = 0.0
    bath_water_kg: float = 1.0e-3
    bath_volume_m3: float = 1.0e-6
    temperature_c: float = 25.0
    pe: float = 4.0
    total_time_s: float = 3600.0
    initial_dt_s: float = 5.0
    max_dt_s: float = 300.0
    min_dt_s: float = 0.05
    growth_factor: float = 1.4
    shrink_factor: float = 0.5
    max_rejections_per_step: int = 8
    profile_times_s: tuple[float, ...] = (0.0, 60.0, 600.0, 1800.0, 3600.0)
    checkpoint_every: int = 25

    def shell_faces(self) -> list[float]:
        return [self.radius_m * index / self.n_shells for index in range(self.n_shells + 1)]

    def shell_volumes(self) -> list[float]:
        faces = self.shell_faces()
        return [
            4.0 / 3.0 * math.pi * (faces[i + 1] ** 3 - faces[i] ** 3)
            for i in range(self.n_shells)
        ]

    def shell_water_kg(self) -> list[float]:
        return [1000.0 * self.porosity * volume for volume in self.shell_volumes()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model(
    config: CaseAConfig,
    database: Path,
    dll: Path,
    *,
    boundary: str = "finite",
    react: bool = True,
) -> tuple[ReactiveParticle, SphericalDiffusion]:
    kernel = SphericalDiffusion(
        config.shell_faces(),
        [config.porosity] * config.n_shells,
        config.shell_water_kg(),
        len(ELEMENTS),
    )
    kernel.set_diffusion(config.effective_diffusivity_m2_s)
    reactor = PhreeqcBatchReactor(
        database_path=database,
        dll_path=dll,
        elements=ELEMENTS,
        phases=PHASES,
        phase_stoichiometry=CALCITE_STOICHIOMETRY,
        ph=7.0,
        pe=config.pe,
        charge_balance=True,
    )
    model = ReactiveParticle(
        kernel=kernel,
        reactor=reactor,
        elements=ELEMENTS,
        phases=PHASES,
        water_mass_kg=config.shell_water_kg(),
        bath_water_kg=config.bath_water_kg,
        bath_volume_m3=config.bath_volume_m3,
        boundary=boundary,
        react=react,
    )
    return model, kernel


def initial_totals(config: CaseAConfig) -> list[list[float]]:
    return [
        [config.initial_ca_mol_per_kgw, config.initial_c_mol_per_kgw, config.initial_cl_mol_per_kgw]
        for _ in range(config.n_shells)
    ]


def initial_phases(config: CaseAConfig) -> list[dict[str, float]]:
    """Load calcite at the declared solid volume fraction.

    With ``mineral_shells`` set, only the innermost shells carry mineral and the
    outer shells start as fluid-filled pore space.  The default keeps the
    original behaviour of loading every shell.
    """

    loading = (
        config.mineral_volume_fraction
        * config.calcite_density_kg_m3
        / config.calcite_molar_mass_kg_mol
    )
    loaded = (
        config.n_shells
        if config.mineral_shells is None
        else max(0, min(config.n_shells, int(config.mineral_shells)))
    )
    volumes = config.shell_volumes()
    return [
        {"Calcite": loading * volumes[index]} if index < loaded else {}
        for index in range(config.n_shells)
    ]


def initial_bath(config: CaseAConfig) -> list[float]:
    return [config.bath_ca_mol_per_kgw, config.bath_c_mol_per_kgw, config.bath_cl_mol_per_kgw]


def _write_checkpoint(path: Path, state: ParticleState, dt_s: float) -> None:
    payload = {
        "time_s": state.time_s,
        "accepted_steps": state.accepted_steps,
        "rejected_steps": state.rejected_steps,
        "dt_s": dt_s,
        "totals": state.totals,
        "phases": state.phases,
        "bath_totals": state.bath_totals,
        "ph": state.ph,
        "pe": state.pe,
        "bath_ph": state.bath_ph,
        "bath_pe": state.bath_pe,
        "cumulative_export": state.cumulative_export,
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def _read_checkpoint(path: Path) -> tuple[ParticleState, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    state = ParticleState(
        totals=payload["totals"],
        phases=payload["phases"],
        bath_totals=payload["bath_totals"],
        time_s=payload["time_s"],
        accepted_steps=payload["accepted_steps"],
        rejected_steps=payload["rejected_steps"],
        ph=payload["ph"],
        pe=payload["pe"],
        bath_ph=payload["bath_ph"],
        bath_pe=payload["bath_pe"],
        cumulative_export=payload.get("cumulative_export", []),
    )
    return state, float(payload["dt_s"])


def _front_radius(config: CaseAConfig, state: ParticleState) -> float:
    """Outermost shell that still holds at least half of its initial parent."""

    faces = config.shell_faces()
    initial = initial_phases(config)
    outermost = 0.0
    for index in range(config.n_shells):
        target = initial[index].get("Calcite", 0.0)
        if target > 0.0 and state.phases[index].get("Calcite", 0.0) >= 0.5 * target:
            outermost = faces[index + 1]
    return outermost


def run_case_a(
    config: CaseAConfig,
    outdir: Path,
    *,
    database: Path,
    dll: Path,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    figures = outdir / "figures"
    figures.mkdir(exist_ok=True)
    checkpoint_path = outdir / "checkpoint.json"

    model, kernel = build_model(config, database, dll)

    timeseries: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    started = time.perf_counter()

    with kernel:
        if resume and checkpoint_path.is_file():
            state, dt_s = _read_checkpoint(checkpoint_path)
            model.restore(state)
            if verbose:
                print(f"resumed from {checkpoint_path} at t={state.time_s:.3f} s")
        else:
            state = model.initial_state(
                initial_totals(config),
                initial_phases(config),
                initial_bath(config),
                ph=7.0,
                pe=config.pe,
            )
            dt_s = config.initial_dt_s

        inventory_initial = model.element_inventory(state)
        calcite_initial = sum(row.get("Calcite", 0.0) for row in state.phases)
        recorded_profiles: set[float] = set()

        def record_profile(moment: float) -> None:
            if moment in recorded_profiles:
                return
            recorded_profiles.add(moment)
            faces = config.shell_faces()
            for index in range(config.n_shells):
                row = {
                    "time_s": moment,
                    "shell": index,
                    "radius_inner_m": faces[index],
                    "radius_outer_m": faces[index + 1],
                    "radius_mid_m": 0.5 * (faces[index] + faces[index + 1]),
                    "ph": state.ph[index],
                    "calcite_mol": state.phases[index].get("Calcite", 0.0),
                }
                for position, element in enumerate(ELEMENTS):
                    row[f"{element}_mol_per_kgw"] = state.totals[index][position]
                profiles.append(row)

        record_profile(0.0)
        if verbose:
            print(f"initial inventory: {inventory_initial}")
            print(f"initial calcite:   {calcite_initial:.6e} mol")

        while state.time_s < config.total_time_s - 1e-9:
            remaining = config.total_time_s - state.time_s
            dt = min(max(dt_s, config.min_dt_s), config.max_dt_s, remaining)
            rejections = 0
            while True:
                candidate, report = model.step(state, dt)
                if report.accepted:
                    break
                rejections += 1
                if verbose:
                    print(f"  rejected dt={dt:.4g} s: {report.reason[:120]}")
                dt *= config.shrink_factor
                if dt < config.min_dt_s or rejections >= config.max_rejections_per_step:
                    raise RuntimeError(
                        f"time step collapsed at t={state.time_s:.6g} s "
                        f"(dt={dt:.3e} s) after {rejections} rejections: {report.reason}"
                    )
            state = candidate
            calcite_now = sum(row.get("Calcite", 0.0) for row in state.phases)
            inventory_now = model.element_inventory(state)
            resistance = {}
            for element in ELEMENTS:
                before = inventory_initial[element]
                scale = max(abs(before), 1e-30)
                resistance[element] = (inventory_now[element] - before) / scale
            timeseries.append(
                {
                    "step": report.time_s,
                    "time_s": state.time_s,
                    "dt_s": dt,
                    "accepted": True,
                    "ph_min": min(state.ph),
                    "ph_max": max(state.ph),
                    "ph_inner": state.ph[0],
                    "ph_outer": state.ph[-1],
                    "bath_ph": state.bath_ph,
                    "bath_ca_mol_per_kgw": state.bath_totals[0],
                    "bath_c_mol_per_kgw": state.bath_totals[1],
                    "bath_cl_mol_per_kgw": state.bath_totals[2],
                    "calcite_mol": calcite_now,
                    "calcite_reacted_mol": calcite_now - calcite_initial,
                    "front_radius_m": _front_radius(config, state),
                    "max_ledger_residual_mol": max(abs(v) for v in report.ledger_residual.values()),
                    **{f"rel_residual_{el}": resistance[el] for el in ELEMENTS},
                    "max_percent_error": report.max_percent_error,
                    "rejected_steps": state.rejected_steps,
                }
            )
            for moment in config.profile_times_s:
                if state.time_s >= moment - 1e-9:
                    record_profile(moment)
            if verbose:
                print(
                    f"t={state.time_s:9.2f} s dt={dt:8.3f} s "
                    f"calcite={calcite_now:.6e} mol pH=[{min(state.ph):.3f},{max(state.ph):.3f}] "
                    f"bathCa={state.bath_totals[0]:.4e}"
                )
            dt_s = min(dt * config.growth_factor, config.max_dt_s)
            if config.checkpoint_every and state.accepted_steps % config.checkpoint_every == 0:
                _write_checkpoint(checkpoint_path, state, dt_s)

    elapsed = time.perf_counter() - started
    inventory_final = model.element_inventory(state)
    calcite_final = sum(row.get("Calcite", 0.0) for row in state.phases)
    _write_checkpoint(checkpoint_path, state, dt_s)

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
    conservation["Calcite"] = {
        "initial_mol": calcite_initial,
        "final_mol": calcite_final,
        "residual_mol": calcite_final - calcite_initial,
        "relative_residual": (calcite_final - calcite_initial) / max(calcite_initial, 1e-30),
        "note": "mineral inventory is expected to change; the element ledger above is the "
        "conservation check for it",
    }

    summary = {
        "case": "A",
        "model_class": "reactive-diffusion alpha",
        "declared_limitations": [
            "no Darcy flow, no pressure field, no advective water balance (stage B4)",
            "constant porosity: reaction does not feed back into pore geometry",
            "reaction is local equilibrium in each control volume; no moving interface",
            "pe is a declared control, not an inherited state variable",
        ],
        "config": asdict(config) | {"profile_times_s": list(config.profile_times_s)},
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
        "conservation": conservation,
        "final_state": {
            "ph": state.ph,
            "bath_ph": state.bath_ph,
            "bath_totals_mol_per_kgw": dict(zip(ELEMENTS, state.bath_totals)),
            "calcite_mol_per_shell": [row.get("Calcite", 0.0) for row in state.phases],
            "front_radius_m": _front_radius(config, state),
            "total_water_kg": sum(config.shell_water_kg()) + config.bath_water_kg,
        },
    }

    _write_timeseries(outdir / "case_a_timeseries.csv", timeseries)
    _write_profiles(outdir / "case_a_profiles.csv", profiles)
    (outdir / "case_a_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    _plot(outdir, timeseries, profiles, conservation, config)
    return summary


def _write_timeseries(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def _write_profiles(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    _write_timeseries(path, rows)


def _plot(
    outdir: Path,
    timeseries: Sequence[dict[str, Any]],
    profiles: Sequence[dict[str, Any]],
    conservation: dict[str, Any],
    config: CaseAConfig,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = outdir / "figures"
    style = {"figsize": (7.0, 4.2), "dpi": 160}
    times = [row["time_s"] for row in timeseries]

    fig, ax = plt.subplots(**style)
    ax.plot(times, [row["calcite_mol"] for row in timeseries], color="#1f4e79", lw=1.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("calcite inventory (mol)")
    ax.set_title("Case A: reactive-diffusion alpha - parent inventory")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "fig1_calcite_inventory.png")
    fig.savefig(figures / "fig1_calcite_inventory.svg")
    plt.close(fig)

    fig, ax = plt.subplots(**style)
    ax.plot(times, [row["ph_min"] for row in timeseries], label="min shell pH", lw=1.6)
    ax.plot(times, [row["ph_max"] for row in timeseries], label="max shell pH", lw=1.6)
    ax.plot(times, [row["bath_ph"] for row in timeseries], label="boundary layer pH", lw=1.6, ls="--")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pH (solved from electroneutrality)")
    ax.set_title("Case A: pH history")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "fig2_ph_history.png")
    fig.savefig(figures / "fig2_ph_history.svg")
    plt.close(fig)

    fig, ax = plt.subplots(**style)
    ax.plot(times, [row["front_radius_m"] for row in timeseries], color="#7f3f00", lw=1.8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("parent-preserving radius (m)")
    ax.set_title("Case A: reaction front proxy")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "fig3_front_radius.png")
    fig.savefig(figures / "fig3_front_radius.svg")
    plt.close(fig)

    fig, ax = plt.subplots(**style)
    moments = sorted({row["time_s"] for row in profiles})
    for moment in moments:
        subset = [row for row in profiles if row["time_s"] == moment]
        ax.plot(
            [row["radius_mid_m"] * 1e3 for row in subset],
            [row["Ca_mol_per_kgw"] for row in subset],
            marker="o",
            ms=3,
            lw=1.2,
            label=f"t={moment:.0f} s",
        )
    ax.set_xlabel("radius (mm)")
    ax.set_ylabel("Ca (mol/kgw)")
    ax.set_title("Case A: calcium profiles")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "fig4_ca_profiles.png")
    fig.savefig(figures / "fig4_ca_profiles.svg")
    plt.close(fig)

    fig, ax = plt.subplots(**style)
    for element in ELEMENTS:
        ax.plot(
            times,
            [row[f"rel_residual_{element}"] for row in timeseries],
            lw=1.4,
            label=element,
        )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("(N(t) - N(0)) / N(0)")
    ax.set_title("Case A: element ledger residual")
    ax.set_yscale("symlog", linthresh=1e-12)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "fig5_conservation.png")
    fig.savefig(figures / "fig5_conservation.svg")
    plt.close(fig)
