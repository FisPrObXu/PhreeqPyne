"""Pyneral stage 05 independent model extensions (no baseline files modified).

All variants share the same geometry, initial inventories, PHREEQC database and
coupled solver.  Extensions are explicit one-factor controls:
  * dynamic TAA sulfur/water source with closed source ledger;
  * bulk precipitation with the same eight STOICH phases, zero seed, accounted
    separately from particle phases;
  * conservative split of the outermost shell into two finite layers;
  * effective diffusivity scaling for a product-layer resistance sensitivity;
  * extended aqueous-species diagnostics through split USER_PUNCH lines.
"""
from __future__ import annotations

import copy
import dataclasses
import sys
from math import fsum, isfinite
from pathlib import Path
from typing import Any, Callable

import numpy as np

from phreeqpyne.icdr.linked import CHANNELS  # noqa: E402
from phreeqpyne.icdr.linked import (  # noqa: E402
    SavedStateChemistry, STOICH, phase_amounts,
)
from phreeqpyne.particle.coupled_vessel import (  # noqa: E402
    ACTIVE, ACTIVE_NAMES, CANDIDATE_VERSIONS, GLOBAL_BUDGET_VERSIONS,
    MATRIX, NONACTIVE, PHASES as SOLVER_PHASES, CoupledVessel, phase_vector,
)
from phreeqpyne.particle.geometry import (  # noqa: E402
    ClassGeometry, Population, shell_volumes,
)
from phreeqpyne.particle.vessel import N_CHANNELS, StepRejected  # noqa: E402

FEASIBILITY_V3 = "candidate_feasible_v3"
EXTRA_SPECIES = (
    "H2S", "HS-", "SO4-2",
    "CuHS", "Cu(HS)2-", "CuCl+", "CuCl2", "CuCl2-", "CuCl3-2",
    "Fe+2", "Fe+3", "FeCl+", "FeCl2",
    "Au(HS)2-", "AuHS", "AuCl2-", "AuCl4-", "Au+", "Au+3",
)


class ExtendedChemistry(SavedStateChemistry):
    """SavedStateChemistry plus extra species via multiple numbered PUNCH lines.

    Appending expressions to the single base PUNCH line overruns a fixed
    PHREEQC buffer, so headings stay on one line while expressions are split
    into short numbered PUNCH lines.
    """

    def __init__(self, database: Path, dll: Path, extra_species=EXTRA_SPECIES):
        super().__init__(database, dll)
        lines = self.output.splitlines()
        headings = None
        expr = None
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("-headings "):
                headings = stripped[len("-headings "):].split()
            elif stripped.startswith("10 PUNCH "):
                expr = stripped[len("10 PUNCH "):].split(", ")
        if headings is None or expr is None:
            raise RuntimeError("unexpected base USER_PUNCH format")
        self.base_headings = list(headings)
        self.base_expr = list(expr)
        if len(self.base_headings) != len(self.base_expr):
            raise RuntimeError("base headings/expressions mismatch")
        extra_headings = [f"sp_{name}" for name in extra_species]
        extra_expr = [f'MOL("{name}")' for name in extra_species]
        all_headings = self.base_headings + extra_headings
        all_expr = self.base_expr + extra_expr
        chunks = [all_expr[i:i + 4] for i in range(0, len(all_expr), 4)]
        punch = "\n".join(
            f"{10 * (i + 1)} PUNCH " + ", ".join(chunk)
            for i, chunk in enumerate(chunks))
        self.output = (
            "SELECTED_OUTPUT 1\n -reset false\n -high_precision true\n"
            "USER_PUNCH 1\n -headings " + " ".join(all_headings)
            + "\n -start\n" + punch + "\n -end\n")


def _split_population(population: Population, split_radius_m: float) -> Population:
    classes = []
    for c in population.classes:
        faces = list(c.faces_m)
        if not (faces[-2] < split_radius_m < faces[-1]):
            raise ValueError(
                f"split radius {split_radius_m} outside outer shell "
                f"[{faces[-2]}, {faces[-1]}]")
        new_faces = faces[:-1] + [float(split_radius_m), faces[-1]]
        volumes = shell_volumes(np.asarray(new_faces, dtype=float))
        sphere = 4.0 * np.pi / 3.0 * c.radius_m ** 3
        fractions = volumes / sphere
        pore = population.porosity * volumes
        water = pore * population.water_density_kg_m3
        hem_total = c.hem_mol_per_particle
        classes.append(dataclasses.replace(
            c,
            faces_m=tuple(float(x) for x in new_faces),
            shell_volume_m3=tuple(float(x) for x in volumes),
            shell_volume_fraction=tuple(float(x) for x in fractions),
            shell_pore_volume_m3=tuple(float(x) for x in pore),
            shell_water_kg=tuple(float(x) for x in water),
            shell_hem_mol=tuple(float(hem_total * f) for f in fractions),
        ))
    return dataclasses.replace(
        population, classes=tuple(classes), n_shells=len(new_faces) - 1)


def split_outer_ledger(ledger, split_radius_um: float):
    """Split the outermost shell conservatively without adding area/water/feed."""
    old = ledger.population
    new_pop = _split_population(old, split_radius_um * 1e-6)
    if abs(new_pop.total_water_kg - ledger.pore_water_kg) > 1e-12 * ledger.pore_water_kg:
        raise RuntimeError("outer split changed total pore water")
    if abs(new_pop.total_pore_volume_m3 - old.total_pore_volume_m3) > 1e-12 * old.total_pore_volume_m3:
        raise RuntimeError("outer split changed total pore volume")
    if abs(new_pop.total_hem_mol_represented - old.total_hem_mol_represented) > 1e-15 * old.total_hem_mol_represented:
        raise RuntimeError("outer split changed total hematite")
    if abs(new_pop.total_external_area_m2 - old.total_external_area_m2) > 1e-12 * old.total_external_area_m2:
        raise RuntimeError("outer split changed external area")
    new_outer_frac = new_pop.classes[0].shell_volume_fraction[-1]
    acc = tuple(float(x) for x in ledger.hem_accessible_per_class_mol)
    inert = tuple(float(x) for x in ledger.hem_inaccessible_per_class_mol)
    return dataclasses.replace(
        ledger,
        population=new_pop,
        outer_shell_hem_accessible_mol=acc[0] * new_outer_frac,
        outer_shell_hem_inaccessible_mol=inert[0] * new_outer_frac,
    )


class Stage5Vessel(CoupledVessel):
    """CoupledVessel with explicit stage-05 one-factor extensions."""

    def __init__(self, ledger, config: dict, chemistry: SavedStateChemistry, *,
                 bulk_phases: bool = False,
                 bulk_gold_only: bool = False,
                 release_model: Callable[[float], float] | None = None,
                 release_metadata: dict | None = None,
                 **kwargs):
        if bulk_phases and bulk_gold_only:
            raise ValueError(
                "bulk_phases and bulk_gold_only are mutually exclusive")
        super().__init__(ledger, config, chemistry, **kwargs)
        self.bulk_phases_enabled = bool(bulk_phases)
        self.bulk_gold_only = bool(bulk_gold_only)
        self.release_model = release_model
        self.release_metadata = copy.deepcopy(release_metadata or {})
        self.source_log: list[dict] = []
        self.source_net_mol = {"S": 0.0, "H": 0.0, "O": 0.0, "water_kg": 0.0}
        self._released_mol = 0.0
        self._m_water_kg_mol = (
            2.0 * float(config["atomic_g_mol"]["H"])
            + float(config["atomic_g_mol"]["O"])) * 1e-3
        self.taa_nominal_total_mol = float(ledger.row.feed_mol["thioacetamide"])
        self.taa_initial_released_mol = (
            float(ledger.external_taa_fraction) * self.taa_nominal_total_mol)
        self.taa_total_releasable_mol = (
            self.taa_nominal_total_mol - self.taa_initial_released_mol)
        if release_model is not None and self.taa_total_releasable_mol <= 0.0:
            raise ValueError("no remaining TAA for dynamic release")
        if self.bulk_phases_enabled or self.bulk_gold_only:
            baseline_amounts = list(self.bulk.amounts)
            baseline_inv = list(self.initial_inventory)
            prefix = f"{self.series}_{ledger.sieve_scenario}_{ledger.density_scenario}"
            if self.bulk_gold_only:
                self.bulk = chemistry.initialize(
                    self.solution_input, 0.0, False, gold_only=True,
                    domain=f"{prefix}_bulk")
            else:
                self.bulk = chemistry.initialize(
                    self.solution_input, 0.0, True, domain=f"{prefix}_bulk")
            max_a = max(abs(a - b) for a, b in zip(self.bulk.amounts, baseline_amounts))
            if max_a > 1e-12 * max(1.0, max(abs(x) for x in baseline_amounts)):
                raise RuntimeError(f"bulk phase init changed solution amounts: {max_a}")
            self.initial_inventory = self.channel_inventory()
            scale = max(1.0, max(abs(x) for x in baseline_inv))
            max_i = max(abs(a - b) for a, b in zip(self.initial_inventory, baseline_inv))
            if max_i > 1e-11 * scale:
                raise RuntimeError(f"bulk phase init changed inventory: {max_i}")
            self.initial_water_kg = self.initial_inventory[12]
            split_charge = self.initial_inventory[10] + self.initial_inventory[11]
            self.initial_charge_scale = split_charge if split_charge > 1e-15 else 0.0
            self.initial_charge_adjustment_cl_mol = (
                self.initial_inventory[CHANNELS.index("Cl")]
                - ledger.row.elements_mol.get("Cl", 0.0))
            self.p0_balance = self._p0_balance()
        if self.release_model is not None:
            self._apply_release_target(0.0)

    def release_fraction(self, time_s: float) -> float:
        if self.release_model is None:
            return 0.0
        if not (isfinite(time_s) and time_s >= 0.0):
            raise ValueError("release time must be finite and nonnegative")
        frac = float(self.release_model(time_s))
        if not (isfinite(frac) and -1e-12 <= frac <= 1.0 + 1e-12):
            raise RuntimeError(f"invalid release fraction {frac} at {time_s}")
        return min(1.0, max(0.0, frac))

    def _apply_release_target(self, time_s: float) -> float:
        target = self.release_fraction(time_s) * self.taa_total_releasable_mol
        dn = target - self._released_mol
        if dn < -1e-14 * self.taa_total_releasable_mol:
            raise RuntimeError("release schedule decreased")
        if dn <= 0.0:
            self._released_mol = target
            return 0.0
        self._inject_taa_release(dn, time_s)
        self._released_mol = target
        return dn

    def advance_release_to(self, time_s: float) -> float:
        if self.release_model is None:
            return 0.0
        return self._apply_release_target(time_s)

    def _inject_taa_release(self, dn_mol: float, time_s: float) -> None:
        W = self.bulk_water_kg
        i_s = CHANNELS.index("S")
        i_h = CHANNELS.index("H")
        i_o = CHANNELS.index("O")
        i_w = CHANNELS.index("water")
        i_fe = CHANNELS.index("Fe")
        # CH3CSNH2 + 2 H2O -> C2H7NO2 + H2S; C/N co-product stays external.
        self.bulk.amounts[i_s] += dn_mol / W
        self.bulk.amounts[i_h] -= 2.0 * dn_mol / W
        self.bulk.amounts[i_o] -= 2.0 * dn_mol / W
        self.bulk.amounts[i_w] -= 2.0 * self._m_water_kg_mol * dn_mol / W
        if self.bulk.amounts[i_w] <= 0.0 or self.bulk.amounts[i_h] < 0.0 or self.bulk.amounts[i_o] < 0.0:
            raise RuntimeError("TAA release exhausted solvent or H/O")
        self.initial_inventory[i_s] += dn_mol
        self.initial_inventory[i_h] -= 2.0 * dn_mol
        self.initial_inventory[i_o] -= 2.0 * dn_mol
        self.initial_inventory[i_w] -= 2.0 * self._m_water_kg_mol * dn_mol
        self.initial_water_kg = self.initial_inventory[i_w]
        self.source_net_mol["S"] += dn_mol
        self.source_net_mol["H"] -= 2.0 * dn_mol
        self.source_net_mol["O"] -= 2.0 * dn_mol
        self.source_net_mol["water_kg"] -= 2.0 * self._m_water_kg_mol * dn_mol
        self.p0_balance = self._p0_balance()
        dynamic_cumulative = self._released_mol + dn_mol
        total_cumulative = self.taa_initial_released_mol + dynamic_cumulative
        self.source_log.append({
            "time_s": float(time_s), "dn_mol": float(dn_mol),
            "dynamic_cumulative_mol": float(dynamic_cumulative),
            "total_released_mol": float(total_cumulative),
            "remaining_taa_mol": float(self.taa_nominal_total_mol - total_cumulative),
            "co_product_mol": float(total_cumulative),
            "water_removed_dynamic_kg": float(2.0 * self._m_water_kg_mol * dn_mol),
        })

    def bulk_phase_totals(self) -> dict[str, float]:
        raw = self.bulk.raw
        return {p: self.bulk_water_kg * m for p, m in phase_amounts(raw).items()}

    def _predict_shell_totals(self, init_by_class, p_old_by_class, scales):
        """Predict shell total inventories from the current bulk equilibrium."""
        predicted = []
        try:
            probe = copy.deepcopy(self.bulk)
            from . import pilot_chc
            bulk_eq = (self.chemistry.speciate_inert(probe) if pilot_chc.enabled()
                       else self.chemistry.react(probe))
            b_bulk = np.asarray(bulk_eq.amounts, dtype=float)
            if not np.all(np.isfinite(b_bulk)):
                raise RuntimeError("nonfinite bulk equilibrium predictor")
        except Exception:
            b_bulk = None
        for j in range(len(self.classes)):
            total_old = (init_by_class[j][:, list(ACTIVE)]
                         + p_old_by_class[j] @ MATRIX[:, list(ACTIVE)])
            if b_bulk is None:
                predicted.append(total_old.copy())
                continue
            guess = p_old_by_class[j] @ MATRIX[:, list(ACTIVE)] + b_bulk[list(ACTIVE)][None, :]
            guess = np.maximum(guess, 0.0)
            predicted.append(guess)
        return predicted

    def _solve_core(self, dt: float, guess_mode: str):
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

        def build_full_totals(j, x_active):
            full = np.zeros((init_by_class[j].shape[0], N_CHANNELS), dtype=float)
            full[:, NONACTIVE] = profiles_nonactive[j][:, NONACTIVE]
            full[:, list(ACTIVE)] = x_active
            return full

        def evaluate_all(x_values, eq_prev=None, only_shell=None):
            eq_states = [[None] * init_by_class[j].shape[0] for j in range(len(classes))]
            b_eq = [np.zeros((init_by_class[j].shape[0], len(ACTIVE))) for j in range(len(classes))]
            p_eq = [np.zeros((init_by_class[j].shape[0], len(SOLVER_PHASES))) for j in range(len(classes))]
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

    def _solve(self, dt: float):
        try:
            return self._solve_core(dt, "bulk")
        except StepRejected:
            return self._solve_core(dt, "old")

    def snapshot(self) -> dict[str, Any]:
        snap = super().snapshot()
        snap["stage5"] = copy.deepcopy({
            "initial_inventory": self.initial_inventory,
            "initial_water_kg": self.initial_water_kg,
            "initial_charge_scale": self.initial_charge_scale,
            "initial_charge_adjustment_cl_mol": self.initial_charge_adjustment_cl_mol,
            "p0_balance": self.p0_balance,
            "_released_mol": self._released_mol,
            "source_log": self.source_log,
            "source_net_mol": self.source_net_mol,
        })
        return snap

    def restore(self, snapshot: dict[str, Any]) -> None:
        extra = copy.deepcopy(snapshot.get("stage5"))
        base = {k: v for k, v in snapshot.items() if k != "stage5"}
        super().restore(base)
        if extra is not None:
            self.initial_inventory = extra["initial_inventory"]
            self.initial_water_kg = extra["initial_water_kg"]
            self.initial_charge_scale = extra["initial_charge_scale"]
            self.initial_charge_adjustment_cl_mol = extra["initial_charge_adjustment_cl_mol"]
            self.p0_balance = extra["p0_balance"]
            self._released_mol = extra["_released_mol"]
            self.source_log = extra["source_log"]
            self.source_net_mol = extra["source_net_mol"]

    def checkpoint(self) -> dict[str, Any]:
        ck = super().checkpoint()
        ck["stage5"] = copy.deepcopy({
            "initial_inventory": self.initial_inventory,
            "initial_water_kg": self.initial_water_kg,
            "initial_charge_scale": self.initial_charge_scale,
            "initial_charge_adjustment_cl_mol": self.initial_charge_adjustment_cl_mol,
            "p0_balance": self.p0_balance,
            "_released_mol": self._released_mol,
            "source_log": self.source_log,
            "source_net_mol": self.source_net_mol,
            "release_metadata": self.release_metadata,
        })
        return ck

    def restore_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        extra = checkpoint.get("stage5")
        base = {k: v for k, v in checkpoint.items() if k != "stage5"}
        if extra is not None:
            self.initial_inventory = list(checkpoint["initial_inventory"])
            self.initial_water_kg = checkpoint["target_water_kg"]
        super().restore_checkpoint(base)
        if extra is not None:
            self.initial_inventory = list(extra["initial_inventory"])
            self.initial_water_kg = extra["initial_water_kg"]
            self.initial_charge_scale = extra["initial_charge_scale"]
            self.initial_charge_adjustment_cl_mol = extra["initial_charge_adjustment_cl_mol"]
            self.p0_balance = extra["p0_balance"]
            self._released_mol = extra["_released_mol"]
            self.source_log = extra["source_log"]
            self.source_net_mol = extra["source_net_mol"]
            if "release_metadata" in extra:
                self.release_metadata = extra["release_metadata"]
        self.p0_balance = self._p0_balance()
