"""One-vessel coupled particle diffusion and PHREEQC chemistry.

The vessel has one bulk fluid state and, for each size class, one representative
spherical particle with ``n_shells`` finite-volume shells repeated ``count``
times. Only aqueous channels move in the native diffusion kernel; solids stay
with their owning cell and are conserved by closed PHREEQC reactions.

Multiple size classes share the same bulk by linear fixed-bath response probes:
for class j and channel e the native step gives an affine particle inventory
change ``Delta_j(b)=delta0_j+slope_j*b`` in the bulk concentration ``b``.
Solving all classes simultaneously for the new bulk concentration removes
class-order dependence. Every accepted step is checked against the exploration
controls; failed steps restore the complete accepted state.
"""
from __future__ import annotations

import copy
import csv
import json
from math import fsum, isfinite
from pathlib import Path
from typing import Any

import numpy as np

from phreeqpyne.icdr.linked import (
    CHANNELS, CHANNEL_UNITS, ELEMENTS, STOICH, ChemicalState, SavedStateChemistry,
    phase_amounts,
)
from phreeqpyne.icdr.native import SphericalDiffusion
from .exploration import Explore
from .loading import ROOT, VesselLedger

N_CHANNELS = len(CHANNELS)
ELEMENT_CHANNELS = (*ELEMENTS, "H", "O")


class StepRejected(RuntimeError):
    """Raised after a failed step has been completely rolled back."""


def recipe_pH(config: dict, series: str) -> float:
    with (ROOT / config["source_recipes_csv"]).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["series"] == series:
                return float(row["pH_calculated"])
    raise ValueError(f"missing recipe for series {series}")


def _external_atoms(ledger: VesselLedger) -> dict[str, float]:
    cfg = ledger.config
    atomic_formulas = cfg["formulas"]
    row = ledger.row
    f = ledger.external_taa_fraction
    n_taa = row.feed_mol["thioacetamide"]
    co_formula = cfg["taa_release"]["co_product_formula"]
    taa_formula = atomic_formulas["thioacetamide"]
    out: dict[str, float] = {}
    def add(formula, mol):
        for e, n in formula.items():
            out[e] = out.get(e, 0.0) + mol * n
    add(taa_formula, (1.0 - f) * n_taa)
    add(co_formula, f * n_taa)
    # A-series acetate buffer is unsupported by the selected database. Na from
    # sodium acetate is the one atom still represented in the aqueous surrogate;
    # the remaining C/H/O acetate formula stays in the explicit external ledger.
    if "CH3COOH" in row.feed_mol:
        add(atomic_formulas["CH3COOH"], row.feed_mol["CH3COOH"])
    if "CH3COONa" in row.feed_mol:
        f_na = atomic_formulas["CH3COONa"]
        add({e: n for e, n in f_na.items() if e != "Na"}, row.feed_mol["CH3COONa"])
    return out


class VesselModel:
    def __init__(self, ledger: VesselLedger, config: dict, chemistry: SavedStateChemistry):
        self.ledger = ledger
        self.config = config
        self.chemistry = chemistry
        config_path = ROOT / "cases/cfas/experiment/explore_v1.json"
        self.control = Explore(**json.loads(config_path.read_bytes())["controls"])
        conditions = config.get("one_grain_conditions")
        if conditions is None:
            manuscript = json.loads((ROOT / config["manuscript_config"]).read_bytes())
            self.temperature_C = float(manuscript["conditions"]["T_C"])
            self.pressure_bar = float(manuscript["conditions"]["P_autogenous_approx_bar"])
        else:
            self.temperature_C = conditions["temperature_C"]
            self.pressure_bar = conditions["pressure_bar"]
        self.series = ledger.row.series
        self.volume_name = ledger.row.volume_name
        self.density_scenario = ledger.density_scenario
        self.scenarios = {
            "sieve": ledger.sieve_scenario,
            "taa": config["taa_release"]["scenarios"],
        }
        loading = ledger.row
        atomic = config["atomic_g_mol"]
        m_water = (2 * atomic["H"] + atomic["O"]) * 1e-3
        n_taa = loading.feed_mol["thioacetamide"]
        f_taa = ledger.external_taa_fraction
        # TAA hydrolysis consumes 2 H2O per released mole. The unreleased TAA
        # and the C/N co-product stay in the external ledger; the remaining
        # solvent water is the chemical subsystem's water inventory.
        self.consumed_water_kg = 2.0 * f_taa * n_taa * m_water
        self.chemical_water_kg = loading.water_kg - self.consumed_water_kg
        if self.chemical_water_kg <= 0:
            raise ValueError("consumed water exceeds solvent")
        water_scale = self.chemical_water_kg / loading.water_kg
        self.bulk_water_kg = ledger.bulk_water_kg * water_scale
        self.bulk_volume_m3 = ledger.bulk_solution_volume_m3 * water_scale
        self.total_pore_water_kg = ledger.pore_water_kg * water_scale
        self.classes_geometry = []
        class_capacities = []
        for c in ledger.population.classes:
            caps = tuple(w * water_scale for w in c.shell_water_kg)
            class_capacities.append(caps)
        total_pore = fsum(c.count * fsum(caps) for c, caps in
                          zip(ledger.population.classes, class_capacities))
        self.total_pore_water_kg = total_pore
        if total_pore >= self.chemical_water_kg:
            raise ValueError("pore water exceeds chemical water")
        self.bulk_water_kg = self.chemical_water_kg - total_pore
        # Uniform initial solution molality over bulk and all pore water.
        W = self.chemical_water_kg
        pH = recipe_pH(config, self.series) if conditions is None else conditions["initial_pH_guess"]
        solution: dict[str, Any] = {
            "temp": self.temperature_C, "pressure": self.pressure_bar / 1.01325,
            "pH": pH, "pe": 0.0, "units": "mol/kgw", "water": 1.0,
            "Cl": loading.elements_mol.get("Cl", 0.0) / W,
        }
        for key, value in (
            ("Na", loading.elements_mol.get("Na", 0.0) / W),
            ("K", loading.elements_mol.get("K", 0.0) / W),
            ("P", loading.elements_mol.get("P", 0.0) / W),
            ("Cu(1)", loading.elements_mol.get("Cu", 0.0) / W),
            ("Au(3)", loading.elements_mol.get("Au", 0.0) / W),
        ):
            if value > 0:
                solution[key] = value
        if f_taa * n_taa > 0:
            solution["S(-2)"] = f_taa * n_taa / W
        self.solution_input = dict(solution)
        accessible_total = fsum(ledger.hem_accessible_per_class_mol)
        h_access_per_kgw = accessible_total / total_pore if accessible_total else 0.0
        prefix = f"{self.series}_{ledger.sieve_scenario}_{ledger.density_scenario}"
        from .model import pilot_chc
        if pilot_chc.enabled():
            self.bulk = chemistry.initialize(solution, 0.0, True,
                domain=f"{prefix}_bulk",
                excluded_phases=tuple(p for p in STOICH if p != pilot_chc.PHASE))
            if phase_amounts(self.bulk.raw) != {pilot_chc.PHASE: 0.0}:
                raise RuntimeError("bulk Chc initial stock invalid")
        else:
            self.bulk = chemistry.initialize(solution, 0.0, False, domain=f"{prefix}_bulk")
        self.classes: list[dict[str, Any]] = []
        self.kernels: list[SphericalDiffusion] = []
        for idx, (c, caps, acc_mol, inert_mol) in enumerate(zip(
                ledger.population.classes, class_capacities,
                ledger.hem_accessible_per_class_mol, ledger.hem_inaccessible_per_class_mol)):
            n_shell = c.faces_m
            # Scale pore volume with the solvent water left after TAA hydrolysis
            # so the native capacity m_i and geometric pore volume stay consistent.
            phi = [ledger.population.porosity * water_scale] * (len(n_shell) - 1)
            kernel = SphericalDiffusion(n_shell, phi, list(caps), N_CHANNELS)
            kernel.set_diffusion(float(config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"]))
            states = [chemistry.initialize(solution, h_access_per_kgw, True,
                                           domain=f"{prefix}_class{idx}_shell{k}")
                      for k in range(len(caps))]
            self.classes.append({
                "name": c.name,
                "geometry": c,
                "count": c.count,
                "capacities": caps,
                "kernel": kernel,
                "states": states,
                "inert_shell_mol": tuple(inert_mol * frac for frac in c.shell_volume_fraction),
            })
            self.kernels.append(kernel)
        self.external_atoms = _external_atoms(ledger)
        self.time_s = 0.0
        self.accepted_steps = 0
        self.rejected_total = 0
        self.rejections_streak = 0
        self.chemical_water_change_kg = 0.0
        self.cumulative_bulk_transport_mol = [0.0] * N_CHANNELS
        self.cumulative_class_transport_mol = [[0.0] * N_CHANNELS for _ in self.classes]
        self.initial_inventory = self.channel_inventory()
        self.initial_water_kg = self.initial_inventory[12]
        split_charge_scale = self.initial_inventory[10] + self.initial_inventory[11]
        # Cl charge balancing leaves only solver roundoff in the split charge
        # channels; treat that as the zero scale for which the control is blank.
        self.initial_charge_scale = split_charge_scale if split_charge_scale > 1e-15 else 0.0
        self.initial_charge_adjustment_cl_mol = (
            self.initial_inventory[CHANNELS.index("Cl")] - loading.elements_mol.get("Cl", 0.0))
        self.p0_balance = self._p0_balance()

    # -- inventory and diagnostics ------------------------------------------------
    def _region_totals(self, state: ChemicalState, capacity: float) -> list[float]:
        vals = [capacity * state.amounts[i] for i in range(N_CHANNELS)]
        for phase, moles in phase_amounts(state.raw).items():
            for e, n in STOICH[phase].items():
                vals[CHANNELS.index(e)] += capacity * moles * n
        return vals

    def channel_inventory(self) -> list[float]:
        inv = self._region_totals(self.bulk, self.bulk_water_kg)
        for item in self.classes:
            capacity_sum = fsum(item["capacities"])
            # Sum shell totals with their own capacities, not one capacity.
            for state, cap in zip(item["states"], item["capacities"]):
                sub = self._region_totals(state, cap * item["count"])
                inv = [a + b for a, b in zip(inv, sub)]
            for shell_mol, frac_ignored in zip(item["inert_shell_mol"], item["capacities"]):
                inv[CHANNELS.index("Fe")] += 2.0 * shell_mol
                inv[CHANNELS.index("O")] += 3.0 * shell_mol
        return inv

    def _p0_balance(self) -> dict[str, dict[str, float]]:
        inv = self.initial_inventory
        out: dict[str, dict[str, float]] = {}
        for e in (*ELEMENTS, "H", "O"):
            model = inv[CHANNELS.index(e)] + self.external_atoms.get(e, 0.0)
            feed = self.ledger.row.elements_mol.get(e, 0.0)
            out[e] = {"chemical_inventory_mol": inv[CHANNELS.index(e)],
                      "external_mol": self.external_atoms.get(e, 0.0),
                      "model_total_mol": model, "p0_loading_mol": feed,
                      "difference_mol": model - feed}
        for e in ("C", "N"):
            model = self.external_atoms.get(e, 0.0)
            feed = self.ledger.row.elements_mol.get(e, 0.0)
            out[e] = {"model_total_mol": model, "p0_loading_mol": feed,
                      "difference_mol": model - feed}
        return out

    # -- snapshot / checkpoint ----------------------------------------------------
    @staticmethod
    def _state_copy(state: ChemicalState) -> ChemicalState:
        return ChemicalState(copy.deepcopy(state.raw), list(state.amounts),
                             copy.deepcopy(state.diagnostics), state.domain)

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "time_s": self.time_s,
            "bulk": self.bulk,
            "classes": [{"states": item["states"]} for item in self.classes],
            "chemical_water_change_kg": self.chemical_water_change_kg,
            "cumulative_bulk_transport_mol": self.cumulative_bulk_transport_mol,
            "cumulative_class_transport_mol": self.cumulative_class_transport_mol,
            "accepted_steps": self.accepted_steps,
            "rejected_total": self.rejected_total,
            "rejections_streak": self.rejections_streak,
        })

    def restore(self, snapshot: dict[str, Any]) -> None:
        data = copy.deepcopy(snapshot)
        self.time_s = data["time_s"]
        self.bulk = data["bulk"]
        for item, target in zip(self.classes, data["classes"]):
            item["states"] = target["states"]
        self.chemical_water_change_kg = data["chemical_water_change_kg"]
        self.cumulative_bulk_transport_mol = data["cumulative_bulk_transport_mol"]
        self.cumulative_class_transport_mol = data["cumulative_class_transport_mol"]
        self.accepted_steps = data["accepted_steps"]
        self.rejected_total = data["rejected_total"]
        self.rejections_streak = data["rejections_streak"]

    def geometry_signature(self) -> dict[str, Any]:
        return {
            "series": self.series, "volume": self.volume_name,
            "density_scenario": self.density_scenario,
            "sieve": self.ledger.sieve_scenario,
            "temperature_C": self.temperature_C,
            "pressure_bar": self.pressure_bar,
            "taa_fraction": self.ledger.external_taa_fraction,
            "chemical_water_kg": self.chemical_water_kg,
            "bulk_water_kg": self.bulk_water_kg,
            "bulk_volume_m3": self.bulk_volume_m3,
            "classes": [{
                "name": item["name"], "count": item["count"],
                "capacities": list(item["capacities"]),
                "faces": list(item["geometry"].faces_m),
            } for item in self.classes],
        }

    def checkpoint(self) -> dict[str, Any]:
        def pack(state: ChemicalState) -> dict[str, Any]:
            return {"raw": state.raw, "amounts": list(state.amounts),
                    "diagnostics": dict(state.diagnostics), "domain": state.domain}
        return {
            "geometry_signature": self.geometry_signature(),
            "time_s": self.time_s,
            "bulk": pack(self.bulk),
            "classes": [{"name": item["name"],
                         "states": [pack(s) for s in item["states"]]}
                        for item in self.classes],
            "chemical_water_change_kg": self.chemical_water_change_kg,
            "cumulative_bulk_transport_mol": list(self.cumulative_bulk_transport_mol),
            "cumulative_class_transport_mol": [list(x) for x in self.cumulative_class_transport_mol],
            "accepted_steps": self.accepted_steps,
            "rejected_total": self.rejected_total,
            "rejections_streak": self.rejections_streak,
            "target_water_kg": self.initial_water_kg,
            "initial_inventory": list(self.initial_inventory),
        }

    def restore_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if checkpoint.get("geometry_signature") != self.geometry_signature():
            raise ValueError("checkpoint geometry or configuration differs")
        if checkpoint.get("target_water_kg") != self.initial_water_kg:
            raise ValueError("checkpoint initial water target differs")
        if checkpoint.get("initial_inventory") != self.initial_inventory:
            raise ValueError("checkpoint initial inventory differs")
        saved_classes = checkpoint["classes"]
        if [c.get("name") for c in saved_classes] != [c["name"] for c in self.classes]:
            raise ValueError("size classes differ")
        for item, saved in zip(self.classes, saved_classes):
            if len(saved["states"]) != len(item["states"]):
                raise ValueError("shell count differs")
        def unpack(d):
            return ChemicalState(d["raw"], list(d["amounts"]), dict(d["diagnostics"]),
                                 d.get("domain", "shared"))
        # Parse the complete checkpoint before mutating any live state.
        bulk = unpack(checkpoint["bulk"])
        class_states = [[unpack(state) for state in saved["states"]] for saved in saved_classes]
        time_s = checkpoint["time_s"]
        water_change = checkpoint["chemical_water_change_kg"]
        bulk_transport = list(checkpoint["cumulative_bulk_transport_mol"])
        class_transport = [list(x) for x in checkpoint["cumulative_class_transport_mol"]]
        accepted = checkpoint["accepted_steps"]
        rejected = checkpoint["rejected_total"]
        streak = checkpoint.get("rejections_streak", 0)
        self.time_s = time_s
        self.bulk = bulk
        for item, states in zip(self.classes, class_states):
            item["states"] = states
        self.chemical_water_change_kg = water_change
        self.cumulative_bulk_transport_mol = bulk_transport
        self.cumulative_class_transport_mol = class_transport
        self.accepted_steps = accepted
        self.rejected_total = rejected
        self.rejections_streak = streak
        self.p0_balance = self._p0_balance()

    # -- coupled transport --------------------------------------------------------
    def _probe_class(self, item: dict[str, Any], dt: float):
        states = item["states"]
        init = np.array([s.amounts for s in states], dtype=float)
        caps = np.array(item["capacities"], dtype=float)
        kernel = item["kernel"]
        kernel.set_diffusion(float(self.config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"]))
        def run(bath_value: float):
            bath = np.full(N_CHANNELS, float(bath_value))
            kernel.set_totals(init.tolist())
            kernel.set_boundary_fixed_bath(bath.tolist(), self.bulk_water_kg, self.bulk_volume_m3)
            kernel.capture_initial_state()
            kernel.step(dt)
            profile = np.array(kernel.totals(), dtype=float)
            delta = np.sum(caps[:, None] * (profile - init), axis=0)
            return profile, delta
        prof0, d0 = run(0.0)
        prof1, d1 = run(1.0)
        slope = d1 - d0
        return init, prof0, prof1, d0, slope

    def _local_rows(self, pre_totals, post_totals, expected_water_kg):
        rows = []
        for pre, post, water_kg in zip(pre_totals, post_totals, expected_water_kg):
            for e in ELEMENT_CHANNELS:
                i = CHANNELS.index(e)
                expected = max(0.0, float(pre[i]))
                residual = float(post[i] - pre[i])
                rows.append((residual, expected, water_kg))
        return rows

    def step(self, dt: float) -> dict[str, Any]:
        if not (isfinite(dt) and dt > 0):
            raise ValueError("dt must be finite and positive")
        saved = self.snapshot()
        try:
            old_bulk = np.array(self.bulk.amounts, dtype=float)
            probes = []
            sum_delta0 = np.zeros(N_CHANNELS)
            sum_slope = np.zeros(N_CHANNELS)
            for item in self.classes:
                init, prof0, prof1, d0, slope = self._probe_class(item, dt)
                if not (np.all(np.isfinite(prof0)) and np.all(np.isfinite(prof1))
                        and np.all(np.isfinite(d0)) and np.all(np.isfinite(slope))):
                    raise StepRejected("nonfinite native transport probe")
                probes.append((item, init, prof0, prof1))
                sum_delta0 += item["count"] * d0
                sum_slope += item["count"] * slope
            denom = 1.0 + sum_slope / self.bulk_water_kg
            if (not np.all(np.isfinite(denom))
                    or np.any(np.abs(denom) < 1e-12)):
                raise StepRejected("singular shared-bulk transport denominator")
            new_bulk = (old_bulk - sum_delta0 / self.bulk_water_kg) / denom
            if not np.all(np.isfinite(new_bulk)):
                raise StepRejected("nonfinite bulk concentration")
            for i in range(N_CHANNELS):
                if new_bulk[i] < 0:
                    tol = 1e-13 * max(1.0, abs(old_bulk[i]))
                    if new_bulk[i] < -tol:
                        raise StepRejected(f"negative bulk channel {CHANNELS[i]}: {new_bulk[i]}")
                    new_bulk[i] = 0.0
            # Apply affine shell profiles and verify non-negativity.
            new_profiles = []
            total_particle_change = np.zeros(N_CHANNELS)
            for item, init, prof0, prof1 in probes:
                prof = prof0 + new_bulk[None, :] * (prof1 - prof0)
                if not np.all(np.isfinite(prof)):
                    raise StepRejected("nonfinite shell profile")
                for i in range(N_CHANNELS):
                    bad = prof[:, i] < -1e-13 * np.maximum(1.0, np.abs(init[:, i]))
                    if np.any(bad):
                        raise StepRejected(f"negative shell channel {CHANNELS[i]}")
                prof = np.where(prof < 0, 0.0, prof)
                caps = np.array(item["capacities"], dtype=float)
                change = item["count"] * np.sum(caps[:, None] * (prof - init), axis=0)
                total_particle_change += change
                new_profiles.append(prof)
            bulk_change = self.bulk_water_kg * (new_bulk - old_bulk)
            total_transport_change = bulk_change + total_particle_change
            scale_den = np.abs(bulk_change) + np.zeros(N_CHANNELS)
            for item, (_, init, _, _), prof in zip(self.classes, probes, new_profiles):
                caps = np.array(item["capacities"], dtype=float)
                scale_den += item["count"] * np.sum(caps[:, None] * np.abs(prof - init), axis=0)
            # Scale by transported flux, with the closed inventory as a floor so
            # roundoff on an almost empty channel (split charge_negative) cannot
            # masquerade as a full relative residual.
            transport_floor = np.abs(np.array(self.initial_inventory, dtype=float))
            denom_transport = np.maximum(scale_den, transport_floor)
            transport_scaled_residual = float(np.max(
                np.abs(total_transport_change) / np.where(denom_transport > 0, denom_transport, 1.0)))
            # Install transported states before chemistry. Keep raw phase blocks;
            # only aqueous totals change during transport.
            transported_bulk = self._state_copy(self.bulk)
            transported_bulk.amounts = new_bulk.tolist()
            pre_totals = [self._region_totals(transported_bulk, self.bulk_water_kg)]
            water_kg_pre = [self.bulk_water_kg * max(transported_bulk.amounts[12], 0.0)]
            self.bulk.amounts = new_bulk.tolist()
            for item, prof in zip(self.classes, new_profiles):
                for state, row in zip(item["states"], prof):
                    state.amounts = row.tolist()
                for state, cap in zip(item["states"], item["capacities"]):
                    pre_totals.append(self._region_totals(state, cap))
                    water_kg_pre.append(cap * max(state.amounts[12], 0.0))
            # Closed chemistry in every persistent PHREEQC domain.
            water_before = (self.channel_inventory()[12])
            self.bulk = self.chemistry.react(self.bulk)
            post_totals = [self._region_totals(self.bulk, self.bulk_water_kg)]
            for item in self.classes:
                new_states = []
                for state, cap in zip(item["states"], item["capacities"]):
                    reacted = self.chemistry.react(state)
                    new_states.append(reacted)
                    post_totals.append(self._region_totals(reacted, cap))
                item["states"] = new_states
            water_after = self.channel_inventory()[12]
            water_change_step = water_after - water_before
            self.chemical_water_change_kg += water_change_step
            # Local element conservation across every reacted cell.
            local_rows = self._local_rows(pre_totals, post_totals, water_kg_pre)
            inventory_now = self.channel_inventory()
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
            screen = self.control.screen(
                global_drift=global_drift, water_defect_kg=water_defect,
                water_scale_kg=self.initial_water_kg,
                charge_defect_eq=charge_defect,
                charge_scale_eq=self.initial_charge_scale,
                local_rows=local_rows,
                scaled_transport=transport_scaled_residual,
            )
            failed = [k for k, v in screen.items() if v is False]
            local_ratios = [abs(r) / self.control.local_limit_mol(exp, kg)
                            for r, exp, kg in local_rows]
            if failed:
                detail = (f"transport={transport_scaled_residual}, global={global_drift}, "
                          f"local_max={max(local_ratios) if local_ratios else 0.0}, "
                          f"water={water_defect}, charge={charge_defect}")
                raise StepRejected("exploration control failed: " + ", ".join(failed)
                                   + " (" + detail + ")")
            self.time_s += dt
            self.accepted_steps += 1
            self.rejections_streak = 0
            self.cumulative_bulk_transport_mol = [
                a + b for a, b in zip(self.cumulative_bulk_transport_mol, bulk_change.tolist())]
            for j, (item, (_, init, _, _), prof) in enumerate(zip(self.classes, probes, new_profiles)):
                caps = np.array(item["capacities"], dtype=float)
                change = (item["count"] * np.sum(caps[:, None] * (prof - init), axis=0)).tolist()
                self.cumulative_class_transport_mol[j] = [
                    a + b for a, b in zip(self.cumulative_class_transport_mol[j], change)]
            report = {
                "accepted": True,
                "time_s": self.time_s,
                "dt_s": dt,
                "checks": screen,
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
                "class_transport_change_mol": [x.tolist() for x in (
                    item["count"] * np.sum(np.array(item["capacities"])[:, None]
                                           * (prof - init), axis=0)
                    for item, (_, init, _, _), prof in zip(self.classes, probes, new_profiles))],
                "chemical_water_change_step_kg": water_change_step,
                "cumulative_chemical_water_change_kg": self.chemical_water_change_kg,
                "total_transport_change_mol": total_transport_change.tolist(),
            }
            return report
        except Exception:
            self.restore(saved)
            raise

    # -- adaptive controller ------------------------------------------------------
    def advance(self, end_time_s: float, *, initial_dt_s: float, max_dt_s: float,
                observation_times_s: tuple[float, ...] = (), max_steps: int | None = None) -> dict[str, Any]:
        if not (isfinite(end_time_s) and end_time_s > 0 and isfinite(initial_dt_s)
                and initial_dt_s > 0 and isfinite(max_dt_s) and max_dt_s >= initial_dt_s):
            raise ValueError("invalid run horizon or step bounds")
        events = sorted(float(t) for t in observation_times_s if float(t) > self.time_s)
        dt = initial_dt_s
        steps = 0
        observations = []
        stop_reason = "end_time"
        errors = []
        checkpoint = None
        last_report = None
        while self.time_s < end_time_s - 1e-15:
            if max_steps is not None and steps >= max_steps:
                stop_reason = "max_steps"
                break
            remaining = end_time_s - self.time_s
            next_event = next((t for t in events if t > self.time_s + 1e-15), None)
            limit = remaining if next_event is None else min(remaining, next_event - self.time_s)
            attempt = min(dt, max_dt_s, limit)
            if attempt <= 0:
                break
            before_rejections = self.rejections_streak
            try:
                report = self.step(attempt)
            except Exception as exc:
                self.rejected_total += 1
                self.rejections_streak += 1
                errors.append({"attempted_dt_s": attempt, "error": str(exc),
                               "time_s": self.time_s})
                proposal = self.control.step(
                    attempt, accepted=False, previous_rejections=before_rejections,
                    max_dt_s=max_dt_s, remaining_s=remaining)
                if proposal is None:
                    stop_reason = "max_rejections"
                    checkpoint = self.checkpoint()
                    break
                dt = proposal
                continue
            steps += 1
            self.rejections_streak = 0
            last_report = report
            reached_event = None
            if next_event is not None and abs(self.time_s - next_event) <= 1e-12 * max(1.0, abs(next_event)):
                reached_event = next_event
                observations.append({"event_time_s": next_event, "time_s": self.time_s,
                                     "checkpoint": self.checkpoint()})
            if self.time_s >= end_time_s - 1e-15:
                stop_reason = "end_time"
                break
            proposal = self.control.step(
                attempt, accepted=True, previous_rejections=0,
                max_dt_s=max_dt_s, remaining_s=end_time_s - self.time_s)
            if proposal is None:
                stop_reason = "no_proposal"
                break
            dt = proposal
        if checkpoint is None:
            checkpoint = self.checkpoint()
        return {"stop_reason": stop_reason, "time_s": self.time_s,
                "accepted_steps": self.accepted_steps, "rejected_total": self.rejected_total,
                "observations": observations,
                "observation_checkpoint_count": len(observations),
                "errors": errors, "checkpoint": checkpoint,
                "last_screen": last_report["checks"] if last_report else None}

    def close(self) -> None:
        for kernel in self.kernels:
            kernel.close()
        self.kernels.clear()
