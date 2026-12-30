"""Pyneral stage 10 chemistry core: explicit N(-3) and Acetate at 240 C.

Extends the Thermoddem baseline with the LLNL acetate block
(``ACETATE_EXTENSION``) so ammonium/ammonia and acetate/acetate complexes are
explicit aqueous species instead of a pH-shifted surrogate, and widens the
conserved channel layout from 13 to 15 channels by appending ``N`` (index 13)
and ``Acetate`` (index 14) AFTER the legacy charge/water channels.  Keeping
indices 0..12 unchanged keeps every hard-coded charge/water index in the
stage-05/09 vessel code valid.

The layout patch MUST run before any module that binds
``phreeqpyne.icdr.linked.CHANNELS`` / ``ELEMENTS`` at import time
(``phreeqpyne.particle.*``, ``particle_experiment``, ``stage5_core``,
``stage05_day``, ``stage09_moving_boundary``, the n2 solvers).  Import this
module first; ``install_stage10_channel_layout`` refuses to patch if one of
those modules is already loaded.

Channel semantics (after activation):
  Na Cl K P Cu Fe S Au H O charge_positive charge_negative water N Acetate
* Na..Au, N: element totals (TOTMOLE diagnostics);
* H, O: ``TOTMOLE("H"/"O")``, i.e. total H/O MINUS the acetate-bound atoms.
  Physical totals are ``H_phys = H + 3*Acetate`` and
  ``O_phys = O + 2*Acetate`` (probe identity, see VERIFICATION_LOG.md);
* N: ``TOTMOLE("N")``; Acetate: ``TOTMOLE("Acetate")`` (C2H3O2 moiety,
  ``C = 2*Acetate``).
"""
from __future__ import annotations

import copy
import sys
from math import isfinite
from pathlib import Path
from typing import Any, Callable

import numpy as np


import phreeqpyne.icdr.linked as _linked  # noqa: E402

LEGACY_ELEMENTS = ("Na", "Cl", "K", "P", "Cu", "Fe", "S", "Au")
LEGACY_CHANNELS = (
    "Na", "Cl", "K", "P", "Cu", "Fe", "S", "Au",
    "H", "O", "charge_positive", "charge_negative", "water")
STAGE10_ELEMENTS = ("Na", "Cl", "K", "P", "Cu", "Fe", "S", "Au", "N", "Acetate")
STAGE10_CHANNELS = (
    "Na", "Cl", "K", "P", "Cu", "Fe", "S", "Au",
    "H", "O", "charge_positive", "charge_negative", "water", "N", "Acetate")
STAGE10_CHANNEL_UNITS = {
    c: ("kg" if c == "water" else "eq" if c.startswith("charge_") else "mol")
    for c in STAGE10_CHANNELS}

_IDX_CHARGE_POS = STAGE10_CHANNELS.index("charge_positive")
_IDX_CHARGE_NEG = STAGE10_CHANNELS.index("charge_negative")
_IDX_WATER = STAGE10_CHANNELS.index("water")
_IDX_H = STAGE10_CHANNELS.index("H")
_IDX_O = STAGE10_CHANNELS.index("O")
_IDX_N = STAGE10_CHANNELS.index("N")
_IDX_ACETATE = STAGE10_CHANNELS.index("Acetate")


def install_stage10_channel_layout() -> None:
    """Widen the shared linked.CHANNELS layout to the 15-channel stage-10 one."""
    channels = tuple(_linked.CHANNELS)
    elements = tuple(_linked.ELEMENTS)
    if channels == STAGE10_CHANNELS:
        if elements != STAGE10_ELEMENTS:
            raise RuntimeError("stage-10 channel/element layout mismatch")
        return
    if channels != LEGACY_CHANNELS or elements != LEGACY_ELEMENTS:
        raise RuntimeError(
            "unexpected linked.py channel layout before stage-10 patch: "
            f"elements={elements}")
    # Imported channel widths are constants. Refuse a mixed-width process.
    conflicts = sorted(name for name in sys.modules if name in {
        "phreeqpyne.particle.vessel", "phreeqpyne.particle.coupled_vessel",
        "phreeqpyne.particle.step_audit", "phreeqpyne.particle.transport_residual",
        "phreeqpyne.icdr.targeted_coupling", "phreeqpyne.particle.model.vessel",
    })
    if conflicts:
        raise RuntimeError(
            "stage-10 channel layout must be installed before importing: "
            + ", ".join(conflicts))
    _linked.ELEMENTS = STAGE10_ELEMENTS
    _linked.CHANNELS = STAGE10_CHANNELS
    _linked.CHANNEL_UNITS = dict(STAGE10_CHANNEL_UNITS)


install_stage10_channel_layout()

from ..runtime import _ledger_row, _runtime_paths, loading_config
from .. import loading  # noqa: E402
from phreeqpyne.icdr.linked import (  # noqa: E402
    CHEMISTRY_EXTENSIVE_SCALE, CHANNELS, STOICH, ChemicalState,
    scale_raw_extensive,
)
from phreeqpyne.particle.vessel import StepRejected  # noqa: E402
from .vessel import (  # noqa: E402
    FEASIBILITY_V3, ExtendedChemistry, split_outer_ledger,
)
from .moving_boundary import MovingBoundaryVessel  # noqa: E402
from .transport_audit import install_v4_transport_audit  # noqa: E402
install_v4_transport_audit()
from . import numerics as s10n  # noqa: E402  (N-class numerics profile)
from phreeqpyne.particle.exploration import Explore  # noqa: E402

if tuple(CHANNELS) != STAGE10_CHANNELS:
    raise RuntimeError("imported CHANNELS do not match the stage-10 layout")

# LLNL aqueous acetate block appended to Thermoddem as a SOLUTION_MASTER_SPECIES
# + SOLUTION_SPECIES extension script; exercises 240 C speciation in
# tests/test_stage10_chemistry.py and the P1 speciation report.
ACETATE_EXTENSION = """
SOLUTION_MASTER_SPECIES
 Acetate HAcetate 0 Acetate 59.044
SOLUTION_SPECIES
 HAcetate = HAcetate
  -llnl_gamma 3
  log_k 0
 HAcetate = Acetate- + H+
  -llnl_gamma 4.5
  log_k -4.7572
  -delta_H 0
  -analytic -0.96597E+2 -0.34535E-1 0.19753E+4 0.38593E+2 0.3085E+2
 2 HAcetate + Cu+2 = Cu(Acetate)2 + 2 H+
  -llnl_gamma 3
  log_k -5.8824
  -analytic -2.6689e+1 1.8048e-3 -1.8244e+3 7.7008e+0 6.5408e+5
 2 HAcetate + Cu+ = Cu(Acetate)2- + 2 H+
  -llnl_gamma 4
  log_k -9.2139
  -analytic -3.2712e+2 -5.9087e-2 1.1386e+4 1.2017e+2 1.7777e+2
 3 HAcetate + Cu+2 = Cu(Acetate)3- + 3 H+
  -llnl_gamma 4
  log_k -9.3788
  -analytic 3.9475e+1 -6.2867e-3 -1.3233e+4 -1.0643e+1 2.1121e+6
 Cu+ + HAcetate = CuAcetate + H+
  -llnl_gamma 3
  log_k -4.4274
  -analytic 6.3784e+0 -4.5464e-4 -1.9995e+3 -2.8359e+0 2.7224e+5
 Cu+2 + HAcetate = CuAcetate+ + H+
  -llnl_gamma 4
  log_k -2.5252
  -analytic -1.493e+1 5.1278e-4 -3.4874e+2 4.3605e+0 2.3504e+5
 2 HAcetate + Fe+2 = Fe(Acetate)2 + 2 H+
  -llnl_gamma 3
  log_k -7.0295
  -analytic -2.9862e+1 1.3901e-3 -1.6908e+3 8.6283e+0 6.0125e+5
 Fe+2 + HAcetate = FeAcetate+ + H+
  -llnl_gamma 4
  log_k -3.4671
  -analytic -1.3781e+1 9.6253e-4 -7.531e+2 4.0135e+0 2.3416e+5
 2 HAcetate + K+ = K(Acetate)2- + 2 H+
  -llnl_gamma 4
  log_k -10.2914
  -analytic -2.3036e+2 -4.6369e-2 7.0305e+3 8.4997e+1 1.0977e+2
 K+ + HAcetate = KAcetate + H+
  -llnl_gamma 3
  log_k -5.0211
  -analytic -2.6676e-1 -3.2675e-3 -1.7143e+3 -7.1907e-3 1.7726e+5
 2 HAcetate + NH3 = NH4(Acetate)2- + H+
  -llnl_gamma 4
  log_k -0.1928
  -analytic 3.7137e+1 -1.2242e-2 -8.4764e+3 -8.4308e+0 1.3883e+6
 NH3 + HAcetate = NH4Acetate
  -llnl_gamma 3
  log_k 4.6964
  -analytic 1.4104e+1 -4.3664e-3 -1.0746e+3 -3.6999e+0 4.1428e+5
 2 HAcetate + Na+ = Na(Acetate)2- + 2 H+
  -llnl_gamma 4
  log_k -9.9989
  -analytic -2.9232e+2 -5.5708e-2 9.6601e+3 1.0772e+2 1.5082e+2
 Na+ + HAcetate = NaAcetate + H+
  -llnl_gamma 3
  log_k -4.8606
  -analytic 6.4833e+0 -1.8739e-3 -2.0902e+3 -2.6121e+0 2.399e+5
 2 HAcetate + Au+ = Au(Acetate)2- + 2 H+
  -llnl_gamma 4
  log_k -9.0013
  -analytic -2.2338e+2 -4.6312e-2 7.0942e+3 8.2606e+1 1.1076e+2
 Au+ + HAcetate = AuAcetate + H+
  -llnl_gamma 3
  log_k -4.3174
  -analytic -1.1812e+0 -4.112e-3 -1.4752e+3 4.5665e-1 1.7019e+5
END
"""

# Stage-05 base species plus N(-3)/N(5)/phosphate/acetate species.  Every name
# is accepted by PHREEQC MOL() on the extended chemistry (test_stage10_chemistry
# exercises all of them through the USER_PUNCH output; see VERIFICATION_LOG.md);
# Cu(NH3)2+ is absent from the Thermoddem database and is therefore NOT listed.
STAGE10_EXTRA_SPECIES = (
    # stage-05 diagnostics
    "H2S", "HS-", "SO4-2",
    "CuHS", "Cu(HS)2-", "CuCl+", "CuCl2", "CuCl2-", "CuCl3-2",
    "Fe+2", "Fe+3", "FeCl+", "FeCl2",
    "Au(HS)2-", "AuHS", "AuCl2-", "AuCl4-", "Au+", "Au+3",
    # nitrogen
    "NH4+", "NH3", "N2", "NO3-", "NO2-", "N2H5+",
    # orthophosphate
    "H3PO4", "H2PO4-", "HPO4-2", "PO4-3",
    "NaH2PO4", "NaHPO4-", "NaPO4-2",
    "KH2PO4", "KHPO4-", "KPO4-2",
    "CuH2PO4", "CuH2PO4+", "CuHPO4",
    # reduced phosphorus (P(-3)/P(2)/P(3) forms after redox equilibration)
    "PH3", "H2PO2-", "H2PO3-", "HPO3-2",
    # pyrophosphate (2 P per species; closes the P balance at 240 C)
    "H2P2O7-2", "H3P2O7-", "H4P2O7", "HP2O7-3", "P2O7-4",
    "Na2P2O7-2", "NaHP2O7-2", "NaP2O7-3", "KP2O7-3",
    # ammine / acetate
    "Cu(NH3)4+2",
    "HAcetate", "Acetate-",
    "NaAcetate", "Na(Acetate)2-", "KAcetate",
    "NH4Acetate", "NH4(Acetate)2-",
    "CuAcetate", "CuAcetate+", "Cu(Acetate)2", "Cu(Acetate)2-", "Cu(Acetate)3-",
    "FeAcetate+", "Fe(Acetate)2",
    "AuAcetate", "Au(Acetate)2-",
)

# P-bearing diagnostic species: (name, P atoms per species).
PHOSPHORUS_SPECIES = (
    ("H3PO4", 1), ("H2PO4-", 1), ("HPO4-2", 1), ("PO4-3", 1),
    ("NaH2PO4", 1), ("NaHPO4-", 1), ("NaPO4-2", 1),
    ("KH2PO4", 1), ("KHPO4-", 1), ("KPO4-2", 1),
    ("CuH2PO4", 1), ("CuH2PO4+", 1), ("CuHPO4", 1),
    ("PH3", 1), ("H2PO2-", 1), ("H2PO3-", 1), ("HPO3-2", 1),
    ("H2P2O7-2", 2), ("H3P2O7-", 2), ("H4P2O7", 2), ("HP2O7-3", 2),
    ("P2O7-4", 2), ("Na2P2O7-2", 2), ("NaHP2O7-2", 2), ("NaP2O7-3", 2),
    ("KP2O7-3", 2),
)


def normalize_engine_knobs(engine_knobs: dict | None) -> dict | None:
    """Validate optional PHREEQC KNOBS overrides (None keeps legacy input)."""
    if engine_knobs is None:
        return None
    tol = float(engine_knobs["convergence_tolerance"])
    it = int(engine_knobs["iterations"])
    if not (isfinite(tol) and tol > 0.0):
        raise ValueError(f"invalid engine convergence tolerance: {tol!r}")
    if it < 1:
        raise ValueError(f"invalid engine iteration cap: {it!r}")
    return {"convergence_tolerance": tol, "iterations": it}


def format_engine_knobs_block(engine_knobs: dict | None) -> str:
    if not engine_knobs:
        return ""
    return ("KNOBS\n"
            f" -convergence_tolerance {float(engine_knobs['convergence_tolerance']):.17g}\n"
            f" -iterations {int(engine_knobs['iterations'])}\n"
            "END")


class Stage10Chemistry(ExtendedChemistry):
    """ExtendedChemistry + acetate master species + 15-channel read/react.

    The acetate block is loaded into every domain engine that is created or
    reset, and the selected-output layout is inherited (already built from the
    patched 10-element ``linked.ELEMENTS``).  ``react`` seeds, reloads the RAW
    dump on the 1000x representative scale and re-imposes the conserved
    amounts exactly like the base adapter, except that the split-charge
    restoration uses the stage-10 channel indices 10:12 (N and Acetate now sit
    at 13/14 and the base ``[-3:-1]`` slice would hit water and N).
    """

    def __init__(self, database: Path, dll: Path, *,
                 extra_species=STAGE10_EXTRA_SPECIES,
                 engine_knobs: dict | None = None):
        knobs = normalize_engine_knobs(engine_knobs)
        self.extension_script = ACETATE_EXTENSION
        super().__init__(database, dll, extra_species=extra_species)
        self.engine.run_string(self.extension_script)
        self._ext_domains = {"shared"}
        self.solution_extras: dict[str, float] = {}
        self.pH_charge_mode = True
        self.engine_knobs = knobs

    def _engine_knobs_block(self) -> str:
        return format_engine_knobs_block(getattr(self, "engine_knobs", None))

    def _activate(self, domain):
        present = domain in self._engines
        super()._activate(domain)
        if (not present) or (domain not in self._ext_domains):
            self.engine.run_string(self.extension_script)
            self._ext_domains.add(domain)

    def reset_engine(self, domain: str) -> None:
        self._ext_domains.discard(domain)
        super().reset_engine(domain)

    def _charge_suffix(self, key: str) -> str:
        if self.pH_charge_mode:
            return " charge" if key == "pH" else ""
        return " charge" if key == "Cl" else ""

    def _read(self) -> ChemicalState:
        table = self.engine.get_selected_output_array()
        diagnostics = (dict(zip(map(str, table[0]), map(float, table[-1])))
                       if len(table) > 1 else {})
        self.engine.run_string("DUMP\n -solution 1\n -equilibrium_phases 1\nEND\n")
        raw = self.lib.GetDumpString(self.engine.id_).decode()
        fields: dict[str, float] = {}
        totals: dict[str, float] = {}
        element_set = set(STAGE10_ELEMENTS)
        section = None
        for line in raw.splitlines():
            words = line.split()
            if not words:
                continue
            if words[0].startswith("-"):
                section = words[0]
                if len(words) == 2:
                    try:
                        fields[section] = float(words[1])
                    except ValueError:
                        pass
            elif section == "-totals" and len(words) == 2:
                base = words[0].split("(")[0]
                if base in element_set:
                    totals[base] = totals.get(base, 0.0) + float(words[1])
        cb = fields["-cb"]
        amounts = [0.0] * len(STAGE10_CHANNELS)
        for e in STAGE10_ELEMENTS:
            amounts[STAGE10_CHANNELS.index(e)] = totals.get(e, 0.0)
        amounts[_IDX_H] = fields["-total_h"]
        amounts[_IDX_O] = fields["-total_o"]
        amounts[_IDX_CHARGE_POS] = max(cb, 0.0)
        amounts[_IDX_CHARGE_NEG] = max(-cb, 0.0)
        amounts[_IDX_WATER] = fields["-mass_water"]
        # DUMP is printed at DBL_DIG-1 precision upstream. Use selected-output
        # doubles for conserved amounts, especially H/O redox differences.
        for e in (*STAGE10_ELEMENTS, "H", "O"):
            key = f"total_{e}_mol_per_reference_kg"
            if key in diagnostics:
                amounts[STAGE10_CHANNELS.index(e)] = diagnostics[key]
        return ChemicalState(raw, amounts, diagnostics)

    def initialize(self, solution: dict, hematite_per_reference_kg: float,
                   minerals: bool, *, gold_only: bool = False,
                   domain: str = "shared", excluded_phases=()) -> ChemicalState:
        self._activate(domain)
        self.engine.run_string("DELETE\n -all\nEND\n")
        merged = dict(solution)
        for key, value in self.solution_extras.items():
            merged.setdefault(key, value)
        lines = [self.output]
        knobs_block = self._engine_knobs_block()
        if knobs_block:
            lines.append(knobs_block)
        lines += ["SOLUTION 1", " units mol/kgw", " -water 1"]
        for key, value in merged.items():
            if key in ("units", "water"):
                continue
            lines.append(f" {key} {value:.17g}{self._charge_suffix(key)}")
        # Initial speciation only. Solids are introduced without an initial
        # equilibration pass: t=0 inventories are the declared inputs.
        lines += ["END"]
        self.engine.run_string("\n".join(lines))
        state = self._read()
        if minerals or gold_only:
            amounts = list(state.amounts)
            lines = ["EQUILIBRIUM_PHASES 1"]
            phases = (("Au(element)",) if gold_only else
                      [p for p in STOICH if p not in excluded_phases])
            lines += [f" {p} 0 {hematite_per_reference_kg if p == 'Hematite' else 0:.17g}"
                      for p in phases]
            lines += ["USE solution none", "END"]
            self.engine.run_string("\n".join(lines))
            state = self._read()
            state.amounts = amounts
        state.domain = domain
        state.diagnostics = self.diagnose(state)
        return state

    def react(self, state: ChemicalState) -> ChemicalState:
        self._activate(state.domain)
        seed = ("SOLUTION 999\n units mol/kgw\n temp 240\n pressure 27\n pH 7\n pe 0\n"
                " Na 0.1\n Cl 0.1 charge\n"
                + "\n".join(f" {e} 1e-6" for e in ("K", "P", "Cu", "Fe", "S", "Au"))
                + "\nEND\n")
        self.engine.run_string("DELETE\n -all\nEND\n" + seed)
        scale = CHEMISTRY_EXTENSIVE_SCALE
        a = dict(zip(STAGE10_CHANNELS, np.array(state.amounts, dtype=float) * scale))
        modify = ["SOLUTION_MODIFY 1",
                  f" -total_h {a['H']:.17g}", f" -total_o {a['O']:.17g}",
                  f" -cb {a['charge_positive'] - a['charge_negative']:.17g}",
                  f" -mass_water {a['water']:.17g}", " -totals"]
        modify += [f"  {e} {a[e]:.17g}" for e in STAGE10_ELEMENTS]
        knobs_block = self._engine_knobs_block()
        knobs_part = (knobs_block + "\n") if knobs_block else ""
        self.engine.run_string(
            "DELETE\n -all\nEND\n" + scale_raw_extensive(state.raw, scale)
            + "\nEND\n" + self.output + ("\n" if knobs_block else "")
            + knobs_part + "\n".join(modify)
            + "\nRUN_CELLS\n -cells 1\nEND\n")
        return self._finish_react(state, a, scale)

    def _finish_react(self, state: ChemicalState, a: dict, scale: float) -> ChemicalState:
        """Read back the reacted cell on the ``scale`` extensive basis and
        restore the conserved channel conventions of ``react``."""
        table = self.engine.get_selected_output_array()
        diagnostics = (dict(zip(map(str, table[0]), map(float, table[-1])))
                       if len(table) > 1 else {})
        result = self._read()
        result.amounts = (np.array(result.amounts, dtype=float) / scale).tolist()
        result.raw = scale_raw_extensive(result.raw, 1.0 / scale)
        for key in diagnostics:
            if key.endswith("_mol_per_reference_kg") or key == "water_kg_per_reference_kg":
                diagnostics[key] /= scale
        result.domain = state.domain
        result.diagnostics = diagnostics
        result.diagnostics["charge_solver_residual_eq_per_reference_kg"] = (
            result.amounts[_IDX_CHARGE_POS] - result.amounts[_IDX_CHARGE_NEG]
            - (a["charge_positive"] - a["charge_negative"]) / scale)
        # The imposed charge imbalance is a conserved transport constraint.
        # Keep its target; do not feed nonlinear-solver roundoff back as charge.
        result.amounts[_IDX_CHARGE_POS:_IDX_CHARGE_NEG + 1] = (
            state.amounts[_IDX_CHARGE_POS:_IDX_CHARGE_NEG + 1])
        return result


def stage10_external_atoms(ledger) -> dict[str, float]:
    """Atoms that stay outside the model: only the UNRELEASED TAA fraction.

    The hydrolysed co-product (NH4+ + acetate) is now represented explicitly by
    the N and Acetate channels, so it is no longer external, and the A-series
    acetate buffer is fully represented in solution.
    """
    cfg = ledger.config
    f = float(ledger.external_taa_fraction)
    n_taa = float(ledger.row.feed_mol["thioacetamide"])
    formula = cfg["formulas"]["thioacetamide"]
    out: dict[str, float] = {}
    for e, n in formula.items():
        out[e] = out.get(e, 0.0) + (1.0 - f) * n_taa * float(n)
    return out


class Stage10VesselMixin:
    """Replaces the stage-05 external ledger and TAA source for stage 10."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.external_atoms = stage10_external_atoms(self.ledger)
        self.source_net_mol.setdefault("N", 0.0)
        self.source_net_mol.setdefault("Acetate", 0.0)
        self.p0_balance = self._p0_balance()

    def remaining_taa(self, released=None):
        """Residual external molecules in mol per vessel, including at initialization."""
        nominal = float(self.ledger.row.feed_mol["thioacetamide"])
        available = nominal - nominal * float(self.ledger.external_taa_fraction)
        used = getattr(self, "_released_mol", 0.0) if released is None else released
        if not (0.0 <= used <= available and isfinite(available)):
            raise ValueError("TAA release outside the remaining external reservoir")
        return available - used

    def external_inventory(self, released=None):
        if self.config.get("inventory_ledger") != "remaining_taa_v1":
            return stage10_external_atoms(self.ledger)
        left = self.remaining_taa(released)
        return {e: left * float(n) for e, n in
                self.config["formulas"]["thioacetamide"].items()}

    def _p0_balance(self, released=None) -> dict[str, dict[str, float]]:
        inv = self.initial_inventory
        ext = self.external_inventory(released)
        feed = self.ledger.row.elements_mol
        out: dict[str, dict[str, float]] = {}
        for e in ("Na", "Cl", "K", "P", "Fe", "Cu", "S", "Au", "N"):
            i = STAGE10_CHANNELS.index(e)
            model = inv[i] + ext.get(e, 0.0)
            out[e] = {
                "chemical_inventory_mol": inv[i],
                "external_mol": ext.get(e, 0.0),
                "model_total_mol": model,
                "p0_loading_mol": feed.get(e, 0.0),
                "difference_mol": model - feed.get(e, 0.0),
            }
        ac_total = inv[_IDX_ACETATE]
        out["Acetate"] = {
            "chemical_inventory_mol": ac_total,
            "external_mol": 0.0,
            "model_total_mol": ac_total,
            "p0_loading_mol": feed.get("C", 0.0) / 2.0,
            "difference_mol": ac_total - feed.get("C", 0.0) / 2.0,
            "note": "acetate moiety channel; p0 loading = total feed C / 2",
        }
        if self.config.get("inventory_ledger") == "remaining_taa_v1":
            # The C/2 ledger includes unreleased precursor equivalents, not extra aqueous Ac.
            equivalent = ext.get("C", 0.0) / 2.0
            out["Acetate"].update(
                external_mol=equivalent, model_total_mol=ac_total + equivalent,
                difference_mol=ac_total + equivalent - feed.get("C", 0.0) / 2.0,
                note="C/2 equivalents including unreleased TAA, chemical inventory is acetate only")
        h_model = inv[_IDX_H] + 3.0 * ac_total + ext.get("H", 0.0)
        o_model = inv[_IDX_O] + 2.0 * ac_total + ext.get("O", 0.0)
        c_model = 2.0 * ac_total + ext.get("C", 0.0)
        for e, model, chem, note in (
                ("H", h_model, inv[_IDX_H],
                 {"hidden_acetate_h_mol": 3.0 * ac_total}),
                ("O", o_model, inv[_IDX_O],
                 {"hidden_acetate_o_mol": 2.0 * ac_total}),
                ("C", c_model, 2.0 * ac_total,
                 {"aqueous_acetate_c_mol": 2.0 * ac_total})):
            entry = {
                "chemical_inventory_mol": chem,
                "external_mol": ext.get(e, 0.0),
                "model_total_mol": model,
                "p0_loading_mol": feed.get(e, 0.0),
                "difference_mol": model - feed.get(e, 0.0),
            }
            entry.update(note)
            out[e] = entry
        return out

    def _inject_taa_release(self, dn_mol: float, time_s: float) -> None:
        """Closed stage-10 TAA source: CH3CSNH2 + 2H2O -> NH4+ + Ac- + H2S.

        Channel deltas per dn: S +1, N +1, Acetate +1, H +2 (physical H +5
        minus 3 acetate-bound H), O -2 (physical O 0 minus 2 acetate-bound O),
        water -2*m_water.  Physical checks: H = H_ch + 3*Ac: +2+3 = +5;
        O = O_ch + 2*Ac: -2+2 = 0.
        """
        W = self.bulk_water_kg
        i_s = STAGE10_CHANNELS.index("S")
        self.bulk.amounts[i_s] += dn_mol / W
        self.bulk.amounts[_IDX_N] += dn_mol / W
        self.bulk.amounts[_IDX_ACETATE] += dn_mol / W
        self.bulk.amounts[_IDX_H] += 2.0 * dn_mol / W
        self.bulk.amounts[_IDX_O] -= 2.0 * dn_mol / W
        self.bulk.amounts[_IDX_WATER] -= 2.0 * self._m_water_kg_mol * dn_mol / W
        if (self.bulk.amounts[_IDX_WATER] <= 0.0
                or self.bulk.amounts[_IDX_H] < 0.0
                or self.bulk.amounts[_IDX_O] < 0.0):
            raise RuntimeError("TAA release exhausted solvent or H/O")
        self.initial_inventory[i_s] += dn_mol
        self.initial_inventory[_IDX_N] += dn_mol
        self.initial_inventory[_IDX_ACETATE] += dn_mol
        self.initial_inventory[_IDX_H] += 2.0 * dn_mol
        self.initial_inventory[_IDX_O] -= 2.0 * dn_mol
        self.initial_inventory[_IDX_WATER] -= 2.0 * self._m_water_kg_mol * dn_mol
        self.initial_water_kg = self.initial_inventory[_IDX_WATER]
        net = self.source_net_mol
        net["S"] += dn_mol
        net["N"] = net.get("N", 0.0) + dn_mol
        net["Acetate"] = net.get("Acetate", 0.0) + dn_mol
        net["H"] += 2.0 * dn_mol
        net["O"] -= 2.0 * dn_mol
        net["water_kg"] -= 2.0 * self._m_water_kg_mol * dn_mol
        dynamic_cumulative = self._released_mol + dn_mol
        self.p0_balance = self._p0_balance(released=dynamic_cumulative)
        total_cumulative = self.taa_initial_released_mol + dynamic_cumulative
        self.source_log.append({
            "time_s": float(time_s), "dn_mol": float(dn_mol),
            "dynamic_cumulative_mol": float(dynamic_cumulative),
            "total_released_mol": float(total_cumulative),
            "remaining_taa_mol": float(self.taa_nominal_total_mol - total_cumulative),
            "co_product_mol": float(total_cumulative),
            "water_removed_dynamic_kg": float(2.0 * self._m_water_kg_mol * dn_mol),
        })


class Stage10MovingBoundaryVessel(Stage10VesselMixin, MovingBoundaryVessel):
    """MovingBoundaryVessel whose morph closure gate also covers N and Acetate.

    ``MovingBoundaryVessel._apply_morph`` computes ``max_element`` over
    ``range(10)`` (8 legacy elements + H + O).  With N/Acetate appended at
    indices 13/14 the parent gate does not see them, so this override re-measures
    the per-particle residuals of both extra channels on the same before/after
    inventory and folds them into the same closure tolerance and record.
    """

    def _apply_morph(self, dt: float) -> dict[str, Any]:
        inv_before = np.asarray(self.channel_inventory(), dtype=float)
        event = super()._apply_morph(dt)
        if not event.get("applied"):
            return event
        inv_after = np.asarray(self.channel_inventory(), dtype=float)
        total_count = sum(float(item["count"]) for item in self.classes)
        residual_pp = (inv_after - inv_before) / total_count
        n_pp = float(residual_pp[_IDX_N])
        ac_pp = float(residual_pp[_IDX_ACETATE])
        max_extra = max(abs(n_pp), abs(ac_pp))
        tol = float(self.morph_closure_tol)
        closure = event["closure"]
        closure["n_mol_per_particle"] = n_pp
        closure["acetate_mol_per_particle"] = ac_pp
        closure["max_extra_element_mol_per_particle"] = max_extra
        closure["passed"] = bool(closure["passed"] and max_extra <= tol)
        self.morph_closure_max["extra_element_mol_per_particle"] = max(
            float(self.morph_closure_max.get("extra_element_mol_per_particle", 0.0)),
            max_extra)
        if max_extra > tol:
            raise StepRejected(
                "morph conservation failed for stage-10 channels: "
                f"N={n_pp:.3e} mol/particle, Acetate={ac_pp:.3e} mol/particle, "
                f"tol={tol:.3e}")
        return event


def stage10_solution_extras(ledger) -> dict[str, float]:
    """Initial explicit N(-3)/Acetate molalities for a ledger's TAA fraction f."""
    cfg = ledger.config
    atomic = cfg["atomic_g_mol"]
    m_water = (2.0 * atomic["H"] + atomic["O"]) * 1e-3
    n_taa = float(ledger.row.feed_mol["thioacetamide"])
    f = float(ledger.external_taa_fraction)
    W = float(ledger.row.water_kg) - 2.0 * f * n_taa * m_water
    if not (isfinite(W) and W > 0.0):
        raise ValueError("chemical water must be positive")
    c_feed = float(ledger.row.elements_mol.get("C", 0.0))
    acetate_mol = c_feed / 2.0 - (1.0 - f) * n_taa
    if acetate_mol < -1e-6:
        raise ValueError("negative acetate-equivalent loading")
    extras: dict[str, float] = {}
    if f * n_taa > 0.0:
        extras["N(-3)"] = f * n_taa / W
    if acetate_mol > 1e-20:
        extras["Acetate"] = acetate_mol / W
    return extras


def apply_stage10_numerics(model, numerics: dict | None = None) -> dict:
    """Apply an effective N-class numerics profile to a stage-10 vessel.

    ``CoupledVessel.__init__`` forces ``negative_tolerance_mol = 0.0`` for
    ``candidate_feasible_v3``, so the profile value is written post-construction.
    Every Vessel/CoupledVessel/Stage5Vessel/MovingBoundaryVessel/Stage10Headspace
    consumer reads these attributes at use time (no snapshots at __init__).
    """
    if numerics is None:
        numerics = s10n.effective_numerics(None)
    if not isinstance(numerics, dict) or "solver_tol" not in numerics:
        raise ValueError("numerics must be an effective stage-10 numerics dict")
    profile = (numerics.get("_provenance") or {}).get("profile")
    if profile == "v6_stepcons":
        from . import conservation as s10step
        model.control = s10step.ExploreStepConsV6(**s10n.explore_kwargs(numerics))
    else:
        model.control = Explore(**s10n.explore_kwargs(numerics))
    model.negative_tolerance_mol = float(numerics["negative_tolerance_mol"])
    model.interface_rtol = float(numerics["interface_rtol"])
    model.interface_atol_mol = float(numerics["interface_atol_mol"])
    model.audit_tolerance = float(numerics["audit_tolerance"])
    model.equilibrium_abs_floor_mol_per_kg = float(
        numerics["equilibrium_abs_floor_mol_per_kg"])
    model.audit_floor_eps_factor = float(numerics["audit_floor_eps_factor"])
    model.tol = float(numerics["solver_tol"])
    model.max_iter = int(numerics["solver_max_iter"])
    model.eps_rel = float(numerics["solver_eps_rel"])
    if hasattr(model, "morph_closure_tol"):
        model.morph_closure_tol = float(numerics["closure_tol_per_particle"])
    if hasattr(model, "_cap_noise_rtol"):
        model._cap_noise_rtol = float(numerics["cap_noise_rtol"])
    if hasattr(model, "headspace_closure_tol"):
        model.headspace_closure_tol = float(
            numerics["headspace_closure_tol_per_particle"])
    model._numerics = {k: v for k, v in numerics.items() if not k.startswith("_")}
    model._numerics_provenance = copy.deepcopy(numerics.get("_provenance", {}))
    model.numerics_profile = model._numerics_provenance.get("profile")
    model.numerics_version = model._numerics_provenance.get("version")
    step_conservation = s10n.step_conservation_settings(numerics)
    model.step_conservation_settings = copy.deepcopy(step_conservation)
    if step_conservation.get("enabled"):
        model.step_conservation_rtol = float(step_conservation["rtol"])
        model.step_conservation_atol_mol = float(step_conservation["atol_mol"])
        model.step_conservation_mode = str(step_conservation["mode"])
        model.step_conservation_version = str(step_conservation["version"])
    return numerics


def build_stage10_model(
    series: str,
    *,
    taa_scenario: str = "none",
    bulk_phases: bool = False,
    split_outer_radius_um: float | None = None,
    diffusivity_factor: float = 1.0,
    release_model: Callable[[float], float] | None = None,
    release_metadata: dict | None = None,
    n_shells: int = 4,
    mesh_power: float = 1.0,
    porosity: float = 0.2,
    density: float = 1.05,
    sieve: str = "single_100um",
    extended: bool = True,
    pH_charge_mode: bool = True,
    chemistry_backend: str = "rm",
    rm_dll: Path | str | None = None,
    rm_mode: str = "persistent",
    mpi=None,
    rm_threads: int = 1,
    vessel_class: type = Stage10MovingBoundaryVessel,
    **kwargs,
):
    numerics = kwargs.pop("numerics", None)
    if numerics is None:
        numerics = s10n.effective_numerics(None)
    initial_equilibrium = kwargs.pop("initial_equilibrium", None)
    if initial_equilibrium is None:
        initial_equilibrium = s10n.is_advanced_profile(
            numerics.get("_provenance", {}).get("profile"))
    engine_knobs = s10n.engine_knobs(numerics)
    config = loading_config()
    if kwargs.pop("remaining_taa_v1", False):
        config = dict(config, inventory_ledger="remaining_taa_v1")
    if not (isfinite(diffusivity_factor) and diffusivity_factor > 0.0):
        raise ValueError("diffusivity factor must be finite and positive")
    if diffusivity_factor != 1.0:
        config = copy.deepcopy(config)
        config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"] = (
            float(config["physical_assumptions"]["effective_diffusivity_m2_s"]["value"])
            * float(diffusivity_factor))
    database, dll, paths = _runtime_paths(config)
    one_grain = kwargs.pop("one_grain_template", None)
    if one_grain is None:
        ledger = loading.build_ledger(
            config, _ledger_row(config, series, "8_plus_stock"),
            density_kg_L=density, density_scenario="main", sieve_scenario=sieve,
            taa_scenario=taa_scenario, n_shells=n_shells, mesh_power=mesh_power,
            porosity=porosity, inaccessible_fraction=0.0)
    else:
        from ..single_grain import prepare
        ledger = prepare(config, series, one_grain)
        config = ledger.config
    if split_outer_radius_um is not None:
        ledger = split_outer_ledger(ledger, float(split_outer_radius_um))
    if chemistry_backend == "rm":
        import hashlib
        from . import rm_chemistry as s10rm
        resolved_rm_dll = (Path(rm_dll) if rm_dll is not None
                           else Path(s10rm.DEFAULT_RM_DLL))
        mpi_ranks = 0 if mpi is None else int(getattr(mpi, "size", 1))
        rm_threads = int(rm_threads)
        if rm_threads < 1:
            raise ValueError(f"rm_threads must be >= 1, got {rm_threads}")
        if rm_threads > 1 and mpi_ranks > 1:
            raise ValueError("rm_threads and mpi_ranks>1 are mutually exclusive")
        if mpi_ranks > 1:
            chemistry = s10rm.Stage10MpiRmChemistry(
                database, dll, rm_dll=resolved_rm_dll, mode=rm_mode, mpi=mpi,
                engine_knobs=engine_knobs)
        else:
            chemistry = s10rm.Stage10RmChemistry(
                database, dll, rm_dll=resolved_rm_dll, mode=rm_mode,
                threads=rm_threads, engine_knobs=engine_knobs)
        paths = dict(paths)
        paths["chemistry_backend"] = "rm"
        paths["rm_dll_path"] = str(resolved_rm_dll)
        paths["rm_dll_sha256"] = hashlib.sha256(resolved_rm_dll.read_bytes()).hexdigest()
        paths["rm_mode"] = rm_mode
        paths["rm_threads"] = rm_threads
        if rm_threads > 1:
            paths["thread_layout"] = (
                f"main coordinator thread + {rm_threads} chemistry worker threads "
                "(round-robin domain slots), serial+OpenMP PhreeqcRM DLL, "
                "RM_Create(1, 1) modules")
        if mpi_ranks > 1:
            paths["mpi_ranks"] = mpi_ranks
            paths["mpi_layout"] = (
                f"rank 0 coordinator (no chemistry engine) + {mpi_ranks - 1} "
                "PhreeqcRM worker ranks, one RM_Create(1, MPI_COMM_SELF) module per domain")
    else:
        raise ValueError(f"unsupported chemistry_backend: {chemistry_backend!r}")
    chemistry.pH_charge_mode = bool(pH_charge_mode)
    chemistry.solution_extras = stage10_solution_extras(ledger)
    tol_pin = kwargs.pop("tol", None)
    max_iter_pin = kwargs.pop("max_iter", None)
    floor_pin = kwargs.pop("equilibrium_abs_floor_mol_per_kg", None)
    factor_pin = kwargs.pop("audit_floor_eps_factor", None)
    profile = (numerics.get("_provenance") or {}).get("profile")
    if profile == "v6_stepcons":
        from . import conservation as s10step
        if issubclass(vessel_class, s10step.StepConservationMixinV6):
            pass
        elif vessel_class is Stage10MovingBoundaryVessel:
            vessel_class = s10step.Stage10StepConsVesselV6
        else:
            raise ValueError(
                "v6_stepcons requires Stage10MovingBoundaryVessel or "
                f"step-conserving vessel class; got {vessel_class!r}")
    model = vessel_class(
        ledger, config, chemistry,
        bulk_phases=bulk_phases,
        release_model=release_model,
        release_metadata=release_metadata,
        tol=float(tol_pin if tol_pin is not None else numerics["solver_tol"]),
        max_iter=int(max_iter_pin if max_iter_pin is not None
                     else numerics["solver_max_iter"]),
        feasibility_version=kwargs.pop("feasibility_version", FEASIBILITY_V3),
        equilibrium_abs_floor_mol_per_kg=float(
            floor_pin if floor_pin is not None
            else numerics["equilibrium_abs_floor_mol_per_kg"]),
        audit_floor_eps_factor=float(
            factor_pin if factor_pin is not None
            else numerics["audit_floor_eps_factor"]),
        **kwargs)
    apply_stage10_numerics(model, numerics)
    if tol_pin is not None:
        model.tol = float(tol_pin)
    if max_iter_pin is not None:
        model.max_iter = int(max_iter_pin)
    if floor_pin is not None:
        model.equilibrium_abs_floor_mol_per_kg = float(floor_pin)
    if factor_pin is not None:
        model.audit_floor_eps_factor = float(factor_pin)
    if initial_equilibrium:
        from . import initial_equilibrium as s10ieq
        s10ieq.apply_initial_equilibrium(model)
    return model, chemistry, paths
