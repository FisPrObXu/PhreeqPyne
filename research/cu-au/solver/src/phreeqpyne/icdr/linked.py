"""Three-domain equilibrium/diffusion scheduling on the shared native kernel.

States contain PHREEQC DUMP data on a fixed initial-water reference basis.
Transport conserves H, O and charge along with solute elements; pH and pe are
estimates in the saved state, never reimposed boundary conditions. Physical
extensive quantities equal dumped extensive quantities times capacity_kg.
"""
from __future__ import annotations

import copy
import ctypes
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .native import SphericalDiffusion

ELEMENTS = ("Na", "Cl", "K", "P", "Cu", "Fe", "S", "Au")
STOICH = {
    "Hematite": {"Fe": 2, "O": 3},
    "Pyrite": {"Fe": 1, "S": 2},
    "Chalcopyrite(alpha)": {"Cu": 1, "Fe": 1, "S": 2},
    "Bornite(alpha)": {"Cu": 5, "Fe": 1, "S": 4},
    "Magnetite": {"Fe": 3, "O": 4},
    "Chalcocite(alpha)": {"Cu": 2, "S": 1},
    "Au(element)": {"Au": 1},
    "Cu(element)": {"Cu": 1},
}
AU_SPECIES = ("Au(HS)2-", "AuHS", "AuCl", "AuCl2-", "AuCl3-2", "AuCl4-", "AuOH", "Au(OH)2-", "Au+", "Au+3")
GASES = ("H2O(g)", "H2S(g)", "H2(g)", "O2(g)", "HCl(g)", "Cl2(g)", "S2(g)", "SO2(g)")
CHANNELS = (*ELEMENTS, "H", "O", "charge_positive", "charge_negative", "water")
CHANNEL_UNITS = {c:("kg" if c=="water" else "eq" if c.startswith("charge_") else "mol") for c in CHANNELS}
CHEMISTRY_EXTENSIVE_SCALE = 1000.0


def scale_raw_extensive(raw, factor):
    """Change representative size, preserving molality and every phase/water ratio."""
    extensive={"-total_h","-total_o","-cb","-mass_water","-soln_vol","-total_alkalinity",
               "-moles","-delta","-initial_moles"}
    result=[];section=None
    for line in raw.splitlines():
        words=line.split()
        if words and words[0].startswith('-'):
            section=words[0]
        if len(words)==2 and (words[0] in extensive or (section in ("-totals","-assemblage_totals") and not words[0].startswith('-'))):
            try:
                line=" "*(len(line)-len(line.lstrip()))+words[0]+" "+format(float(words[1])*factor,".17g")
            except ValueError:
                pass
        result.append(line)
    return "\n".join(result)+"\n"


@dataclass
class ChemicalState:
    raw: str
    amounts: list[float]
    diagnostics: dict[str, float]
    domain: str = "shared"


class SavedStateChemistry:
    """IPhreeqc saved-state adapter; no floors, charge resets or fallback model."""

    def __init__(self, database: Path, dll: Path):
        from phreeqpy.iphreeqc.phreeqc_dll import IPhreeqc
        self.engine = IPhreeqc(str(dll))
        self.engine.load_database(str(database))
        self.engine.run_string("KNOBS\n -convergence_tolerance 1e-14\n -iterations 200\nEND\n")
        self._database, self._dll = str(database), str(dll)
        self._engines = {"shared":self.engine}
        self.lib = ctypes.CDLL(str(dll))
        self.lib.SetDumpStringOn.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.GetDumpString.argtypes = [ctypes.c_int]
        self.lib.GetDumpString.restype = ctypes.c_char_p
        self.lib.SetDumpStringOn(self.engine.id_, 1)
        headings = ["pH", "pe", "water_kg_per_reference_kg", "density_kg_L", *[f"aq_{e}_mol_per_kgw" for e in ELEMENTS]]
        expr = ['-LA("H+")', '-LA("e-")', 'TOT("water")', 'RHO', *[f'TOT("{e}")' for e in ELEMENTS]]
        for phase in STOICH:
            headings += [f"phase_{phase}_mol_per_reference_kg", f"SI_{phase}"]
            expr += [f'EQUI("{phase}")', f'SI("{phase}")']
        for species in AU_SPECIES:
            headings += [f"m_{species}", f"la_{species}"]
            expr += [f'MOL("{species}")', f'LA("{species}")']
        headings += [f"total_{e}_mol_per_reference_kg" for e in (*ELEMENTS,"H","O")]
        expr += [f'TOTMOLE("{e}")' for e in (*ELEMENTS,"H","O")]
        headings += ["Fe2_mol_per_kgw", "Fe3_mol_per_kgw", "Sminus2_mol_per_kgw", "S6_mol_per_kgw"]
        expr += ['TOT("Fe(2)")', 'TOT("Fe(3)")', 'TOT("S(-2)")', 'TOT("S(6)")']
        headings += ["water_activity", "ionic_strength_mol_kgw", "pressure_atm"]
        expr += ['ACT("H2O")', 'MU', 'PRESSURE']
        headings += [f"equilibrium_fugacity_{g}_atm" for g in GASES]
        expr += [f'SR("{g}")' for g in GASES]
        self.output = ("SELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n -headings "
                       + " ".join(headings) + "\n -start\n10 PUNCH " + ", ".join(expr) + "\n -end\n")

    def close(self):
        for engine in self._engines.values():
            engine.destroy_iphreeqc()
        self._engines.clear()

    def _activate(self, domain):
        # Separate instances prevent residual engine workspace from a different
        # cell becoming a numerical back-channel in a feedback intervention.
        if domain not in self._engines:
            from phreeqpy.iphreeqc.phreeqc_dll import IPhreeqc
            engine=IPhreeqc(self._dll)
            engine.load_database(self._database)
            engine.run_string("KNOBS\n -convergence_tolerance 1e-14\n -iterations 200\nEND\n")
            self.lib.SetDumpStringOn(engine.id_,1)
            self._engines[domain]=engine
        self.engine=self._engines[domain]

    def reset_engine(self, domain: str) -> None:
        """Rebuild a domain engine after IPhreeqc leaves a failed workspace unusable."""
        engine = self._engines.pop(domain, None)
        if engine is not None:
            engine.destroy_iphreeqc()
        self._activate(domain)

    def _read(self) -> ChemicalState:
        table = self.engine.get_selected_output_array()
        diagnostics = dict(zip(map(str, table[0]), map(float, table[-1]))) if len(table) > 1 else {}
        self.engine.run_string("DUMP\n -solution 1\n -equilibrium_phases 1\nEND\n")
        raw = self.lib.GetDumpString(self.engine.id_).decode()
        fields = {}
        totals = {}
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
                if base in ELEMENTS:
                    totals[base] = totals.get(base, 0.0) + float(words[1])
        cb = fields["-cb"]
        amounts = [totals.get(e, 0.0) for e in ELEMENTS] + [fields["-total_h"], fields["-total_o"], max(cb, 0), max(-cb, 0), fields["-mass_water"]]
        # DUMP is printed at DBL_DIG-1 precision upstream. Use selected-output
        # doubles for conserved amounts, especially H/O redox differences.
        for i,e in enumerate((*ELEMENTS,"H","O")):
            if f"total_{e}_mol_per_reference_kg" in diagnostics:
                amounts[i] = diagnostics[f"total_{e}_mol_per_reference_kg"]
        return ChemicalState(raw, amounts, diagnostics)

    def initialize(self, solution: dict, hematite_per_reference_kg: float, minerals: bool,
                   *, gold_only=False, domain="shared", excluded_phases=()) -> ChemicalState:
        self._activate(domain)
        self.engine.run_string("DELETE\n -all\nEND\n")
        lines = [self.output, "SOLUTION 1", " units mol/kgw", " -water 1"]
        for key, value in solution.items():
            if key in ("units", "water"):
                continue
            suffix = " charge" if key == "Cl" else ""
            lines.append(f" {key} {value:.17g}{suffix}")
        # Initial speciation only. Solids are introduced without an initial
        # equilibration pass: t=0 inventories are the declared inputs.
        lines += ["END"]
        self.engine.run_string("\n".join(lines))
        state = self._read()
        if minerals or gold_only:
            amounts = list(state.amounts)
            lines = ["EQUILIBRIUM_PHASES 1"]
            phases = ("Au(element)",) if gold_only else [p for p in STOICH if p not in excluded_phases]
            lines += [f" {p} 0 {hematite_per_reference_kg if p == 'Hematite' else 0:.17g}" for p in phases]
            lines += ["USE solution none", "END"]
            self.engine.run_string("\n".join(lines))
            state = self._read()
            state.amounts = amounts
        # Recover solution diagnostics without reacting the stored assemblage.
        state.domain = domain
        state.diagnostics = self.diagnose(state)
        return state

    def diagnose(self, state: ChemicalState) -> dict:
        # Fluid-only speciation for observation, never a second mineral pass.
        fluid = copy.deepcopy(state)
        fluid.raw = fluid.raw.split("EQUILIBRIUM_PHASES_RAW")[0]
        return self.react(fluid).diagnostics

    def react(self, state: ChemicalState) -> ChemicalState:
        self._activate(state.domain)
        # Reinitialize the nonlinear workspace from an identical, disposable
        # solution. It contributes no material: DELETE removes it before the
        # saved physical state is loaded. This makes restart independent of
        # which solution the engine solved previously.
        seed="SOLUTION 999\n units mol/kgw\n temp 240\n pressure 27\n pH 7\n pe 0\n Na 0.1\n Cl 0.1 charge\n"
        seed+="\n".join(f" {e} 1e-6" for e in ("K","P","Cu","Fe","S","Au"))+"\nEND\n"
        self.engine.run_string("DELETE\n -all\nEND\n"+seed)
        scale=CHEMISTRY_EXTENSIVE_SCALE
        a = dict(zip(CHANNELS, np.array(state.amounts)*scale))
        modify = ["SOLUTION_MODIFY 1", f" -total_h {a['H']:.17g}", f" -total_o {a['O']:.17g}",
                  f" -cb {a['charge_positive']-a['charge_negative']:.17g}", f" -mass_water {a['water']:.17g}", " -totals"]
        modify += [f"  {e} {a[e]:.17g}" for e in ELEMENTS]
        self.engine.run_string("DELETE\n -all\nEND\n" + scale_raw_extensive(state.raw,scale) + "\nEND\n" + self.output + "\n".join(modify) + "\nRUN_CELLS\n -cells 1\nEND\n")
        table = self.engine.get_selected_output_array()
        diagnostics = dict(zip(map(str, table[0]), map(float, table[-1])))
        result = self._read()
        result.amounts=(np.array(result.amounts)/scale).tolist()
        result.raw=scale_raw_extensive(result.raw,1/scale)
        for key in diagnostics:
            if key.endswith("_mol_per_reference_kg") or key=="water_kg_per_reference_kg":
                diagnostics[key]/=scale
        result.domain = state.domain
        result.diagnostics = diagnostics
        result.diagnostics["charge_solver_residual_eq_per_reference_kg"] = (
            result.amounts[-3]-result.amounts[-2] - (a['charge_positive']-a['charge_negative'])/scale)
        # The imposed charge imbalance is a conserved transport constraint.
        # Keep its target; do not feed nonlinear-solver roundoff back as charge.
        result.amounts[-3:-1] = state.amounts[-3:-1]
        return result

    def speciate_inert(self, state: ChemicalState) -> ChemicalState:
        """Equilibrate fluid while preserving an inaccessible solid inventory."""
        fluid = copy.deepcopy(state)
        parts = fluid.raw.split("EQUILIBRIUM_PHASES_RAW", 1)
        fluid.raw = parts[0]
        result = self.react(fluid)
        if len(parts) == 2:
            result.raw += "\nEQUILIBRIUM_PHASES_RAW" + parts[1]
        return result

    def react_accessible(self, state: ChemicalState, inactive=()) -> ChemicalState:
        """Equilibrate accessible phases, retaining every inaccessible RAW block.

        Inactive solids never enter the chemical engine's available material;
        they remain owned by the same physical domain and its inventory ledger.
        """
        inactive=set(inactive)
        if not inactive:return self.react(state)
        if inactive-set(STOICH):raise ValueError('unknown inactive mineral')
        fluid,header,blocks,footer=split_phase_blocks(state.raw)
        active={p:b for p,b in blocks.items() if p not in inactive}
        if not active:return self.speciate_inert(state)
        work=copy.deepcopy(state)
        elements={e:sum(STOICH[p].get(e,0) for p in active) for e in ('Au','Cu','Fe','O','S')}
        active_footer='  -eltList\n'+''.join(f'    {e} {n}\n' for e,n in elements.items() if n)
        active_footer+='  -assemblage_totals\nUSE mix none\nUSE reaction none\nUSE reaction_temperature none\nUSE reaction_pressure none\n'
        work.raw=fluid+header+''.join(active.values())+active_footer
        result=self.react(work)
        newfluid,newheader,newblocks,_=split_phase_blocks(result.raw)
        combined={p:(blocks[p] if p in inactive else newblocks[p]) for p in blocks}
        result.raw=newfluid+newheader+''.join(combined.values())+footer
        for p,n in phase_amounts(result.raw).items():
            result.diagnostics[f'phase_{p}_mol_per_reference_kg']=n
        return result


class LinkedEquilibriumModel:
    """Bulk -> reactive surface -> finite-bath spherical interior -> chemistry.

    Each cell reacts once per interval. Both transport solves are native
    backward Euler. Reactions use a single inventory owner (saved assemblage).
    Full chemical and flux states are restored on any rejection.
    """

    def __init__(self, chemistry: SavedStateChemistry, config: dict, original: dict,
                 *, internal_transport=True, internal_reaction=True, fixed_bulk=False,
                 surface_reaction=True, interior_feedback=True, bulk_gold=False, bulk_minerals=False):
        self.chemistry, self.config = chemistry, config
        self.internal_transport, self.internal_reaction, self.fixed_bulk = internal_transport, internal_reaction, fixed_bulk
        self.surface_reaction, self.interior_feedback, self.bulk_gold = surface_reaction, interior_feedback, bulk_gold
        self.bulk_minerals=bulk_minerals
        self.surface_inactive=tuple(config.get('surface_inactive_phases',()))
        self.interior_inactive=tuple(config.get('interior_inactive_phases',()))
        if (set(self.surface_inactive)|set(self.interior_inactive))-set(STOICH):
            raise ValueError('unknown inactive mineral')
        self.time_s = 0.0
        self.export = np.zeros(len(CHANNELS))
        n, r, phi = config["n_shells"], config["radius_m"], config["porosity"]
        # Optional smooth rim refinement changes only the native FV geometry.
        # p=1 preserves the original uniform grid exactly; p>1 resolves the rim.
        mesh_power = float(config.get("rim_mesh_power", 1.0))
        if not np.isfinite(mesh_power) or mesh_power < 1:
            raise ValueError("rim_mesh_power must be finite and >= 1")
        u = np.linspace(0, 1, n+1)
        self.faces = np.linspace(0, r, n+1) if mesh_power == 1 else r*(1-(1-u)**mesh_power)
        if 'radial_faces_fraction' in config:
            fractions=np.asarray(config['radial_faces_fraction'],dtype=float)
            if (len(fractions)!=n+1 or not np.all(np.isfinite(fractions)) or fractions[0]!=0
                    or fractions[-1]!=1 or not np.all(np.diff(fractions)>0)):
                raise ValueError('radial_faces_fraction must increase strictly from0 to1 with n_shells+1 faces')
            self.faces=r*fractions
        # Diagnostic node locations match native/icdr/src/geometry.cpp.
        self.centroids = .75*np.diff(self.faces**4)/np.diff(self.faces**3)
        volumes = 4*np.pi/3*np.diff(self.faces**3)
        self.capacity = volumes*phi*config["reference_water_density_kg_m3"]
        self.surface_capacity = config["surface_water_kg"]
        self.bulk_capacity = config["bulk_water_kg"]
        self.inner = SphericalDiffusion(self.faces, [phi]*n, self.capacity, len(CHANNELS))
        self.inner.set_diffusion(config["effective_diffusivity_m2_s"] if internal_transport else 0)
        # A one-cell native exchange with the same capacity/volume convention.
        # Its explicit synthetic sphere defines K=16*pi*D*r (m3/s).
        sr = (3*self.surface_capacity/config["reference_water_density_kg_m3"]/(4*np.pi))**(1/3)
        self.outer = SphericalDiffusion([0, sr], [1], [self.surface_capacity], len(CHANNELS))
        self.outer.set_diffusion(config["bulk_surface_diffusivity_m2_s"])
        bulk = dict(original["boundary_base"])
        bulk.update({e: p["start"] for e,p in original["boundary_interpolation"].items()})
        pore = dict(original["initial_pore_solution"])
        pore["Cu(2)"] *= config.get("initial_pore_cu_factor", 1.0)
        bulk["Fe(3)"] *= config.get("initial_fe_factor", 1.0)
        pore["Fe(3)"] *= config.get("initial_fe_factor", 1.0)
        bulk["S(-2)"] *= config.get("initial_sulfur_factor", 1.0)
        for solution in (bulk,pore):
            solution["pressure"] = config.get("pressure_atm", solution["pressure"])
            solution["pe"] += config.get("initial_pe_offset", 0.0)
        h = config["hematite_mol_per_kg_initial_water"]
        self.bulk = chemistry.initialize(bulk, 0, bulk_minerals, gold_only=bulk_gold, domain="bulk")
        excluded=config.get("excluded_phases",())
        self.surface = chemistry.initialize(pore, h, True, domain="surface",excluded_phases=excluded)
        self.cells = [chemistry.initialize(pore, h, True, domain=f"cell_{i}",excluded_phases=excluded) for i in range(n)]
        self.initial = self.inventory()
        original_cl = bulk["Cl"]*self.bulk_capacity + pore["Cl"]*(self.surface_capacity+sum(self.capacity))
        self.initial_charge_adjustment_cl_mol = self.initial["Cl"]-original_cl

    def close(self):
        self.inner.close()
        self.outer.close()

    def inventory(self):
        result = {e: 0.0 for e in (*ELEMENTS, "H", "O")}
        states = [(self.bulk, self.bulk_capacity), (self.surface, self.surface_capacity), *zip(self.cells, self.capacity)]
        for state, capacity in states:
            for i,e in enumerate((*ELEMENTS, "H", "O")):
                result[e] += state.amounts[i]*capacity
            # Parse the assemblage directly, rather than rounded output or a
            # diagnostic equilibrium performed only for display.
            for phase, moles in phase_amounts(state.raw).items():
                for e,v in STOICH[phase].items():
                    result[e] += moles*capacity*v
        for i,e in enumerate((*ELEMENTS, "H", "O")):
            result[e] += self.export[i]
        return result

    def snapshot(self):
        return copy.deepcopy((self.time_s, self.bulk, self.surface, self.cells, self.export))

    def restore(self, snapshot):
        self.time_s, self.bulk, self.surface, self.cells, self.export = copy.deepcopy(snapshot)

    def checkpoint(self):
        result={"time_s":self.time_s,"bulk":copy.deepcopy(vars(self.bulk)),
                "surface":copy.deepcopy(vars(self.surface)),"cells":[copy.deepcopy(vars(c)) for c in self.cells],
                "export":self.export.tolist(),"initial_inventory_mol":dict(self.initial),
                "capacity_kg":self.capacity.tolist(),"surface_capacity_kg":self.surface_capacity,
                "bulk_capacity_kg":self.bulk_capacity,"fixed_bulk":self.fixed_bulk,
                "internal_reaction":self.internal_reaction,"internal_transport":self.internal_transport,
                "surface_reaction":self.surface_reaction,"interior_feedback":self.interior_feedback,
                "bulk_gold":self.bulk_gold,"bulk_minerals":self.bulk_minerals,"channel_units":CHANNEL_UNITS,
                "radial_faces_m":self.faces.tolist()}
        if self.surface_inactive or self.interior_inactive:
            result.update(surface_inactive_phases=list(self.surface_inactive),interior_inactive_phases=list(self.interior_inactive))
        return result

    def restore_checkpoint(self, checkpoint):
        """Restore a JSON-roundtrippable accepted state, including all solids."""
        if (checkpoint.get("radial_faces_m",self.faces.tolist()) != self.faces.tolist()
                or checkpoint.get('surface_inactive_phases',[]) != list(self.surface_inactive)
                or checkpoint.get('interior_inactive_phases',[]) != list(self.interior_inactive)
                or checkpoint["capacity_kg"] != self.capacity.tolist()
                or checkpoint["surface_capacity_kg"] != self.surface_capacity
                or checkpoint["bulk_capacity_kg"] != self.bulk_capacity
                or checkpoint["fixed_bulk"] != self.fixed_bulk
                or checkpoint["internal_reaction"] != self.internal_reaction
                or checkpoint["internal_transport"] != self.internal_transport
                or checkpoint.get("surface_reaction",True) != self.surface_reaction
                or checkpoint.get("interior_feedback",True) != self.interior_feedback
                or checkpoint.get("bulk_gold",False) != self.bulk_gold
                or checkpoint.get("bulk_minerals",False) != self.bulk_minerals):
            raise ValueError("checkpoint geometry or coupling controls differ")
        self.restore((checkpoint["time_s"],ChemicalState(**checkpoint["bulk"]),
                      ChemicalState(**checkpoint["surface"]),[ChemicalState(**c) for c in checkpoint["cells"]],
                      np.array(checkpoint["export"])))
        self.initial = dict(checkpoint["initial_inventory_mol"])

    def step(self, dt: float):
        saved = self.snapshot()
        try:
            old_surface = np.array(self.surface.amounts)*self.surface_capacity
            self.outer.set_totals([self.surface.amounts])
            setter = self.outer.set_boundary_fixed_bath if self.fixed_bulk else self.outer.set_boundary_finite_bath
            setter(self.bulk.amounts, self.bulk_capacity, self.bulk_capacity/self.config["reference_water_density_kg_m3"])
            self.outer.capture_initial_state()
            self.outer.step(dt)
            self.surface.amounts = self.outer.totals()[0]
            bulk_transfer = np.array(self.surface.amounts)*self.surface_capacity-old_surface
            if self.fixed_bulk:
                self.export -= bulk_transfer
            else:
                self.bulk.amounts = self.outer.bath_totals()
                self.bulk = self.chemistry.react(self.bulk)
            surface_pass = (lambda s:self.chemistry.react_accessible(s,self.surface_inactive)) if self.surface_reaction else self.chemistry.speciate_inert
            surface_before_reaction = np.array(self.surface.amounts)*self.surface_capacity
            self.surface = surface_pass(self.surface)
            surface_reaction_change = np.array(self.surface.amounts)*self.surface_capacity-surface_before_reaction
            self.inner.set_totals([c.amounts for c in self.cells])
            boundary = self.inner.set_boundary_finite_bath if self.interior_feedback else self.inner.set_boundary_fixed_bath
            boundary(self.surface.amounts, self.surface_capacity,
                     self.surface_capacity/self.config["reference_water_density_kg_m3"])
            self.inner.capture_initial_state()
            before_cells = np.array([c.amounts for c in self.cells])*self.capacity[:,None]
            self.inner.step(dt)
            cell_transfer = np.array(self.inner.totals())*self.capacity[:,None]-before_cells
            # Use the native boundary flux, not a difference of large H/O
            # inventories, which would turn rounding into apparent D=0 flux.
            interior_transfer = np.array([-self.inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
            if self.interior_feedback:
                self.surface.amounts = self.inner.bath_totals()
            else:
                # Causal intervention: identical post-reaction surface composition
                # drives the interior, but a separately accounted external source
                # absorbs/supplies its flux. No unreported creation of matter.
                self.export -= interior_transfer
            for cell, amounts in zip(self.cells, self.inner.totals()):
                cell.amounts = amounts
            # Inert control still speciates fluid, with no stored mineral block.
            reaction = (lambda s:self.chemistry.react_accessible(s,self.interior_inactive)) if self.internal_reaction else self.chemistry.speciate_inert
            self.cells = self._react_cells(reaction)
            cell_reaction_change = np.array([c.amounts for c in self.cells])*self.capacity[:,None]-(before_cells+cell_transfer)
            inventory = self.inventory()
            drift = {e:(inventory[e]-self.initial[e])/max(abs(self.initial[e]), 1e-25) for e in inventory}
            if not all(np.isfinite(list(drift.values()))) or max(map(abs, drift.values())) > 1e-7:
                raise RuntimeError(f"linked conservation failed: {drift}")
            self.time_s += dt
            return {"bulk_to_surface_mol": bulk_transfer.tolist(), "surface_to_interior_mol": interior_transfer.tolist(),
                    "cell_net_transport_mol":cell_transfer.tolist(), "relative_drift": drift,
                    "surface_aqueous_reaction_change_mol":surface_reaction_change.tolist(),
                    "cell_aqueous_reaction_change_mol":cell_reaction_change.tolist(),
                    "face_inward_net_mol":np.vstack([np.zeros(len(CHANNELS)),np.cumsum(cell_transfer,axis=0)]).tolist()}
        except Exception:
            self.restore(saved)
            raise

    def _react_cells(self, reaction):
        """Execution hook; the default retains the original ordered serial map."""
        return [reaction(c) for c in self.cells]


def phase_amounts(raw: str) -> dict[str, float]:
    result = {}
    phase = None
    for line in raw.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "-component":
            phase = words[1]
        elif words[0] == "-moles" and phase in STOICH:
            result[phase] = float(words[1])
    return result


def split_phase_blocks(raw):
    """Separate the existing pure-phase RAW components without changing stocks."""
    fluid,marker,assembly=raw.partition('EQUILIBRIUM_PHASES_RAW')
    if not marker:return raw,'',{},''
    matches=list(re.finditer(r'(?m)^\s{2}-component\s+(\S+)[^\n]*\n',assembly))
    end=assembly.index('  -eltList')
    header=marker+assembly[:matches[0].start()]
    blocks={m.group(1):assembly[m.start():matches[i+1].start() if i+1<len(matches) else end]
            for i,m in enumerate(matches)}
    return fluid,header,blocks,assembly[end:]
