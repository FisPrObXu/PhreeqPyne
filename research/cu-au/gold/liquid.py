"""Pure aqueous speciation of a declared charge-constrained input after the worker exits."""
from pathlib import Path
import sys, os, json, math
from observe import CAND, G, RT, verify

sys.path.insert(0,str(CAND))
os.environ["PYNERAL_RUNTIME"]=str(RT)
os.environ["PHREEQPYNE_ICDR_LIBRARY"]=str(RT/"icdr.dll")
from phreeqpyne.particle.model import trajectory   # channel layout first
from phreeqpyne.particle.model.rm_chemistry import Stage10RmChemistry
from phreeqpyne.particle.runtime import _runtime_paths
from phreeqpyne.icdr.linked import CHANNELS, AU_SPECIES, ChemicalState

SPEC=tuple(AU_SPECIES)+("AuAcetate","Au(Acetate)2-")
ELEMENTS=tuple(CHANNELS[:10])+tuple(CHANNELS[13:])
PHASES={"Au":"Au(element)","Ccp":"Chalcopyrite(alpha)","Bn":"Bornite(alpha)","Chc":"Chalcocite(alpha)"}

def diag(d,ref,ledger=None):
    water=d["water_kg_per_reference_kg"]*ref
    aq=d["total_Au_mol_per_reference_kg"]*ref
    ms={"m_"+s:d[("sp_" if s.endswith("Acetate") or s=="Au(Acetate)2-" else "m_")+s] for s in SPEC}
    species=math.fsum(ms.values())*water
    diff=abs(species-aq)
    rel=diff/max(abs(aq),1.e-300)
    check=abs(d["aq_Au_mol_per_kgw"]*water-aq)
    si={"SI_"+n:d["SI_"+p] for n,p in PHASES.items()}
    valid=all(math.isfinite(x) and x>=0. for x in ms.values()) and water>0 and aq>=0
    missing=[key for key,x in si.items() if x==-99.99]
    valid=valid and all(map(math.isfinite,si.values())) and "SI_Au" not in missing
    for key in missing:
        si[key]=None
    ok=valid and (rel<1.e-12 or diff<1.e-30) and check<max(abs(aq)*1e-12,1e-30)
    out=dict(status="ok" if ok else "check_failed",SI_missing=",".join(missing),
             reference_kg=ref,water_kg=water,
             aq_Au_total_mol=aq,species_mol=species,species_error_mol=diff,species_relative_error=rel,
             TOT_times_water_error_mol=check,**ms,**si,pH=d["pH"],pe=d["pe"],
             la_Au_plus=d["la_Au+"],la_Au_3plus=d["la_Au+3"],pressure_atm=d["pressure_atm"])
    if aq>0:
        for label,names in (("HS",SPEC[:2]),("Cl",SPEC[2:6]),("OH",SPEC[6:8]),
                            ("free",SPEC[8:10]),("Ac",SPEC[10:])):
            out["fraction_"+label]=math.fsum(ms["m_"+n] for n in names)*water/aq
    if ledger is not None:
        out.update(ledger_water_kg=ledger[12]*ref,ledger_aq_Au_mol=ledger[7]*ref,
                   engine_minus_ledger_Au_mol=aq-ledger[7]*ref,
                   engine_minus_ledger_water_kg=water-ledger[12]*ref,
                   ledger_species_relative_error=abs(species-ledger[7]*ref)/max(abs(ledger[7]*ref),1.e-300))
    return out

class Projector:
    def __init__(self,knobs):
        db,dll,self.files=_runtime_paths(None)
        self.chem=Stage10RmChemistry(db,dll,rm_dll=dll,mode="replay",threads=1,engine_knobs=knobs)
    def close(self):
        self.chem.close()
    def evaluate(self,raw,amounts,ref):
        verify(len(amounts)==len(CHANNELS) and all(map(math.isfinite,amounts)),"liquid amounts")
        neg=[e for e,n in zip(CHANNELS,amounts) if n<0]
        if neg:
            return dict(status="negative_input",reason=",".join(neg))
        verify(amounts[12]>0,"no water")
        # Preserve that solver's charge target and H/O. No pH adjustment.
        state=ChemicalState(raw.split("EQUILIBRIUM_PHASES_RAW")[0],list(amounts),{},"shared")
        try:
            a=self.chem.react(state)
        except Exception as ex:
            self.chem.reset_engine("shared")
            return dict(status="no_equilibrium",reason=str(ex)[:500])
        verify("EQUILIBRIUM_PHASES_RAW" not in a.raw,"phase remained")
        result=diag(a.diagnostics,ref)
        residual={e:abs(x-y)*ref for e,x,y in zip(CHANNELS,amounts,a.amounts) if e in ELEMENTS}
        scale={e:v/max(abs(amounts[CHANNELS.index(e)])*ref*1e-6+1e-16,1e-300) for e,v in residual.items()}
        result.update(input_water_kg=amounts[12]*ref,input_Au_mol=amounts[7]*ref,
                      input_minus_engine_Au_mol=amounts[7]*ref-result["aq_Au_total_mol"],
                      max_element_gate_fraction=max(scale.values()),max_element=max(scale,key=scale.get))
        if max(scale.values())>1: result["status"]="projection_budget_failed"
        return result
