"""Selective detached bath only. Frozen synthetic supply_v1, uncalibrated."""
import copy, math
from phreeqpyne.icdr import linked
from .bath_gold_rate import _replace_phase_amount
PHASE = "Chalcocite(alpha)"
EXPECTED = {'schema': 'bath_chc_ledger_v1', 'scope': 'bath_only', 'allowed_phases': ['Chalcocite(alpha)'], 'initial_mol': 0.0, 'law': 'supply_v1', 'tau_s': 1702492.6457221413, 'primary': 0.25, 'reference_mol': 0.00011141551, 'calibrated': False, 'equilibrium_dissolution': True}
_active = False

def configure(template):
    global _active
    _active = False
    block = template.get("bath_chc_ledger_v1")
    selection = template["phase_selection"]
    if (block != EXPECTED or any(type(block[k]) is not type(v) for k,v in EXPECTED.items())
            or template["chemistry"]["bulk_phases"] is not False
            or template["phase_kinetics"]["enabled"] is not False
            or selection["enabled"] is not True or selection["shell_scope"] != "all"
            or selection["n_shells"] != template["particle"]["n_shells"] or selection["n_shells"] != 8
            or set(selection["suppressed_phases"]) != {"Magnetite",PHASE}):
        raise ValueError("requires explicit H08 bath-only supply_v1 and shell exclusions")
    _active = True
    return dict(block, enabled=True)

def enabled():
    return _active

def increment(m,eq,dt):
 # Synthetic primary nucleation + area-dependent growth in the detached bath only.
 # Exact relaxation over dt with area and native equilibrium target frozen for that trial.
 if not (0 <= m and 0 <= eq and dt > 0 and math.isfinite(m+eq+dt)): raise ValueError("inventory")
 area=(m/111.41551e-6)**(2/3)
 return max(0.,eq-m)*(-math.expm1(-(0.25+0.75*area)*dt/1702492.6457221413))

def react(chem,transported,water_kg,time_s,dt):
 """Native equilibrium first determines if Chc is favored. Finite kinetic cap
 is applied only if the predicted net increment would exceed cap; dissolution
 is unrestricted. Preserve Cu,S,water,charge - no pH or pe resets.
 """
 if not (water_kg>0 and dt>0 and math.isfinite(water_kg*dt)): raise ValueError("invalid step")
 stock=linked.phase_amounts(transported.raw)
 if set(stock)!={PHASE} or stock[PHASE]<0: raise ValueError("invalid selective bulk assemblage")
 equilibrium=chem.react(transported)
 after=linked.phase_amounts(equilibrium.raw)
 if set(after)!={PHASE} or after[PHASE]<0: raise ValueError("invalid native equilibrium bulk phase")
 allowed=stock[PHASE]+increment(stock[PHASE]*water_kg,after[PHASE]*water_kg,dt)/water_kg
 if after[PHASE] <= allowed:
  return equilibrium
 seed=copy.deepcopy(transported)
 seed.raw=_replace_phase_amount(seed.raw,PHASE,allowed)
 for e,n in linked.STOICH[PHASE].items():
  i=linked.CHANNELS.index(e)
  seed.amounts[i] -= n*(allowed-stock[PHASE])
  if seed.amounts[i]<0: raise ValueError("cap exceeds available solution stock")
 out=chem.speciate_inert(seed)
 phases=linked.phase_amounts(out.raw)
 if set(phases)!={PHASE} or phases[PHASE]!=allowed: raise ValueError("capped Chc changed")
 for e,n in linked.STOICH[PHASE].items():
  i=linked.CHANNELS.index(e)
  old=(transported.amounts[i]+n*stock[PHASE])*water_kg
  new=(out.amounts[i]+n*phases[PHASE])*water_kg
  if abs(old-new)>1e-6*abs(old)+1e-16: raise ValueError(f"capped element drift {e} {old} {new}")
 out.diagnostics=dict(out.diagnostics)
 out.diagnostics[f"phase_{PHASE}_mol_per_reference_kg"]=allowed
 return out
