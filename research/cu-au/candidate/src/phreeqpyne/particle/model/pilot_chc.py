"""Isolated scientific test: one bulk Chc reservoir; no shell access.
The selected cap is an explicitly synthetic sensitivity, not a measured rate.
"""
import copy,math,os
from phreeqpyne.icdr import linked
from .bath_gold_rate import _replace_phase_amount
PHASE="Chalcocite(alpha)"
def enabled(): return os.environ.get("PYNERAL_PILOT_CHC_RATE","off") != "off"
def rate():
 x=os.environ.get("PYNERAL_PILOT_CHC_RATE","off")
 if x=="off": return 0.0
 v=float(x)
 if not math.isfinite(v) or v<0: raise ValueError("invalid pilot rate")
 return v

def react(chem,transported,water_kg,time_s,dt):
 """Native equilibrium first determines if Chc is favored. Fixed finite cap
 is applied only if the predicted net increment would exceed cap; dissolution
 is unrestricted. Preserve Cu,S,water,charge - no pH or pe resets.
 """
 if not (water_kg>0 and dt>0 and math.isfinite(water_kg*dt)): raise ValueError("invalid step")
 stock=linked.phase_amounts(transported.raw)
 if set(stock)!={PHASE} or stock[PHASE]<0: raise ValueError("invalid selective bulk assemblage")
 equilibrium=chem.react(transported)
 after=linked.phase_amounts(equilibrium.raw)
 if set(after)!={PHASE} or after[PHASE]<0: raise ValueError("invalid native equilibrium bulk phase")
 allowed=stock[PHASE]+rate()*dt/water_kg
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
