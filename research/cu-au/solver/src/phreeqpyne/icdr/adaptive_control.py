"""Step doubling with complete rejection rollback and event-aligned supply.

Separate version: historical geometric stepping and its evidence stay intact.
Local acceptance is not a certificate of global space/time convergence.
"""
from __future__ import annotations
import math
import numpy as np
from .linked import CHANNELS,STOICH,AU_SPECIES,phase_amounts

def observe(model):
    arrays={};states=[(model.bulk,model.bulk_capacity),(model.surface,model.surface_capacity),*zip(model.cells,model.capacity)]
    for index,(state,w) in enumerate(states):
        # Surface was modified by interior diffusion after its mineral pass.
        # Speciate a copy, without a second physical mineral reaction.
        diag=model.chemistry.diagnose(state) if index==1 else state.diagnostics
        for e in ('Cu','Fe','S','Au'):
            aq=state.amounts[CHANNELS.index(e)]*w
            solid=w*sum(n*STOICH[p].get(e,0) for p,n in phase_amounts(state.raw).items())
            arrays.setdefault('aq_'+e,[]).append(aq);arrays.setdefault('total_'+e,[]).append(aq+solid)
        for p in STOICH:arrays.setdefault('phase_'+p,[]).append(w*phase_amounts(state.raw).get(p,0))
        for key in ('pH','pe'):arrays.setdefault(key,[]).append(diag[key])
        actual_water=w*state.amounts[CHANNELS.index('water')]
        for species in AU_SPECIES:arrays.setdefault('species_'+species,[]).append(diag['m_'+species]*actual_water)
        for key in ('Fe2_mol_per_kgw','Fe3_mol_per_kgw','Sminus2_mol_per_kgw'):
            arrays.setdefault('species_'+key,[]).append(diag[key]*actual_water)
    return {k:np.asarray(v) for k,v in arrays.items()}

def error_components(coarse,fine,whole_report,half_reports,*,rtol=.005,phase_rtol=.01,chemical_atol=.001):
    scores={};absolute=1e-18
    for key,a in coarse.items():
        b=fine[key]
        if key in ('pH','pe'):
            scores[key]=float(max(abs(a-b))/chemical_atol);continue
        tol=phase_rtol if key.startswith('phase_') else rtol
        scores[key+'_L1']=float(sum(abs(a-b))/(absolute+tol*sum(abs(b))))
        scores[key+'_local_max']=float(max(abs(a-b)/(absolute+tol*abs(b))))
        if key.startswith('phase_'):
            # Resolved-cell front proxy only, not a measured physical interface.
            # Zero/trace phases have no defined front.
            if len(b)>3 and max(abs(b[2:]))>absolute:
                ia=int(np.argmax(abs(np.diff(a[2:]))));ib=int(np.argmax(abs(np.diff(b[2:]))))
                scores[key+'_front_cell_displacement']=float(abs(ia-ib))
    for key in ('bulk_to_surface_mol','surface_to_interior_mol'):
        a=np.asarray(whole_report[key]);b=sum(np.asarray(r[key]) for r in half_reports)
        for e in ('Cu','Fe','S','Au'):
            k=CHANNELS.index(e);scores[key+'_'+e]=float(abs(a[k]-b[k])/(absolute+rtol*abs(b[k])))
    return scores

def controlled_interval(model,proposed_dt,*,rtol=.005,phase_rtol=.01,chemical_atol=.001,minimum_dt_s=1e-9):
    """Return accepted fine state/reports; restore all state on any failed trial."""
    start=model.snapshot();dt=float(proposed_dt);trials=[]
    if not math.isfinite(dt) or dt<=0:raise ValueError('positive finite proposed interval required')
    try:
        while True:
            model.restore(start)
            try:
                whole=model.step(dt);coarse=observe(model)
                model.restore(start);left=model.step(dt/2);right=model.step(dt/2);fine=observe(model)
                scores=error_components(coarse,fine,whole,(left,right),rtol=rtol,phase_rtol=phase_rtol,chemical_atol=chemical_atol)
                dominant=max(scores,key=scores.get);error=scores[dominant]
                if not math.isfinite(error):raise RuntimeError('nonfinite error estimator')
                trials.append({'dt_s':dt,'error_ratio':error,'dominant':dominant,'accepted':error<=1})
                if error<=1:
                    return {'dt_s':dt,'reports':(left,right),'errors':scores,'trials':trials,
                        'next_dt_s':dt*min(2.,.9/math.sqrt(max(error,1e-12)))}
                model.restore(start);dt*=max(.1,.8/math.sqrt(error))
            except Exception as exc:
                model.restore(start);trials.append({'dt_s':dt,'accepted':False,'trial_failure':str(exc)})
                dt*=.5
            if dt<minimum_dt_s:raise RuntimeError('error-controlled step exhausted minimum_dt_s; no forced acceptance')
    except BaseException:model.restore(start);raise
