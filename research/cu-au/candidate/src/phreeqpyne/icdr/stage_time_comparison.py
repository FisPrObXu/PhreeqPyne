"""Independent global checks of two completed event-aligned tolerance paths."""
from __future__ import annotations
import json,os
import numpy as np
import pandas as pd
from .next_stage import ROOT,OUT,write_csv,atomic_json
from .linked import STOICH,CHANNELS,LinkedEquilibriumModel,SavedStateChemistry,phase_amounts
from .cfas_research import profile_difference
from .next_comparison import region

def compare_stages():
    folders=[OUT/'adaptive_stages_v2_0.005',OUT/'adaptive_stages_v2_0.0025'];receipts=[]
    for p in folders:
        f=p/'verification.json'
        if not f.exists():
            atomic_json(OUT/'stage_time_status.json',{'status':'INCOMPLETE','paths_required':[str(p) for p in folders],'scope':'No global time certificate from local acceptance alone.'});return
        receipts.append(json.loads(f.read_text(encoding='utf8')))
    if any(r.get('stages')!=8 for r in receipts):raise ValueError('full eight-stage outputs required')
    protocols=[json.loads((p/'protocol.json').read_text(encoding='utf8')) for p in folders]
    for key in ('config','original_event_interval_s','original_stage_shifts','original_recipes'):
        if protocols[0][key]!=protocols[1][key]:raise ValueError('staged paths have different physical inputs')
    folder=OUT/'stage_time_comparison';folder.mkdir(exist_ok=True)
    oldcwd=os.getcwd();os.chdir(folder)
    cfg=protocols[1]['config'];original=json.loads((ROOT/cfg['source']).read_text(encoding='utf-8-sig'));runtime=original['runtime']
    chem=SavedStateChemistry(runtime['database_path'],runtime['dll_path']);model=LinkedEquilibriumModel(chem,cfg,original)
    try:
        initial={}
        for e in ('Cu','Fe','S','Au'):
            k=CHANNELS.index(e)
            initial[e]={}
            for domain,states in [('interior',list(zip(model.cells,model.capacity))),('surface',[(model.surface,model.surface_capacity)])]:
                initial[e][domain]=sum(w*(s.amounts[k]+sum(n*STOICH[p].get(e,0) for p,n in phase_amounts(s.raw).items())) for s,w in states)
    finally:model.close();chem.close();os.chdir(oldcwd)
    atomic_json(folder/'initial_inventory_by_region.json',initial)
    metrics=[pd.read_csv(p/'stages.csv').set_index('stage') for p in folders];checks=[]
    for stage in range(1,9):
        profiles=[pd.read_csv(p/f'stage_{stage}_profiles.csv').to_dict('records') for p in folders]
        np.testing.assert_allclose(metrics[0].loc[stage,'end_time_s'],metrics[1].loc[stage,'end_time_s'],rtol=0,atol=1e-8)
        for quantity,key,tol in [(e,f'total_{e}_mol',.02) for e in ('Cu','Fe','S','Au')]+[(p,f'phase_{p}_mol',.05) for p in STOICH]:
            err,scale=profile_difference(*profiles,key)
            checks.append({'stage':stage,'quantity':quantity,'norm':'unaveraged_union_L1','relative_difference':err/max(scale,1e-18),'absolute_difference_mol':err,'passed':err<=1e-18+tol*scale})
            for label,lo,hi in [('core_0_100_um',0,1e-4),('middle_100_190_um',1e-4,1.9e-4),('outer_10_um',1.9e-4,2e-4),('whole_interior',0,2e-4)]:
                a,b=[region(q,key,lo,hi) for q in profiles];err=abs(a-b)
                checks.append({'stage':stage,'quantity':quantity,'norm':label,'relative_difference':err/max(abs(b),1e-18),'absolute_difference_mol':err,'passed':err<=1e-18+tol*abs(b)})
        for domain in ('surface','bulk'):
            for e in ('Cu','Fe','S','Au'):
                a,b=[float(m.loc[stage,f'{domain}_{e}_aq_mol']) for m in metrics];err=abs(a-b)
                checks.append({'stage':stage,'quantity':domain+'_'+e,'norm':'aqueous_inventory','relative_difference':err/max(abs(b),1e-18),'absolute_difference_mol':err,'passed':err<=1e-18+.02*abs(b)})
            for key in ('pH','pe'):
                a,b=[float(m.loc[stage,domain+'_'+key]) for m in metrics];err=abs(a-b)
                checks.append({'stage':stage,'quantity':domain+'_'+key,'norm':'absolute_chemical_state','absolute_difference':err,'passed':err<=.001})
        for e in ('Cu','Fe','S','Au'):
            internal=[sum(p[f'total_{e}_mol'] for p in q) for q in profiles]
            surface=[float(m.loc[stage,f'surface_{e}_aq_mol'])+sum(float(m.loc[stage,f'surface_{p}_mol'])*STOICH[p].get(e,0) for p in STOICH) for m in metrics]
            for name,values in [('surface_to_interior',[v-initial[e]['interior'] for v in internal]),
                    ('bulk_to_surface',[a+b-initial[e]['interior']-initial[e]['surface'] for a,b in zip(internal,surface)])]:
                a,b=values;err=abs(a-b)
                checks.append({'stage':stage,'quantity':name+'_'+e,'norm':'net_cumulative_exchange_by_conservation','relative_difference':err/max(abs(b),1e-18),'absolute_difference_mol':err,'passed':err<=1e-18+.02*abs(b)})
    write_csv(OUT/'stage_time_acceptance.csv',checks)
    atomic_json(OUT/'stage_time_status.json',{'status':'PASSED_TESTED_STAGE_ENDPOINT_TEMPORAL_CHECKS' if all(c['passed'] for c in checks) else 'FAILED_SOME_GLOBAL_TEMPORAL_CHECKS',
        'checked_stages':8,'checks':len(checks),'failed_checks':[r for r in checks if not r['passed']],
        'scope':'Two fixed-grid10-cell paths, original physical supply times and recipes. Does not certify spatial convergence, every intermediate point, physical fronts, thermodynamics or geology.',
        'exchange_definition':'Conservative interior/particle inventory changes at stage endpoints, after exact initial model construction; no supply directly to surface/interior.','physical_fronts':'Diagnostics only by explicit user decision.'})
