"""Endpoint audit of the explicit next-stage space/time refinement protocol."""
from pathlib import Path
import csv,json
import numpy as np
from .next_stage import ROOT,OUT,write_csv,atomic_json
from .cfas_research import profile_difference
from .linked import STOICH

def region(rows,key,lo,hi):
    return sum(r[key]*max(0,min(r['outer_radius_m'],hi)**3-max(r['inner_radius_m'],lo)**3)/(r['outer_radius_m']**3-r['inner_radius_m']**3) for r in rows)
def load_baseline(name):
    def load(file):
        with file.open(encoding='utf-8-sig',newline='') as f:return [r for r in csv.DictReader(f) if r['experiment']==name]
    profiles=[{k:float(v) if k!='experiment' else v for k,v in r.items()} for r in load(ROOT/'outputs/cfas/numerical_profiles.csv')]
    metrics=load(ROOT/'outputs/cfas/numerical_metrics.csv')[0]
    metrics={k:float(v) if v and k!='experiment' and k!='variant' and k!='intervention' and k not in ('surface_inactive_phases','interior_inactive_phases','time_schedule','excluded_phases','adaptive_domain_scale') else v for k,v in metrics.items()}
    with (ROOT/'outputs/cfas/numerical_trace.csv').open(encoding='utf-8-sig',newline='') as f:
        last=None;times=[]
        for r in csv.DictReader(f):
            if r['experiment']==name:last=r;times.append(float(r['time_s']))
    inner=[float(last['cumulative_surface_to_interior_'+e+'_mol']) for e in ('Na','Cl','K','P','Cu','Fe','S','Au','H','O','charge_positive','charge_negative','water') if 'cumulative_surface_to_interior_'+e+'_mol' in last]
    chemistry=[{k:float(row[k]) for k in ('inner_radius_m','outer_radius_m','pH','pe')} for row in load(ROOT/'outputs/cfas/numerical_speciation.csv') if row.get('cell','')!='']
    return {'metrics':metrics,'profiles':profiles,'chemistry':chemistry,'legacy_trace':last,'legacy_times_s':times}
def compare(a,b,label):
    rows=[];diagnostics=[];r=2e-4
    for quantity,key,tolerance in [(e,'total_'+e+'_mol',.02) for e in ('Cu','Fe','S','Au')]+[(p,'phase_'+p+'_mol',.05) for p in STOICH]:
        error,scale=profile_difference(a['profiles'],b['profiles'],key)
        rows.append({'comparison':label,'quantity':quantity,'norm':'unaveraged_union_L1','absolute_difference_mol':error,'relative_difference':error/max(scale,1e-18),'passed':error<=1e-18+tolerance*scale})
        for name,lo,hi in [('core_0_100_um',0,1e-4),('middle_100_190_um',1e-4,1.9e-4),('outer_10_um',1.9e-4,r),('whole_interior',0,r)]:
            x=region(a['profiles'],key,lo,hi);y=region(b['profiles'],key,lo,hi)
            rows.append({'comparison':label,'quantity':quantity,'norm':name,'absolute_difference_mol':abs(x-y),'relative_difference':abs(x-y)/max(abs(y),1e-18),'passed':abs(x-y)<=1e-18+tolerance*abs(y)})
        aa=sorted(a['profiles'],key=lambda p:p['inner_radius_m']);bb=sorted(b['profiles'],key=lambda p:p['inner_radius_m'])
        def density(p):return p[key]/p['capacity_kg']
        edges=np.unique([p['inner_radius_m'] for p in aa+bb]+[r]);mid=((edges[:-1]**3+edges[1:]**3)/2)**(1/3)
        da=np.array([density(p) for p in aa]);db=np.array([density(p) for p in bb]);ia=np.searchsorted([p['outer_radius_m'] for p in aa],mid);ib=np.searchsorted([p['outer_radius_m'] for p in bb],mid)
        linf=float(max(abs(da[ia]-db[ib])));peak_a=float(max(da));peak_b=float(max(db))
        front=[]
        for pp,dd in [(aa,da),(bb,db)]:
            centers=np.array([p['radius_m'] for p in pp]);slopes=abs(np.diff(dd)/np.diff(centers))
            if sum(abs(p[key]) for p in pp)<=1e-18 or np.allclose(dd,dd[0],rtol=1e-12,atol=0):front.append((None,None))
            else:
                j=int(np.argmax(slopes));front.append((pp[j]['outer_radius_m'],pp[j+1]['outer_radius_m']-pp[j]['inner_radius_m']))
        diagnostics.append({'comparison':label,'quantity':quantity,'peak_coarse_mol_per_kg_initial_water':peak_a,'peak_fine_mol_per_kg_initial_water':peak_b,
            'peak_relative_change':abs(peak_a-peak_b)/max(abs(peak_b),1e-30),'union_Linf_density_mol_per_kg_initial_water':linf,
            'maximum_discrete_gradient_radius_coarse_m':front[0][0],'maximum_discrete_gradient_radius_fine_m':front[1][0],
            'discrete_gradient_location_shift_m':abs(front[0][0]-front[1][0]) if front[0][0] is not None and front[1][0] is not None else None,'fine_gradient_bracket_width_m':front[1][1],
            'acceptance':'NOT_CERTIFIED_NO_FROZEN_POINT_OR_FRONT_TOLERANCE','interpretation':'Shell averages and maximum discrete density-gradient proxy; not an experimentally measured moving interface.'})
    from .linked import CHANNELS
    for domain in ('bulk','surface'):
        for e in ('Cu','Fe','S','Au'):
            key=domain+'_'+e+'_aq_mol';x=float(a['metrics'][key]);y=float(b['metrics'][key]);err=abs(x-y)
            rows.append({'comparison':label,'quantity':domain+'_'+e,'norm':'aqueous_inventory','absolute_difference_mol':err,'relative_difference':err/max(abs(y),1e-18),'passed':err<=1e-18+.02*abs(y)})
        for key in ('pH','pe'):
            err=abs(float(a['metrics'][domain+'_'+key])-float(b['metrics'][domain+'_'+key]))
            rows.append({'comparison':label,'quantity':domain+'_'+key,'norm':'absolute_chemical_state','absolute_difference':err,'passed':err<=.001})
    for e in ('Cu','Fe','S','Au'):
        for which,prefix in [('inner','surface_to_interior'),('outer','bulk_to_surface')]:
            def amount(x):return float(x['legacy_trace']['cumulative_'+prefix+'_'+e+'_mol']) if 'legacy_trace' in x else float(x['cumulative_'+which][CHANNELS.index(e)])
            x=amount(a);y=amount(b);err=abs(x-y)
            rows.append({'comparison':label,'quantity':prefix+'_'+e,'norm':'signed_cumulative_exchange','absolute_difference_mol':err,'relative_difference':err/max(abs(y),1e-18),'passed':err<=1e-18+.02*abs(y)})
    return rows,diagnostics
def chemical_field_diagnostics(a,b,label):
    """Compare piecewise-constant chemical states; never interpolate across fronts.

    Volume weights describe discrepancies, not an averaged pH or pe state.
    Internal field norms had no separately frozen acceptance rule and remain
    diagnostic; bulk/surface chemical-state checks retain their existing rule.
    """
    aa=sorted(a['chemistry'],key=lambda p:p['inner_radius_m'])
    bb=sorted(b['chemistry'],key=lambda p:p['inner_radius_m'])
    if not aa or not bb:raise ValueError('Missing internal chemical field')
    for pp in (aa,bb):
        if any(p['outer_radius_m']<=p['inner_radius_m'] for p in pp):raise ValueError('Invalid shell extent')
        if any(x['outer_radius_m']!=y['inner_radius_m'] for x,y in zip(pp,pp[1:])):raise ValueError('Noncontiguous chemical field')
    if aa[0]['inner_radius_m']!=bb[0]['inner_radius_m'] or aa[-1]['outer_radius_m']!=bb[-1]['outer_radius_m']:
        raise ValueError('Different chemical-field domains')
    edges=np.unique([p['inner_radius_m'] for p in aa+bb]+[aa[-1]['outer_radius_m']])
    mids=((edges[:-1]**3+edges[1:]**3)/2)**(1/3)
    ia=np.searchsorted([p['outer_radius_m'] for p in aa],mids)
    ib=np.searchsorted([p['outer_radius_m'] for p in bb],mids)
    rows=[]
    for key in ('pH','pe'):
        da=np.array([p[key] for p in aa]);db=np.array([p[key] for p in bb])
        error=np.abs(da[ia]-db[ib])
        if not np.all(np.isfinite(error)):raise ValueError('Nonfinite chemical state')
        for name,lo,hi in [('core_0_100_um',0,1e-4),('middle_100_190_um',1e-4,1.9e-4),('outer_10_um',1.9e-4,2e-4),('whole_interior',0,2e-4)]:
            volumes=np.maximum(0,np.minimum(edges[1:],hi)**3-np.maximum(edges[:-1],lo)**3)
            active=volumes>0
            if not np.any(active):continue
            rows.append({'comparison':label,'quantity':key,'region':name,
                'maximum_absolute_difference':float(np.max(error[active])),
                'volume_weighted_mean_absolute_difference':float(np.sum(error*volumes)/np.sum(volumes)),
                'acceptance':'DIAGNOSTIC_NO_SEPARATELY_FROZEN_INTERNAL_FIELD_NORM',
                'interpretation':'Union of original shell faces; no smoothing or chemical-state interpolation.'})
    return rows

def summarize():
    protocol=json.loads((ROOT/'cases/cfas/next_stage_20261110.json').read_text(encoding='utf8'));base=load_baseline(protocol['base_case']);allrows=[];diags=[];chemical_diags=[];completed={}
    for j in protocol['cases']:
        path=OUT/'p0'/j['name']/'result.json'
        if path.exists():completed[j['name']]=json.loads(path.read_text(encoding='utf8'))
    pairs=[('time_only',base,completed.get('full_time_91')),('space_only',base,completed.get('full_space_refined')),
        ('joint_space_time',base,completed.get('full_joint_refined')),('fine_mesh_time',completed.get('full_space_refined'),completed.get('full_joint_refined')),
        ('fine_time_space',completed.get('full_time_91'),completed.get('full_joint_refined'))]
    for name,a,b in pairs:
        if a is not None and b is not None:
            rows,diagnostics=compare(a,b,name);allrows+=rows;diags+=diagnostics
            chemical_diags+=chemical_field_diagnostics(a,b,name)
    write_csv(OUT/'p0_acceptance.csv',allrows);write_csv(OUT/'p0_peaks_local_fronts.csv',diags)
    write_csv(OUT/'p0_chemical_fields.csv',chemical_diags)
    atomic_json(OUT/'p0_status.json',{'completed_cases':list(completed),'declared_cases':len(protocol['cases']),
        'status':'INCOMPLETE' if len(completed)!=len(protocol['cases']) else 'PASSED_FROZEN_ENDPOINT_CHECKS_ONLY' if all(x['passed'] for x in allrows) else 'FAILED_SOME_FROZEN_ENDPOINT_CHECKS',
        'point_and_front_acceptance':'NOT_CERTIFIED','failed_checks':[x for x in allrows if not x['passed']]})
