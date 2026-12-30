"""Selective mineral access and exploratory paths on the existing linked solver."""
from __future__ import annotations

import hashlib
import json
import os
import math
import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed

import numpy as np
import pandas as pd

from .linked import CHANNELS,CHANNEL_UNITS,ELEMENTS,STOICH,LinkedEquilibriumModel,SavedStateChemistry,phase_amounts
from .cfas_research import advance,metrics,spatial_inventory,source_partition,surface_equilibrium_input,validation_speciation

ROOT=Path(__file__).resolve().parents[3]


def phase_constants(database,dll,names,temperature_c=240,*,spectator_solution=False):
    chem=SavedStateChemistry(database,dll)
    try:
        script='SELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n -headings '+ ' '.join('L'+str(i) for i in range(len(names)+1))
        script+='\n -start\n10 PUNCH '+', '.join(f'LK_PHASE("{n}")' for n in names)+', LK_SPECIES("Cu+")\n -end\n'
        script+=f'SOLUTION 1\n temp {temperature_c}\n pressure 1\n'
        if spectator_solution:script+=' pH 7\n pe 0\n Na 0.1\n Cl 0.1 charge\n'
        script+='END\n'
        chem.engine.run_string(script);values=list(map(float,chem.engine.get_selected_output_array()[-1]))
        return {**dict(zip(names,values[:-1])),'Cu_redox':values[-1]}
    finally:chem.close()


def cgl_gibbs(row,temperature_k):
    """G298-S298*dT+integral Cp dT-T*integral Cp/T dT, J/mol.

    For same-composition polymorph differences the elemental reference cancels.
    Only Maier-Kelley a+bT+c/T² rows are used here.
    """
    tr=298.15;t=temperature_k
    if any(float(row[k])!=0 for k in ('a4.d','c1.e','c2.f')):raise ValueError('unsupported CGL term')
    a,b,c=[float(row[k]) for k in ('a1.a','a2.b','a3.c')]
    dh=a*(t-tr)+b/2*(t*t-tr*tr)-c*(1/t-1/tr)
    ds=a*math.log(t/tr)+b*(t-tr)-c/2*(1/t**2-1/tr**2)
    return 4.184*(float(row['G'])-float(row['S'])*(t-tr)+dh-t*ds)


def thermal_databases(database,dll,outdir):
    """Common-element thermodynamic cycle, not raw logK transplantation."""
    ref=json.loads((ROOT/'cases/cfas/thermal_alternatives.json').read_text(encoding='utf-8'))
    ref['branch_continuity_checks']=[{'mineral':name,'lower_branch':low['state'],'higher_branch':high['state'],
        'temperature_k':float(low['z.T']),
        'higher_minus_lower_gibbs_j_mol':cgl_gibbs(high,float(low['z.T']))-cgl_gibbs(low,float(low['z.T']))}
        for name,branches in ref['rows'].items() for low,high in zip(branches[:-1],branches[1:])]
    if any(abs(row['higher_minus_lower_gibbs_j_mol'])>=1 for row in ref['branch_continuity_checks']):
        raise ValueError('published polymorph Gibbs branches are discontinuous')
    legacy=ROOT/'external/phreeqc-3.8.6-17100/database/llnl.dat'
    phases=['Bornite(alpha)','Chalcopyrite(alpha)','Chalcocite(alpha)']
    old=phase_constants(database,dll,[*phases,'Cu(element)','Fe(element)','S(alpha)'])
    alt=phase_constants(legacy,dll,['Bornite','Chalcopyrite','Chalcocite','Cu','Fe','S'])
    counts={'Bornite(alpha)':(5,1,4,4),'Chalcopyrite(alpha)':(1,1,2,0),'Chalcocite(alpha)':(2,0,1,2)}
    names=dict(zip(phases,['Bornite','Chalcopyrite','Chalcocite']))
    def basis(values,n,cu,fe,s):return n[0]*values[cu]+n[1]*values[fe]+n[2]*values[s]+n[3]*values['Cu_redox']
    converted={p:alt[names[p]]-basis(alt,n,'Cu','Fe','S')+basis(old,n,'Cu(element)','Fe(element)','S(alpha)') for p,n in counts.items()}
    # Balanced mineral reaction must be invariant to aqueous-basis conversion.
    cycle=lambda values,keys:values[keys[0]]-values[keys[1]]-2*values[keys[2]]
    np.testing.assert_allclose(cycle(converted,phases),cycle(alt,list(names.values())),rtol=0,atol=1e-10)
    t=513.15;rln=8.31446261815324*t*math.log(10)
    high={};branches={}
    for p,name in names.items():
        rows=ref['rows'][name.lower()];low=next(x for x in rows if x['state']=='cr')
        ordered=sorted(rows,key=lambda x:float(x['z.T']))
        stable=next(x for x in ordered if t<=float(x['z.T']))
        correction=cgl_gibbs(stable,t)-cgl_gibbs(low,t)
        high[p]=converted[p]+correction/rln
        branches[p]={'branch':stable['state'],'upper_temperature_k':float(stable['z.T']),
            'polymorph_delta_g_j_mol':correction,'reference':stable['ref1'],'secondary_reference':stable['ref2']}
    original=Path(database).read_text(encoding='utf-8-sig',errors='replace');rows=[];paths={}
    for model,values in [('llnl_cycle',converted),('llnl_cycle_high',high)]:
        text=original;blocks=[]
        for p,value in values.items():
            start=text.index('\n'+p+'\n')+1;end=text.index('\n\n',start)
            oldblock=text[start:end];reaction=oldblock.splitlines()[1]
            block=f'{p}\n{reaction}\n log_k {value:.17g}\n # Isothermal240C {model}; common-element basis conversion; no aqueous changes.'
            text=text[:start]+block+text[end:];blocks.append(block)
            rows.append({'model':model,'phase':p,'temperature_c':240,'original_log10K':old[p],
                'alternative_log10K':value,'delta_log10K':value-old[p],
                'scientific_use':'coherent_LLNL_cycle_sensitivity' if model=='llnl_cycle' else 'DIAGNOSTIC_ONLY_possible_transition_double_count',**branches[p]})
        target=ROOT/'auxiliary_outputs/cfas_mechanism_work'/model;target.mkdir(parents=True,exist_ok=True)
        path=target/'database.dat';path.write_text(text,encoding='utf-8');paths[model]=path
        (outdir/f'{model}_240c.pqi').write_text('PHASES\n'+'\n\n'.join(blocks)+'\nEND\n',encoding='utf-8')
        observed=phase_constants(path,dll,phases)
        for p in phases:np.testing.assert_allclose(observed[p],values[p],rtol=0,atol=1e-10)
    pd.DataFrame(rows).to_csv(outdir/'mechanism_thermal_parameters.csv',index=False)
    ref.update(original_database_sha256=hashlib.sha256(Path(database).read_bytes()).hexdigest(),
        llnl_database_sha256=hashlib.sha256(legacy.read_bytes()).hexdigest(),
        method='All3 LLNL solid dissolution constants converted through common Cu/Fe/S elemental phases and Cu redox; balanced solid reaction invariant. High variant additionally uses same-series CHNOSZ polymorph-minus-low-branch G. Isothermal240 C only, no pressure EOS or aqueous activity replacement.',
        limitations='LLNL reaction Cp at513.15 K is about-44.55 J/(mol K), versus CGL low17.47 and high-81.89. The smooth LLNL fit is not demonstrably an uncorrected low branch. Adding the CHNOSZ high-minus-low correction may double-count transitions; high variant is DIAGNOSTIC ONLY, not an accepted alternative parameter set. The full coherent LLNL cycle remains the main data-selection sensitivity; no stable240C or experimental validation is claimed.')
    ref['solid_reaction_at_240c']={'reaction':'Bornite = Chalcopyrite +2 Chalcocite',
        'standard_gibbs_kj_per_mol_reaction':{name:-rln*cycle(values,phases)/1000 for name,values in
            [('Thermoddem',old),('llnl_cycle',converted),('llnl_cycle_high_DIAGNOSTIC_ONLY',high)]},
        'pressure_scope':'Database reference constants; no complete pressure correction or mixture EOS.'}
    (outdir/'mechanism_thermal_provenance.json').write_text(json.dumps(ref,indent=2),encoding='utf-8')
    return paths


def thermal_suite(config,original,database,dll,outdir,workers=4):
    protocol=json.loads((ROOT/'cases/cfas/mechanisms.json').read_text(encoding='utf-8'));cfg={**config,**protocol['common']}
    if original['boundary_base']['temp']!=240 or original['initial_pore_solution']['temp']!=240:raise ValueError('thermal overrides are isothermal240C only')
    paths=thermal_databases(database,dll,outdir);done=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[]
        for model,path in paths.items():
            for mode in ('full','surface_no_cu_sulfides'):
                j={'name':f't_{model}_{mode}','intervention':mode,'config':{} if mode=='full' else {'surface_inactive_phases':['Chalcopyrite(alpha)','Bornite(alpha)','Chalcocite(alpha)']}}
                tasks.append(pool.submit(study_case,cfg,original,str(path),str(dll),j))
        for future in as_completed(tasks):done.append(json.loads(Path(future.result()).read_text(encoding='utf-8')))
    for result in done:
        result['metrics']['scientific_use']='DIAGNOSTIC_ONLY_possible_transition_double_count' if '_high_' in result['metrics']['experiment'] else 'coherent_LLNL_cycle_sensitivity'
    publish_studies(done,outdir,'thermal')
    rows=[]
    for mode in ('full','surface_no_cu_sulfides'):
        base_path=ROOT/'auxiliary_outputs/cfas_mechanism_work'/('m_'+mode)/'result.json'
        baseline=json.loads(base_path.read_text(encoding='utf-8'))['metrics']
        for result in done:
            row=result['metrics']
            if not row['experiment'].endswith('_'+mode):continue
            for key in ['interior_Chalcopyrite(alpha)_mol','interior_Bornite(alpha)_mol','surface_Au(element)_mol']:
                rows.append({'experiment':row['experiment'],'matched_baseline':'m_'+mode,'quantity':key,
                    'baseline_mol':baseline[key],'alternative_mol':row[key],
                    'relative_difference':(row[key]-baseline[key])/max(abs(baseline[key]),1e-18),'scientific_use':row['scientific_use']})
    pd.DataFrame(rows).to_csv(outdir/'thermal_sensitivity.csv',index=False)
    thermal_profile_sensitivity(outdir)
    return done


def thermal_profile_sensitivity(outdir):
    """Matched native FV data-selection differences, never a numerical error bound."""
    from .cfas_research import profile_difference
    original=pd.read_csv(outdir/'mechanism_profiles.csv');alternatives=pd.read_csv(outdir/'thermal_profiles.csv')
    metadata=pd.read_csv(outdir/'thermal_metrics.csv').set_index('experiment');rows=[]
    for name,frame in alternatives.groupby('experiment'):
        baseline='m_'+('surface_no_cu_sulfides' if name.endswith('surface_no_cu_sulfides') else 'full')
        source=original[original.experiment==baseline].sort_values('inner_radius_m')
        frame=frame.sort_values('inner_radius_m')
        np.testing.assert_array_equal(source[['inner_radius_m','outer_radius_m','capacity_kg']],
            frame[['inner_radius_m','outer_radius_m','capacity_kg']])
        a=source.to_dict('records');b=frame.to_dict('records');radius=frame.outer_radius_m.max()
        for quantity,key in [*[(e,f'total_{e}_mol') for e in ('Cu','Fe','S','Au')],
                *[(p,f'phase_{p}_mol') for p in STOICH]]:
            difference,scale=profile_difference(a,b,key);base_stock=source[key].sum();alt_stock=frame[key].sum()
            def mean_depth(q):
                total=q[key].sum()
                centroid=.75*(q.outer_radius_m**4-q.inner_radius_m**4)/(q.outer_radius_m**3-q.inner_radius_m**3)
                return float(((radius-centroid)*1e6*q[key]).sum()/total) if total>0 else np.nan
            rows.append({'experiment':name,'matched_baseline':baseline,'quantity':quantity,
                'unaveraged_L1_difference_mol':difference,'alternative_stock_normalizer_mol':scale,
                'L1_over_alternative_stock':difference/scale if scale>0 else np.nan,
                'baseline_stock_mol':base_stock,'alternative_stock_mol':alt_stock,'both_zero':base_stock==0 and alt_stock==0,
                'baseline_mean_depth_um':mean_depth(source),'alternative_mean_depth_um':mean_depth(frame),
                'scientific_use':metadata.loc[name,'scientific_use'],
                'scope':'Matched12-cell20s fixed1/32s screening. Data-selection difference, not alternative-specific convergence, stable-polymorph validation or an uncertainty bound.'})
    pd.DataFrame(rows).to_csv(outdir/'thermal_profiles_sensitivity.csv',index=False)
    return rows


def thermal_temperature_scan(database,dll,outdir):
    """Balanced solid-only reaction near240C; no aqueous-reference splicing."""
    ref=json.loads((ROOT/'cases/cfas/thermal_alternatives.json').read_text())
    rows=[];llnl=ROOT/'external/phreeqc-3.8.6-17100/database/llnl.dat'
    for tc in (190.,195.,200.,205.,210.,230.,240.,250.,260.,265.,270.,280.):
        tk=tc+273.15
        for model,path,names in [('Thermoddem',database,['Bornite(alpha)','Chalcopyrite(alpha)','Chalcocite(alpha)']),
                ('LLNL',llnl,['Bornite','Chalcopyrite','Chalcocite'])]:
            constants=phase_constants(path,dll,names,tc,spectator_solution=True)
            cross={'pure_water_status':'PASSED'}
            try:
                pure=phase_constants(path,dll,names,tc)
            except Exception as exc:
                cross={'pure_water_status':'FAILED_INITIAL_SOLUTION','pure_water_error':str(exc)}
            else:
                np.testing.assert_allclose([constants[n] for n in names],[pure[n] for n in names],rtol=0,atol=1e-10)
                cross['max_pure_minus_spectator_logK']=max(abs(constants[n]-pure[n]) for n in names)
            lk=constants[names[0]]-constants[names[1]]-2*constants[names[2]]
            rows.append({'model':model,'temperature_c':tc,'reaction':'Bornite = Chalcopyrite +2 Chalcocite',
                'standard_reaction_gibbs_kj_mol':-8.31446261815324*tk*math.log(10)*lk/1000,
                'scope':'Standard constants evaluated in0.1mol/kgw NaCl spectator; pure-water evaluation attempts retained. No fluid-phase or stable-polymorph validation.',**cross})
        branches={name:next(r for r in sorted(ref['rows'][name],key=lambda r:float(r['z.T'])) if tk<=float(r['z.T']))
            for name in ('bornite','chalcopyrite','chalcocite')}
        g={name:cgl_gibbs(row,tk) for name,row in branches.items()}
        rows.append({'model':'CGL_literature_branches','temperature_c':tc,'reaction':'Bornite = Chalcopyrite +2 Chalcocite',
            'standard_reaction_gibbs_kj_mol':(g['chalcopyrite']+2*g['chalcocite']-g['bornite'])/1000,
            'bornite_branch':branches['bornite']['state'],'chalcocite_branch':branches['chalcocite']['state'],
            'scope':'Internally consistent frozen CGL solid data only; elemental reference contributions cancel. Not a coupled-model override.'})
    pd.DataFrame(rows).to_csv(outdir/'mechanism_thermal_temperature.csv',index=False)
    print('Standard solid-reaction scan completed:12 temperatures,3 solid-data models; NaCl spectator evaluation and all pure-water attempt outcomes retained.',flush=True)


def study_case(config,original,database,dll,job):
    work=ROOT/'auxiliary_outputs/cfas_mechanism_work'/job['name'];work.mkdir(parents=True,exist_ok=True)
    os.chdir(work)
    cfg={**config,**job.get('config',{})};controls=job.get('controls',{})
    signature={'config':cfg,'controls':controls,'schedule':('embedded_mass_v2' if cfg.get('adaptive_domain_scale')=='total_element' else 'embedded_v1') if cfg.get('adaptive') else 'fixed_v1',
        'linked_sha256':hashlib.sha256((ROOT/'src/phreeqpyne/icdr/linked.py').read_bytes()).hexdigest(),
        'database_sha256':hashlib.sha256(Path(database).read_bytes()).hexdigest()}
    intervals=None
    if cfg.get('replay_accepted_case'):
        source=json.loads((work.parent/cfg['replay_accepted_case']/'result.json').read_text(encoding='utf-8'))
        intervals=[half for dt in source['evidence']['accepted_intervals_s'] for half in (dt/2,dt/2)]
        signature.update(schedule='replayed_accepted_halfsteps_v1',
            physical_intervals_sha256=hashlib.sha256(json.dumps(intervals).encode()).hexdigest())
    target=work/'result.json'
    if target.exists():
        prior=json.loads(target.read_text(encoding='utf-8'))
        if prior['signature']==signature:return str(target)
    evidence={};runner=adaptive_advance if cfg.get('adaptive') else advance
    extra={'intervals_s':intervals} if intervals is not None else {}
    row,profiles,ledger=runner(cfg,original,Path(database),Path(dll),job['name'],controls=controls,evidence=evidence,**extra)
    row.update(variant=job.get('variant','full'),intervention=job.get('intervention','baseline'),
        surface_inactive_phases=json.dumps(cfg.get('surface_inactive_phases',[])),
        interior_inactive_phases=json.dumps(cfg.get('interior_inactive_phases',[])))
    target.write_text(json.dumps({'signature':signature,'metrics':row,'profiles':profiles,'ledger':ledger,'evidence':evidence}),encoding='utf-8')
    return str(target)


def adaptive_advance(config,original,database,dll,label,*,controls=None,evidence=None):
    """Embedded whole-interval vs two-half-interval control, accepted fine state.

    Discarded coarse/rejected chemical states and fluxes are restored in full.
    A local error estimate does not certify global temporal/spatial convergence.
    """
    import time
    chem=SavedStateChemistry(database,dll);m=LinkedEquilibriumModel(chem,config,original,**(controls or {}))
    start=time.perf_counter();initial=spatial_inventory(m);dt=config.get('initial_dt_s',.015625)
    tol=config['adaptive_rtol'];phase_tol=config.get('adaptive_phase_rtol',2*tol)
    absolute=1e-18;outer=np.zeros(len(CHANNELS));inner=outer.copy()
    cell_transport=np.zeros((len(m.cells),len(CHANNELS)));cell_reaction=cell_transport.copy()
    trace=[];snapshots=[];accepted=[];rejected=0;maxdrift=0.
    try:
        while m.time_s<config['end_time_s']-1e-10:
            next_time=min([x for x in (.5,1.,5.,10.,config['end_time_s']) if x>m.time_s+1e-10])
            dt=min(dt,config['dt_s'],next_time-m.time_s)
            saved=m.snapshot();m.step(dt);coarse=spatial_inventory(m)
            compartments=[(np.array(s.amounts)*w,phase_amounts(s.raw),w,dict(s.diagnostics)) for s,w in [(m.bulk,m.bulk_capacity),(m.surface,m.surface_capacity)]]
            m.restore(saved);left=m.step(dt/2);right=m.step(dt/2);fine=spatial_inventory(m)
            error=0.
            for e in ('Cu','Fe','S','Au'):
                a=np.array([r[f'total_{e}_mol'] for r in coarse]);b=np.array([r[f'total_{e}_mol'] for r in fine])
                error=max(error,float(sum(abs(a-b))/(absolute+tol*sum(abs(b)))))
            for p in STOICH:
                a=np.array([r[f'phase_{p}_mol'] for r in coarse]);b=np.array([r[f'phase_{p}_mol'] for r in fine])
                error=max(error,float(sum(abs(a-b))/(absolute+phase_tol*sum(abs(b)))))
            for (a,phases,w,diagnostics),state in zip(compartments,(m.bulk,m.surface)):
                for e in ('Cu','Fe','S','Au'):
                    k=CHANNELS.index(e);b=state.amounts[k]*w
                    scale=abs(b)
                    if config.get('adaptive_domain_scale')=='total_element':
                        scale+=w*sum(n*STOICH[p].get(e,0) for p,n in phase_amounts(state.raw).items())
                    error=max(error,abs(a[k]-b)/(absolute+tol*scale))
                if config.get('adaptive_domain_scale')=='total_element':
                    for key in ('pH','pe'):
                        error=max(error,abs(state.diagnostics[key]-diagnostics[key])/.001)
            if error>1:
                m.restore(saved);rejected+=1;dt*=max(.2,.8/math.sqrt(error))
                if dt<1e-7:raise RuntimeError('adaptive timestep exhausted; no forced acceptance')
                continue
            accepted.append(dt)
            for report in (left,right):
                outer+=report['bulk_to_surface_mol'];inner+=report['surface_to_interior_mol']
                cell_transport+=report['cell_net_transport_mol'];cell_reaction+=report['cell_aqueous_reaction_change_mol']
                maxdrift=max(maxdrift,max(map(abs,report['relative_drift'].values())))
            row={'experiment':label,'time_s':m.time_s,'accepted_interval_s':dt,'embedded_error_ratio':error,
                'surface_post_equilibrium_pH':m.surface.diagnostics['pH'],'surface_post_equilibrium_pe':m.surface.diagnostics['pe']}
            for e in ('Cu','Fe','S','Au'):
                k=CHANNELS.index(e);row[f'cumulative_bulk_to_surface_{e}_mol']=outer[k]
                row[f'cumulative_surface_to_interior_{e}_mol']=inner[k]
            trace.append(row)
            if any(abs(m.time_s-x)<1e-9 for x in (.5,1,5,10,20)):
                snapshots.extend({'experiment':label,'time_s':m.time_s,**p} for p in fine)
                print(f'adaptive progress {label}: t={m.time_s:g}s accepted={len(accepted)} rejected={rejected}',flush=True)
            dt*=min(2.,.9/math.sqrt(max(error,1e-12)))
        row,profiles=metrics(m,label,maxdrift)
        row.update(elapsed_s=time.perf_counter()-start,rim_mesh_power=config.get('rim_mesh_power',1),
            accepted_macrosteps=len(accepted),accepted_chemical_substeps=2*len(accepted),rejected_trials=rejected,
            adaptive_rtol=tol,min_dt_s=min(accepted)/2,max_dt_s=max(accepted)/2,
            adaptive_domain_scale=config.get('adaptive_domain_scale','aqueous'),
            min_shell_width_m=float(np.diff(m.faces).min()))
        ledger=[]
        for i,(a,b) in enumerate(zip(initial,profiles)):
            for e in ('Cu','Fe','S','Au'):
                k=CHANNELS.index(e);ledger.append({'experiment':label,'cell':i,'element':e,
                    'initial_aqueous_mol':a[f'aq_{e}_mol'],'initial_solid_mol':a[f'solid_{e}_mol'],
                    'final_aqueous_mol':b[f'aq_{e}_mol'],'final_solid_mol':b[f'solid_{e}_mol'],
                    'net_transport_mol':cell_transport[i,k],'aqueous_reaction_change_mol':cell_reaction[i,k]})
        if evidence is not None:evidence.update(checkpoint=m.checkpoint(),trace=trace,snapshots=snapshots,
            initial_inventory=m.initial,accepted_intervals_s=accepted)
        print(f'adaptive {label}: cells={len(m.cells)} accepted={len(accepted)} rejected={rejected} elapsed={row["elapsed_s"]:.1f}s',flush=True)
        return row,profiles,ledger
    finally:m.close();chem.close()


def localize_profile_error(a,b,key,radius):
    """Partition exact unsmoothed L1 error among three fixed physical regions."""
    from .cfas_research import profile_difference
    whole,_=profile_difference(a,b,key);result=[]
    def clipped(rows,lo,hi):
        kept=[]
        for row in rows:
            left=max(lo,row['inner_radius_m']);right=min(hi,row['outer_radius_m'])
            if right>left:
                fraction=(right**3-left**3)/(row['outer_radius_m']**3-row['inner_radius_m']**3)
                kept.append({'inner_radius_m':left,'outer_radius_m':right,key:row[key]*fraction})
        return kept
    for region,lo,hi in [('core_half_radius',0.,radius/2),('middle',radius/2,radius-1e-5),('outer_10_um',radius-1e-5,radius)]:
        error,_=profile_difference(clipped(a,lo,hi),clipped(b,lo,hi),key)
        result.append({'region':region,'inner_radius_m':lo,'outer_radius_m':hi,
            'unaveraged_error_L1_mol':error,'share_of_whole_L1_error':error/whole if whole else 0.})
    np.testing.assert_allclose(sum(r['unaveraged_error_L1_mol'] for r in result),whole,rtol=1e-12,atol=1e-25)
    return result


def numerical_suite(config,original,database,dll,outdir,workers=3,job_names=None):
    from .cfas_research import profile_difference
    protocol=json.loads((ROOT/'cases/cfas/numerical_focus.json').read_text(encoding='utf-8'));done=[]
    cfg={**config,**protocol['common']}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=protocol['jobs']
        if job_names:
            if not set(job_names)<={j['name'] for j in jobs}:raise ValueError('unknown numerical job')
            jobs=[j for j in jobs if j['name'] in job_names]
        ordinary=[j for j in jobs if not j.get('config',{}).get('replay_accepted_case')]
        replay=[j for j in jobs if j.get('config',{}).get('replay_accepted_case')]
        for j in replay:
            source=j['config']['replay_accepted_case']
            if not any(k['name']==source for k in ordinary):
                ordinary.append(next(k for k in protocol['jobs'] if k['name']==source))
        for batch in (ordinary,replay):
            tasks=[pool.submit(study_case,cfg,original,str(database),str(dll),j) for j in batch]
            for future in as_completed(tasks):done.append(json.loads(Path(future.result()).read_text(encoding='utf-8')))
    definitions={j['name']:j for j in protocol['jobs']}
    for result in done:
        definition=definitions[result['metrics']['experiment']]
        result['metrics']['intervention']=definition.get('intervention','baseline')
    if job_names:return done  # Resumable partial run; do not overwrite complete tables.
    publish_studies(done,outdir,'numerical');by={r['metrics']['experiment']:r for r in done};rows=[]
    source_partition(outdir,prefix='numerical')
    for r in done:np.testing.assert_allclose(list(r['evidence']['initial_inventory'].values()),list(done[0]['evidence']['initial_inventory'].values()),rtol=1e-14,atol=1e-25)
    localization=[]
    for pair in protocol['comparisons']:
        a,b=by[pair['coarse']],by[pair['fine']]
        for quantity,key in [('Cu','total_Cu_mol'),('Au','total_Au_mol'),('Pyrite','phase_Pyrite_mol'),
                ('Chalcopyrite(alpha)','phase_Chalcopyrite(alpha)_mol')]:
            localization.extend({'comparison':pair['name'],'quantity':quantity,**r}
                for r in localize_profile_error(a['profiles'],b['profiles'],key,cfg['radius_m']))
        if pair['name'].endswith('space_matched_time'):
            np.testing.assert_array_equal([r['time_s'] for r in a['evidence']['trace']],
                [r['time_s'] for r in b['evidence']['trace']])
        if pair['name'].endswith('replayed_halfsteps'):
            np.testing.assert_array_equal([r['time_s'] for r in a['evidence']['trace']],
                [r['time_s'] for r in b['evidence']['trace']][1::2])
        for e in ('Cu','Fe','S','Au'):
            error,scale=profile_difference(a['profiles'],b['profiles'],f'total_{e}_mol')
            rows.append({'comparison':pair['name'],'quantity':e,'norm':'unaveraged_union_L1','relative_difference':error/max(scale,1e-18),'passed':error<=1e-18+.02*scale})
            ca=sum(p[f'total_{e}_mol'] for p in a['profiles']);cb=sum(p[f'total_{e}_mol'] for p in b['profiles'])
            rows.append({'comparison':pair['name'],'quantity':e,'norm':'interior_total_inventory','relative_difference':abs(ca-cb)/max(abs(cb),1e-18),'passed':abs(ca-cb)<=1e-18+.02*abs(cb)})
        for phase in STOICH:
            error,scale=profile_difference(a['profiles'],b['profiles'],f'phase_{phase}_mol')
            rows.append({'comparison':pair['name'],'quantity':phase,'norm':'phase_union_L1','relative_difference':error/max(scale,1e-18),'passed':error<=1e-18+.05*scale})
            ca=a['metrics'][f'interior_{phase}_mol'];cb=b['metrics'][f'interior_{phase}_mol']
            rows.append({'comparison':pair['name'],'quantity':phase,'norm':'phase_total_inventory','relative_difference':abs(ca-cb)/max(abs(cb),1e-18),'passed':abs(ca-cb)<=1e-18+.05*abs(cb)})
        regions_a=region_inventories(a['profiles'],cfg['radius_m']);regions_b=region_inventories(b['profiles'],cfg['radius_m'])
        for x,y in zip(regions_a,regions_b):
            error=abs(x['total_mol']-y['total_mol']);scale=abs(y['total_mol'])
            rows.append({'comparison':pair['name'],'quantity':x['element'],'norm':x['region'],'relative_difference':error/max(scale,1e-18),'passed':error<=1e-18+.02*scale})
        for domain in ('surface','bulk'):
            for element in ('Cu','Fe','S','Au'):
                key=f'{domain}_{element}_aq_mol';ca=a['metrics'][key];cb=b['metrics'][key]
                rows.append({'comparison':pair['name'],'quantity':domain+'_'+element,
                    'norm':'aqueous_inventory','relative_difference':abs(ca-cb)/max(abs(cb),1e-18),
                    'passed':abs(ca-cb)<=1e-18+.02*abs(cb)})
            for key in ('pH','pe'):
                error=abs(a['metrics'][domain+'_'+key]-b['metrics'][domain+'_'+key])
                rows.append({'comparison':pair['name'],'quantity':domain+'_'+key,'norm':'absolute_chemical_state','absolute_difference':error,'passed':error<=.001})
        for interface in ('bulk_to_surface','surface_to_interior'):
            for element in ('Cu','Fe','S','Au'):
                key=f'cumulative_{interface}_{element}_mol'
                ca=a['evidence']['trace'][-1][key];cb=b['evidence']['trace'][-1][key]
                rows.append({'comparison':pair['name'],'quantity':interface+'_'+element,
                    'norm':'signed_cumulative_exchange','relative_difference':abs(ca-cb)/max(abs(cb),1e-18),
                    'passed':abs(ca-cb)<=1e-18+.02*abs(cb)})
    pd.DataFrame(rows).to_csv(outdir/'numerical_reliability.csv',index=False)
    pd.DataFrame(localization).to_csv(outdir/'numerical_error_localization.csv',index=False)
    causal=[]
    pairs={'time_legacy':[['n_full_r12_tol0.01','n_surface_no_cu_sulfides_r12_tol0.00125'],
                   ['n_full_r12_tol0.005','n_surface_no_cu_sulfides_r12_tol0.000625']],
           'time':[['n_full_r12_tol0.0025','n_surface_no_cu_sulfides_r12_tol0.00125'],
                   ['n_full_r12_tol0.00125','n_surface_no_cu_sulfides_r12_tol0.000625']],
           'space_legacy':[['n_full_local_34_g002','n_surface_no_cu_sulfides_local_34_g002'],
                    ['n_full_local_54_g002','n_surface_no_cu_sulfides_local_54_g002']],
           'space':[['n_full_cus_mesh_87_g002','n_surface_no_cu_sulfides_front_87_g002'],
                    ['n_full_cus_mesh_131_g002','n_surface_no_cu_sulfides_front_131_g002']]}
    quantities=['interior_Chalcopyrite(alpha)_mol','interior_Pyrite_mol','interior_Bornite(alpha)_mol','surface_Au(element)_mol',
        *[f'cumulative_surface_to_interior_{e}_mol' for e in ('Cu','Fe','S','Au')]]
    for axis,levels in pairs.items():
        if not all(n in by for names in levels for n in names):continue
        if axis.startswith('space'):
            for full,control in levels:
                np.testing.assert_array_equal([r['time_s'] for r in by[full]['evidence']['trace']],
                    [r['time_s'] for r in by[control]['evidence']['trace']])
        for quantity in quantities:
            key='trace' if quantity.startswith('cumulative_') else 'metrics'
            values=[[by[n]['evidence'][key][-1][quantity] if key=='trace' else by[n][key][quantity] for n in names] for names in levels]
            coarse,fine=values;effect=fine[1]-fine[0];envelope=abs(fine[0]-coarse[0])+abs(fine[1]-coarse[1])
            causal.append({'resolution_axis':axis,'quantity':quantity,'unit':'mol','intervention':'surface_Cu_sulfides_inaccessible',
                'coarse_full_case':levels[0][0],'coarse_intervention_case':levels[0][1],
                'fine_full_case':levels[1][0],'fine_intervention_case':levels[1][1],
                'fine_full':fine[0],'fine_intervention':fine[1],'fine_effect':effect,'coarse_effect':coarse[1]-coarse[0],
                'observed_resolution_difference_envelope':envelope,'signal_over_observed_envelope':abs(effect)/max(envelope,1e-25),
                'interpretation':'Sum of both observed resolution changes only; no confidence interval or continuum error bound.'})
    pd.DataFrame(causal).to_csv(outdir/'numerical_causality.csv',index=False)
    profile_causal=[]
    for axis,levels in pairs.items():
        if not all(n in by for names in levels for n in names):continue
        for key in [*[f'total_{e}_mol' for e in ('Cu','Fe','S','Au')],
                *[f'phase_{p}_mol' for p in ('Chalcopyrite(alpha)','Bornite(alpha)','Chalcocite(alpha)')]]:
            coarse_full,coarse_control=[by[n]['profiles'] for n in levels[0]]
            fine_full,fine_control=[by[n]['profiles'] for n in levels[1]]
            signal,_=profile_difference(fine_full,fine_control,key)
            full_change,_=profile_difference(coarse_full,fine_full,key)
            control_change,_=profile_difference(coarse_control,fine_control,key)
            envelope=full_change+control_change
            profile_causal.append({'resolution_axis':axis,'quantity':key,'unit':'mol',
                'fine_full_case':levels[1][0],'fine_intervention_case':levels[1][1],
                'unaveraged_effect_L1_mol':signal,'observed_resolution_envelope_L1_mol':envelope,
                'signal_over_observed_envelope':signal/max(envelope,1e-25),
                'interpretation':'Exact FV-union L1; an effect above observed changes does not certify fine zoning or a continuum error bound.'})
    pd.DataFrame(profile_causal).to_csv(outdir/'numerical_profile_causality.csv',index=False)
    feedback=[];gold_budgets=[]
    feedback_pairs={'time_legacy':[['n_full_r12_tol0.01','n_interior_no_hematite_r12_tol0.01'],
            ['n_full_r12_tol0.005','n_interior_no_hematite_r12_tol0.005']],
        'time':[['n_full_r12_tol0.0025','n_interior_no_hematite_r12_tol0.0025'],
            ['n_full_r12_tol0.00125','n_interior_no_hematite_r12_tol0.00125']],
        'space':[['n_full_local_34_g002','n_interior_no_hematite_local_34_g002'],
            ['n_full_local_54_g002','n_interior_no_hematite_local_54_g002']],
        'space_rim':[['n_full_local_54_g002','n_interior_no_hematite_local_54_g002'],
            ['n_full_rim_93_g002','n_interior_no_hematite_rim_93_g002']],
        'space_error_marked':[['n_full_rim_93_g002','n_interior_no_hematite_rim_93_g002'],
            ['n_full_rim_159_g002','n_interior_no_hematite_rim_159_g002']]}
    quantities=['surface_pH','surface_pe',*[f'surface_{e}_aq_mol' for e in ('Cu','Fe','S','Au')],
        *[f'surface_{p}_mol' for p in ('Au(element)','Pyrite','Chalcopyrite(alpha)','Bornite(alpha)')],
        *[f'cumulative_{interface}_{e}_mol' for interface in ('bulk_to_surface','surface_to_interior') for e in ('Cu','Fe','S','Au')]]
    for axis,levels in feedback_pairs.items():
        if not all(n in by for names in levels for n in names):continue
        if axis.startswith('space'):
            for first,second in levels:
                np.testing.assert_array_equal([r['time_s'] for r in by[first]['evidence']['trace']],
                    [r['time_s'] for r in by[second]['evidence']['trace']])
        for quantity in quantities:
            values=[[by[n]['evidence']['trace'][-1][quantity] if quantity.startswith('cumulative_')
                else by[n]['metrics'][quantity] for n in names] for names in levels]
            coarse,fine=values;effect=fine[1]-fine[0];envelope=abs(fine[0]-coarse[0])+abs(fine[1]-coarse[1])
            feedback.append({'resolution_axis':axis,'quantity':quantity,'unit':'dimensionless' if quantity in ('surface_pH','surface_pe') else 'mol',
                'coarse_full_case':levels[0][0],'coarse_intervention_case':levels[0][1],
                'fine_full_case':levels[1][0],'fine_intervention_case':levels[1][1],
                'fine_full':fine[0],'fine_intervention':fine[1],'fine_effect':effect,'coarse_effect':coarse[1]-coarse[0],
                'observed_resolution_difference_envelope':envelope,'signal_over_observed_envelope':abs(effect)/max(envelope,1e-25),
                'exceeds_observed_resolution_envelope':abs(effect)>envelope,
                'scope':(f'12-cell paired{100*by[levels[0][0]]["signature"]["config"]["adaptive_rtol"]:g}%/'+
                    f'{100*by[levels[1][0]]["signature"]["config"]["adaptive_rtol"]:g}% time control.' if axis.startswith('time') else
                    f'{by[levels[0][0]]["metrics"]["n_shells"]}/{by[levels[1][0]]["metrics"]["n_shells"]} local grids with identical graded times.')+
                    '20s endpoint only, no joint/transient certificate. pH/pe refer to the final interval surface chemical pass. Not a confidence interval or geologic significance test.'})
        full,control=[by[n] for n in levels[1]]
        ft,ct=[pd.DataFrame(r['evidence']['trace']) for r in (full,control)]
        for target in (.5,1.,5.,10.,20.):
            if axis.startswith('space'):
                index=max(0,int(np.searchsorted(ft.time_s.to_numpy(),target,side='right')-1))
                first,second=ft.iloc[index],ct.iloc[index]
            else:
                first=ft[np.isclose(ft.time_s,target,rtol=0,atol=1e-9)].iloc[-1]
                second=ct[np.isclose(ct.time_s,target,rtol=0,atol=1e-9)].iloc[-1]
            outer=second.cumulative_bulk_to_surface_Au_mol-first.cumulative_bulk_to_surface_Au_mol
            inner=second.cumulative_surface_to_interior_Au_mol-first.cumulative_surface_to_interior_Au_mol
            row={'resolution_axis':axis,'full_case':levels[1][0],'intervention_case':levels[1][1],
                'requested_sample_time_s':target,'actual_full_time_s':first.time_s,'actual_control_time_s':second.time_s,
                'bulk_to_surface_Au_effect_mol':outer,'surface_to_interior_Au_effect_mol':inner,
                'surface_total_Au_effect_mol':outer-inner,
                'surface_chemical_pass_pH_effect':second.surface_post_equilibrium_pH-first.surface_post_equilibrium_pH,
                'scope':'Control minus full; cumulative native exchange, no interpolation. Conservative attribution, not native-gold dissolution along one trajectory. Phase/aqueous split only at20s.'}
            if target==20.:
                aq=control['metrics']['surface_Au_aq_mol']-full['metrics']['surface_Au_aq_mol']
                solid=control['metrics']['surface_Au(element)_mol']-full['metrics']['surface_Au(element)_mol']
                row.update(surface_aqueous_Au_effect_mol=aq,surface_native_Au_effect_mol=solid,
                    derived_surface_native_Au_effect_mol=outer-inner-aq,
                    endpoint_budget_residual_mol=solid-(outer-inner-aq))
            gold_budgets.append(row)
    pd.DataFrame(feedback).to_csv(outdir/'numerical_feedback_causality.csv',index=False)
    pd.DataFrame(gold_budgets).to_csv(outdir/'numerical_feedback_au_budget.csv',index=False)
    selected_full_speciation(outdir,database,dll)
    (outdir/'numerical_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return done


def selected_full_speciation(outdir,database,dll):
    """Observe all cells of the selected immutable restart, without mineral reaction."""
    from .linked import AU_SPECIES
    outdir=Path(outdir).resolve();path=outdir/'numerical_restart.json';before=hashlib.sha256(path.read_bytes()).hexdigest()
    saved=json.loads(path.read_text(encoding='utf-8'));cp=saved['checkpoint']
    work=ROOT/'auxiliary_outputs/cfas_mechanism_work/selected_speciation';work.mkdir(parents=True,exist_ok=True)
    cwd=Path.cwd();os.chdir(work)
    try:
        rows=validation_speciation({'metrics':{'experiment':saved['experiment']},'evidence':{'checkpoint':cp}},
            database,dll,include_all_cells=True)
    finally:os.chdir(cwd)
    frame=pd.DataFrame(rows);frame['temperature_c']=240.;frame['pressure_atm']=saved['signature']['config']['pressure_atm']
    frame['capacity_kg']=[cp['capacity_kg'][int(d[5:])] if d.startswith('cell_') else
        cp[d+'_capacity_kg'] for d in frame.domain]
    residual=frame[['m_'+s for s in AU_SPECIES]].sum(axis=1)*frame.water_kg-frame.aq_Au_mol
    frame['species_Au_inventory_residual_mol']=residual
    frame.to_csv(outdir/'numerical_speciation.csv',index=False)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=before:raise ValueError('speciation changed the accepted restart')
    info={'experiment':saved['experiment'],'restart_sha256':before,'rows':len(frame),
        'interior_cells':int(frame.domain.str.startswith('cell_').sum()),'time_s':cp['time_s'],
        'temperature_c':240.,'pressure_atm':saved['signature']['config']['pressure_atm'],
        'max_abs_species_Au_inventory_residual_mol':float(residual.abs().max()),
        'max_relative_species_Au_inventory_residual':float((residual.abs()/frame.aq_Au_mol.abs().clip(lower=1e-30)).max()),
        'accepted_restart_file_preserved':True,'scope':'Aqueous speciation/activity/SI observation only; no physical step, mineral reaction or independent complex flux.'}
    masks={'bulk':frame.domain=='bulk','surface':frame.domain=='surface','interior':frame.domain.str.startswith('cell_')}
    info['gold_budget_mol']={domain:{'aqueous':float(frame.loc[mask,'aq_Au_mol'].sum()),
        'native_gold':float(frame.loc[mask,'solid_Au_mol'].sum())} for domain,mask in masks.items()}
    represented=frame[['m_'+s for s in AU_SPECIES]].sum(axis=1)
    hs=(frame['m_Au(HS)2-']+frame.m_AuHS)/represented
    chloride=frame[['m_'+s for s in ('AuCl','AuCl2-','AuCl3-2','AuCl4-')]].sum(axis=1)/represented
    info['aqueous_gold_species_molar_fraction']={'HS_range':[float(hs.min()),float(hs.max())],'Cl_max':float(chloride.max())}
    info['bulk_solid_accessibility']={'native_gold':cp['bulk_gold'],'configured_minerals':cp['bulk_minerals']}
    provenance=outdir/'numerical_provenance.json';record=json.loads(provenance.read_text(encoding='utf-8'))
    record['selected_full_speciation']=info;provenance.write_text(json.dumps(record,indent=2),encoding='utf-8')
    return info


def reaction_band_diagnostics(outdir):
    """Actual FV phase support and accepted-time threshold crossings, no phase interpolation."""
    events=[];bands=[]
    sources=[('baseline',outdir/'validation_trace.csv',outdir/'validation_snapshots.csv'),
             ('selective',outdir/'mechanism_trace.csv',outdir/'mechanism_snapshots.csv'),
             ('numerical',outdir/'numerical_trace.csv',outdir/'numerical_snapshots.csv')]
    for source,trace_path,snapshot_path in sources:
        trace=pd.read_csv(trace_path)
        for name,t in trace.groupby('experiment'):
            t=t.sort_values('time_s')
            for domain in ('surface','interior'):
                for phase in STOICH:
                    key=domain+'_'+phase+'_mol'
                    if key not in t or t[key].isna().all():continue
                    on=t[key].fillna(0).to_numpy()>1e-18
                    for i in np.flatnonzero(on[1:]!=on[:-1])+1:
                        events.append({'source':source,'experiment':name,'domain':domain,'phase':phase,
                            'lower_time_s':t.time_s.iloc[i-1],'upper_time_s':t.time_s.iloc[i],
                            'event':'appears' if on[i] else 'disappears','threshold_mol':1e-18})
        snapshots=pd.read_csv(snapshot_path)
        for (name,time),p in snapshots.groupby(['experiment','time_s']):
            radius=p.outer_radius_m.max()
            for phase in STOICH:
                occupied=p[p['phase_'+phase+'_mol']>1e-18]
                bands.append({'source':source,'experiment':name,'time_s':time,'phase':phase,
                    'total_inventory_mol':p['phase_'+phase+'_mol'].sum(),'occupied_cells':len(occupied),
                    'inner_support_depth_um':(radius-occupied.inner_radius_m.min())*1e6 if len(occupied) else np.nan,
                    'outer_support_depth_um':(radius-occupied.outer_radius_m.max())*1e6 if len(occupied) else np.nan,
                    'definition':'Actual FV support above1e-18mol/cell; not a fitted or interpolated reaction front'})
    pd.DataFrame(events).to_csv(outdir/'numerical_phase_events.csv',index=False)
    pd.DataFrame(bands).to_csv(outdir/'numerical_reaction_bands.csv',index=False)
    boundary=[]
    for name,p in pd.read_csv(outdir/'numerical_profiles.csv').groupby('experiment'):
        p=p.sort_values('inner_radius_m');radius=p.outer_radius_m.max();rim=p.iloc[-1]
        depth=radius-p.radius_m
        for key in [f'total_{e}_mol' for e in ('Cu','Fe','S','Au')]+[f'phase_{phase}_mol' for phase in STOICH]:
            total=float(p[key].sum());outer=float(rim[key])
            boundary.append({'experiment':name,'quantity':key,'n_shells':len(p),
                'outermost_cell_width_um':(rim.outer_radius_m-rim.inner_radius_m)*1e6,
                'interior_inventory_mol':total,'outermost_cell_inventory_mol':outer,
                'outermost_cell_inventory_fraction':outer/total if total>0 else np.nan,
                'inventory_weighted_depth_um':float((p[key]*depth).sum()/total*1e6) if total>0 else np.nan,
                'scope':'Actual terminal FV inventories and volume-centroid depth; first-cell fraction is mesh-dependent. No inferred physical front width or continuum singularity.'})
    pd.DataFrame(boundary).to_csv(outdir/'numerical_boundary_localization.csv',index=False)
    exchanges=[]
    for name,t in pd.read_csv(outdir/'numerical_trace.csv').groupby('experiment'):
        t=t.sort_values('time_s')
        for interface in ('bulk_to_surface','surface_to_interior'):
            for element in ('Cu','Fe','S','Au'):
                key=f'{interface}_{element}_mol';cumulative=t['cumulative_'+key]
                per_step=t[key] if key in t else pd.Series(np.nan,index=t.index)
                if per_step.isna().all():
                    per_step=cumulative.diff();per_step.iloc[0]=cumulative.iloc[0]
                    resolution='saved accepted macro-interval net; two halfstep directions not separately retained'
                else:
                    if per_step.isna().any():raise ValueError('partially missing interface exchange history')
                    resolution='individual accepted physical step'
                positive=float(per_step.clip(lower=0).sum())
                negative=float(-per_step.clip(upper=0).sum());net=float(cumulative.iloc[-1])
                np.testing.assert_allclose(positive-negative,net,rtol=1e-7,atol=1e-24)
                exchanges.append({'experiment':name,'interface':interface,'element':element,
                    'end_time_s':float(t.time_s.iloc[-1]),'integrated_inward_mol':positive,
                    'integrated_outward_mol':negative,'signed_cumulative_exchange_mol':net,
                    'absolute_exchange_mol':positive+negative,
                    'absolute_net_over_absolute_exchange':abs(net)/(positive+negative) if positive+negative>0 else np.nan,
                    'exchange_resolution':resolution,
                    'scope':'Positive/negative saved-interval net exchanges, not molecular one-way flux. Inward follows interface name. Macro sums cannot resolve within-macro reversals. Does not waive signed-net convergence.'})
    pd.DataFrame(exchanges).to_csv(outdir/'numerical_signed_exchange.csv',index=False)


def write_boundary_samples(outdir):
    """Reconstruct the actual aqueous boundary used before interior transport."""
    metrics=pd.read_csv(outdir/'mechanism_metrics.csv').set_index('experiment')
    trace=pd.read_csv(outdir/'mechanism_trace.csv');rows=[]
    for name in ('m_full','m_surface_no_cu_sulfides','m_surface_no_cu_solids','m_inert_surface'):
        if name not in metrics.index:continue
        q=trace[trace.experiment==name]
        for time in (q.time_s.min(),.5,1.,5.,10.,20.):
            selected=q[np.isclose(q.time_s,time,rtol=0,atol=1e-10)]
            if len(selected)!=1:raise ValueError('missing sampled physical time')
            r=selected.iloc[0];capacity=metrics.loc[name,'surface_water_kg']
            for e in ('Cu','Fe','S','Au'):
                post=r[f'surface_accepted_aqueous_{e}_mol']+r[f'surface_to_interior_{e}_mol']
                rows.append({'experiment':name,'time_s':time,'element':e,
                    'post_surface_chemical_aqueous_mol_per_initial_kgw':post/capacity,
                    'signed_surface_to_interior_mol':r[f'surface_to_interior_{e}_mol'],
                    'surface_native_Cu_mol':r['surface_Cu(element)_mol'],
                    'surface_Cu_in_sulfides_mol':sum(r[f'surface_{p}_mol']*STOICH[p].get('Cu',0) for p in ('Pyrite','Chalcopyrite(alpha)','Bornite(alpha)','Chalcocite(alpha)')),
                    'surface_Fe_in_sulfides_mol':sum(r[f'surface_{p}_mol']*STOICH[p].get('Fe',0) for p in ('Pyrite','Chalcopyrite(alpha)','Bornite(alpha)','Chalcocite(alpha)')),
                    'surface_Fe_in_oxides_mol':2*r['surface_Hematite_mol']+3*r['surface_Magnetite_mol'],
                    'surface_native_Au_mol':r['surface_Au(element)_mol']})
    pd.DataFrame(rows).to_csv(outdir/'mechanism_boundary_samples.csv',index=False)


def verify_mechanism_results(outdir):
    """Summarize current tables without turning successful execution into release."""
    checks={};frames={}
    for prefix,protocol in [('mechanism','mechanisms'),('numerical','numerical_focus')]:
        frame=pd.read_csv(outdir/f'{prefix}_metrics.csv');frames[prefix]=frame
        declared=json.loads((ROOT/f'cases/cfas/{protocol}.json').read_text())['jobs']
        checks[prefix]={'completed_cases':len(frame),'declared_cases':len(declared),
            'complete':set(frame.experiment)=={j['name'] for j in declared},
            'max_step_relative_drift':float(frame.max_relative_drift.max()),
            'max_serialized_relative_residual':float(frame.filter(regex='^saved_state_relative_residual_').abs().max().max())}
        if not checks[prefix]['complete']:raise ValueError(f'{prefix} cases incomplete')
        checks[prefix]['mass_conservation_passed']=max(checks[prefix]['max_step_relative_drift'],checks[prefix]['max_serialized_relative_residual'])<=1e-7
        ledger=pd.read_csv(outdir/f'{prefix}_sources.csv')
        residual=ledger.final_aqueous_mol+ledger.final_solid_mol-ledger.initial_aqueous_mol-ledger.initial_solid_mol-ledger.net_transport_mol
        checks[prefix]['max_absolute_cell_inventory_budget_residual_mol']=float(residual.abs().max())
    access=pd.read_csv(outdir/'mechanism_access.csv');frozen=access[~access.reaction_allowed]
    frozen_ok=bool(np.allclose(frozen.initial_stock_mol,frozen.final_stock_mol,rtol=1e-14,atol=1e-25))
    feedback=pd.read_csv(outdir/'mechanism_feedback_trace.csv')
    cut=feedback[feedback.experiment=='m_no_feedback_interior_no_hematite']
    columns=['delta_next_surface_input_mol','delta_next_surface_aqueous_reaction_mol','delta_next_surface_pH']
    cut_zero=bool((cut[columns].to_numpy()==0).all())
    reliability=pd.read_csv(outdir/'numerical_reliability.csv')
    failures=reliability[~reliability.passed].replace({np.nan:None}).to_dict('records')
    protocol=json.loads((ROOT/'cases/cfas/numerical_focus.json').read_text())
    current=reliability[reliability.comparison.isin(protocol['current_acceptance_comparisons'])]
    current_fields=current[current.norm.isin(['unaveraged_union_L1','phase_union_L1'])]
    current_regions=current[current.norm.isin(['core_half_radius','outer_10_um','whole_interior','interior_total_inventory','phase_total_inventory'])]
    current_chemical=current[current.norm.isin(['aqueous_inventory','absolute_chemical_state','signed_cumulative_exchange'])]
    thermal=pd.read_csv(outdir/'thermal_metrics.csv')
    temperature_scan=pd.read_csv(outdir/'mechanism_thermal_temperature.csv')
    checks['thermal']={'completed_cases':len(thermal),'declared_cases':4,'complete':len(thermal)==4,
        'max_step_relative_drift':float(thermal.max_relative_drift.max()),
        'max_serialized_relative_residual':float(thermal.filter(regex='^saved_state_relative_residual_').abs().max().max())}
    checks['thermal']['mass_conservation_passed']=max(checks['thermal']['max_step_relative_drift'],checks['thermal']['max_serialized_relative_residual'])<=1e-7
    repeat=pd.read_csv(outdir/'numerical_equilibrium_repeat.csv');ranges=repeat.groupby('cell')[['pH','pe']].agg(lambda x:x.max()-x.min())
    tests=(outdir/'mechanism_tests.log').read_text(encoding='utf-8-sig',errors='replace')
    summaries=re.findall(r'\d+ passed(?:, \d+ deselected)? in [^\r\n]+',tests)
    result={'status':'COMPUTATIONS_COMPLETE_SCIENTIFIC_QUANTITATIVE_RELEASE_NOT_PASSED',
        'execution':checks,'frozen_original_stocks_preserved':frozen_ok,'matched_feedback_cut_surface_response_exactly_zero':cut_zero,
        'numerical_all_declared_checks_passed':bool(reliability.passed.all()),'numerical_failures':failures,
        'current_numerical_acceptance':{'comparisons':protocol['current_acceptance_comparisons'],
            'unaveraged_fields_passed':bool(current_fields.passed.all()),
            'fixed_regions_and_stocks_passed':bool(current_regions.passed.all()),
            'chemical_state_and_exchange_passed':bool(current_chemical.passed.all()),
            'failed_checks':current[~current.passed].replace({np.nan:None}).to_dict('records'),
            'pointwise_scope':'Unaveraged volume-integrated L1 thresholds do not certify peak height, pointwise error or exact front location.',
            'scope':f'20s final inventories/profiles. Full model has a joint comparison; intervention time/grid checks are separate, not jointly certified. Not a certificate for every earlier transient or for all{len(frames["mechanism"])} selective controls.'},
        'thermal_cases':len(thermal),'accepted_data_selection_sensitivity_cases':int((thermal.scientific_use=='coherent_LLNL_cycle_sensitivity').sum()),
        'diagnostic_only_possible_transition_double_count_cases':int(thermal.scientific_use.str.startswith('DIAGNOSTIC_ONLY').sum()),
        'thermal_temperature_scan':{'temperatures':int(temperature_scan.temperature_c.nunique()),
            'models':temperature_scan.model.unique().tolist(),
            'pure_water_failed_evaluation_points':temperature_scan.loc[temperature_scan.pure_water_status=='FAILED_INITIAL_SOLUTION',['model','temperature_c']].to_dict('records'),
            'max_successful_medium_pair_logK_difference':float(temperature_scan.max_pure_minus_spectator_logK.max()),
            'scope':'Standard reaction constants only; spectator-solution evaluation is not phase-state or independent experimental validation.'},
        'zero_transport_equilibrium_repeat':{'cells':int(repeat.cell.nunique()),'repeats_per_cell':int(repeat['repeat'].max()),
            'max_pH_range':float(ranges.pH.max()),'max_pe_range':float(ranges.pe.max()),
            'scope':'Selected m_full12-cell20s core, middle, rim and Pyrite-rich saved states only; not the finest numerical grid or all near-appearance states.'},
        'exploration':json.loads((outdir/'exploration/verification.json').read_text()),
        'tests_summary':summaries if summaries else ['No passing complete suite summary found'],
        'test_command_evidence':[json.loads(line) for line in tests.splitlines()
            if re.match(r'^\{"record_kind":\s*"final_regression_execution"',line)],
        'selected_full_speciation':json.loads((outdir/'numerical_provenance.json').read_text()).get('selected_full_speciation'),
        'reverse_feedback_endpoint_resolution_comparison':pd.read_csv(outdir/'numerical_feedback_causality.csv').to_dict('records'),
        'limits':[f'Selective{len(frames["mechanism"])}-case matrix is matched screening, not intervention-specific convergence certification.',
            'A coherent LLNL cycle sensitivity is not stable240C polymorph validation. High-branch overlays may double-count transitions.',
            '40atm remains conditional; no validated mixture EOS or calibrated experimental geometry/flow.',
            'No passive Cu source tracer or gold in sulfide lattices is modelled.']}
    if not frozen_ok or not cut_zero or not all(c['complete'] and c['mass_conservation_passed'] for c in checks.values()):raise ValueError('mechanism conservation/causal-path checks failed')
    (outdir/'mechanism_verification.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    return result


def equilibrium_repeat_diagnostic(outdir,database,dll,repeats=50):
    """Zero-transport fixed-point probe, not an extra physical reaction path."""
    from .linked import ChemicalState
    restart=outdir/'mechanism_restart.json'
    if not restart.exists():restart=outdir/'numerical_restart.json'
    saved=json.loads(restart.read_text());cp=saved['checkpoint']
    pyrite_cell=max(range(len(cp['cells'])),key=lambda i:cp['capacity_kg'][i]*phase_amounts(cp['cells'][i]['raw']).get('Pyrite',0))
    indices=sorted({0,len(cp['cells'])//2,len(cp['cells'])-1,pyrite_cell});rows=[]
    work=ROOT/'auxiliary_outputs/cfas_mechanism_work/equilibrium_repeat';work.mkdir(parents=True,exist_ok=True)
    cwd=Path.cwd();os.chdir(work);chem=SavedStateChemistry(database,dll)
    try:
        for index in indices:
            state=ChemicalState(**cp['cells'][index]);capacity=cp['capacity_kg'][index]
            for iteration in range(repeats+1):
                phases=phase_amounts(state.raw)
                row={'experiment':saved['experiment'],'cell':index,'repeat':iteration,'physical_time_s':cp['time_s'],
                    'pH':state.diagnostics['pH'],'pe':state.diagnostics['pe']}
                for e in ('Cu','Fe','S','Au','H','O'):
                    row[e+'_total_mol']=capacity*(state.amounts[CHANNELS.index(e)]+sum(n*STOICH[p].get(e,0) for p,n in phases.items()))
                row.update({f'phase_{p}_mol':capacity*n for p,n in phases.items()});rows.append(row)
                if iteration<repeats:state=chem.react(state)
        pd.DataFrame(rows).to_csv(outdir/'numerical_equilibrium_repeat.csv',index=False)
    finally:chem.close();os.chdir(cwd)


def mechanism_suite(config,original,database,dll,outdir,workers=4):
    protocol=json.loads((ROOT/'cases/cfas/mechanisms.json').read_text(encoding='utf-8'))
    common={**config,**protocol['common']};completed=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(study_case,common,original,str(database),str(dll),j) for j in protocol['jobs']]
        for future in as_completed(tasks):completed.append(json.loads(Path(future.result()).read_text(encoding='utf-8')))
    completed.sort(key=lambda r:r['metrics']['experiment'])
    initial=completed[0]['evidence']['initial_inventory']
    for r in completed:np.testing.assert_allclose(list(r['evidence']['initial_inventory'].values()),list(initial.values()),rtol=1e-14,atol=1e-25)
    publish_studies(completed,outdir,'mechanism')
    effects=[];feedback_rows=[];traces=pd.read_csv(outdir/'mechanism_trace.csv');base=next(r for r in completed if r['metrics']['experiment']=='m_full')
    baseline=base['metrics'];bt=traces[traces.experiment=='m_full'].sort_values('time_s')
    for result in completed:
        row=result['metrics'];name=row['experiment'];ct=traces[traces.experiment==name].sort_values('time_s')
        if name=='m_full':continue
        reference='m_no_feedback' if name in ('m_no_feedback_inert','m_no_feedback_interior_no_hematite') else 'm_full'
        if name=='m_surface_only_gold':reference='m_inert_surface'
        baseline=next(r['metrics'] for r in completed if r['metrics']['experiment']==reference)
        bt=traces[traces.experiment==reference].sort_values('time_s')
        intervention=row['intervention'];definition_domain='surface' if intervention.startswith('surface') else 'interior' if intervention.startswith('interior') else 'bulk' if intervention.startswith('bulk') else 'control'
        for domain in ('surface','interior','bulk'):
            for phase in STOICH:
                key=f'{domain}_{phase}_mol';difference=row[key]-baseline[key]
                inactive=result['signature']['config'].get(domain+'_inactive_phases',[])
                all_off=(domain=='surface' and result['signature']['controls'].get('surface_reaction') is False) or (domain=='interior' and result['signature']['controls'].get('internal_reaction') is False)
                definition=phase in inactive or all_off
                effects.append({'experiment':name,'reference':reference,'outcome':key,'intervention_value':row[key],'reference_value':baseline[key],
                    'difference':difference,'unit':'mol','interpretation':'definition_frozen_stock' if definition else 'within_intervened_domain' if domain==definition_domain else 'cross_domain_response',
                    'inactive_phase_inventory_preserved':True})
        for element in ('Cu','Fe','S','Au'):
            for interface in ('bulk_to_surface','surface_to_interior'):
                key=f'cumulative_{interface}_{element}_mol'
                effects.append({'experiment':name,'reference':reference,'outcome':key,'intervention_value':ct[key].iloc[-1],'reference_value':bt[key].iloc[-1],
                    'difference':ct[key].iloc[-1]-bt[key].iloc[-1],'unit':'mol','interpretation':'conserved_interface_response'})
            feedback=not name.startswith('m_no_feedback')
            x=surface_equilibrium_input(ct,element,feedback).to_numpy()-surface_equilibrium_input(bt,element,not reference.startswith('m_no_feedback')).to_numpy()
            np.testing.assert_array_equal(ct.time_s.to_numpy(),bt.time_s.to_numpy())
            for i in range(1,len(ct)):
                feedback_rows.append({'experiment':name,'reference':reference,'element':element,
                    'previous_accepted_time_s':ct.time_s.iloc[i-1],'next_interval_end_time_s':ct.time_s.iloc[i],
                    'delta_next_surface_input_mol':x[i],
                    'delta_previous_interior_exchange_mol':ct[f'surface_to_interior_{element}_mol'].iloc[i-1]-bt[f'surface_to_interior_{element}_mol'].iloc[i-1],
                    'delta_next_surface_aqueous_reaction_mol':ct[f'surface_aqueous_reaction_{element}_mol'].iloc[i]-bt[f'surface_aqueous_reaction_{element}_mol'].iloc[i],
                    'delta_next_surface_pH':ct.surface_post_equilibrium_pH.iloc[i]-bt.surface_post_equilibrium_pH.iloc[i]})
            effects.append({'experiment':name,'reference':reference,'outcome':f'next_surface_input_{element}_peak_absolute_difference_mol',
                'difference':float(np.max(abs(x[1:]))),'unit':'mol','interpretation':'next_equilibrium_response; matched accepted physical times'})
    pd.DataFrame(effects).to_csv(outdir/'mechanism_effects.csv',index=False)
    pd.DataFrame(feedback_rows).to_csv(outdir/'mechanism_feedback_trace.csv',index=False)
    access=[]
    for result in completed:
        cfg=result['signature']['config'];checkpoint=result['evidence']['checkpoint']
        for domain,capacity in [('surface',checkpoint['surface_capacity_kg']),('interior',sum(checkpoint['capacity_kg']))]:
            inactive=cfg.get(domain+'_inactive_phases',[])
            all_off=result['signature']['controls'].get('surface_reaction' if domain=='surface' else 'internal_reaction') is False
            for p in STOICH:
                stock=cfg['hematite_mol_per_kg_initial_water']*capacity if p=='Hematite' else 0.
                frozen=p in inactive or all_off;final=result['metrics'][f'{domain}_{p}_mol']
                if frozen:np.testing.assert_allclose(final,stock,rtol=1e-14,atol=1e-25)
                access.append({'experiment':result['metrics']['experiment'],'domain':domain,'phase':p,
                    'reaction_allowed':not frozen,'initial_stock_mol':stock,'final_stock_mol':final,
                    'zero_when_disabled_is_not_independent_mechanism':frozen})
    pd.DataFrame(access).to_csv(outdir/'mechanism_access.csv',index=False)
    specs=[]
    for result in completed:specs.extend(validation_speciation(result,database,dll))
    pd.DataFrame(specs).to_csv(outdir/'mechanism_speciation.csv',index=False)
    source_partition(outdir,prefix='mechanism')
    (outdir/'mechanism_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return completed


def publish_studies(completed,outdir,prefix):
    completed.sort(key=lambda r:r['metrics']['experiment'])
    for result in completed:
        cfg=result['signature']['config']
        result['metrics']['time_schedule']='replayed_accepted_halfsteps' if cfg.get('replay_accepted_case') else 'embedded' if cfg.get('adaptive') else 'graded' if cfg.get('time_growth_fraction') else 'fixed'
        cp=result['evidence']['checkpoint'];states=[(cp['bulk'],cp['bulk_capacity_kg']),
            (cp['surface'],cp['surface_capacity_kg']),*zip(cp['cells'],cp['capacity_kg'])]
        for k,e in enumerate(CHANNELS):
            result['metrics'][f'external_ledger_{e}_{CHANNEL_UNITS[e]}']=cp['export'][k]
            if e not in (*ELEMENTS,'H','O'):continue
            total=cp['export'][k]+sum(w*(s['amounts'][k]+sum(n*STOICH[p].get(e,0)
                for p,n in phase_amounts(s['raw']).items())) for s,w in states)
            initial=cp['initial_inventory_mol'][e];residual=(total-initial)/max(abs(initial),1e-25)
            if not np.isfinite(residual) or abs(residual)>1e-7:raise ValueError(f'serialized inventory failed: {prefix}/{e}')
            result['metrics'][f'saved_state_relative_residual_{e}']=residual
    for suffix,key in [('metrics','metrics'),('profiles','profiles'),('sources','ledger')]:
        rows=[r[key] for r in completed] if key=='metrics' else [
            {'experiment':r['metrics']['experiment'],**v} for r in completed for v in r[key]]
        pd.DataFrame(rows).to_csv(outdir/f'{prefix}_{suffix}.csv',index=False)
    for suffix,key in [('trace','trace'),('snapshots','snapshots')]:
        pd.DataFrame([v for r in completed for v in r['evidence'][key]]).to_csv(outdir/f'{prefix}_{suffix}.csv',index=False)
    (outdir/f'{prefix}_execution.json').write_text(json.dumps([
        {'experiment':r['metrics']['experiment'],'signature':r['signature'],'elapsed_s':r['metrics']['elapsed_s']} for r in completed],indent=2),encoding='utf-8')
    restart_name={'mechanism':'m_full'}.get(prefix)
    selected=next((r for r in completed if r['metrics']['experiment']==restart_name),None)
    if prefix=='numerical':
        candidates=[r for r in completed if r['metrics']['experiment'].startswith('n_full_local_')]
        selected=min(candidates,key=lambda r:(r['signature']['config']['time_growth_fraction'],-r['metrics']['n_shells'])) if candidates else None
    if selected:
        (outdir/f'{prefix}_restart.json').write_text(json.dumps({'experiment':selected['metrics']['experiment'],
            'signature':selected['signature'],'checkpoint':selected['evidence']['checkpoint']},indent=2),encoding='utf-8')


def region_inventories(profiles,radius,**labels):
    rows=[]
    for name,lo,hi in [('core_half_radius',0,radius/2),('outer_10_um',radius-1e-5,radius),('whole_interior',0,radius)]:
        for e in ('Cu','Fe','S','Au'):
            a=b=0.
            for p in profiles:
                inner,outer=p['inner_radius_m'],p['outer_radius_m']
                fraction=max(0,min(outer,hi)**3-max(inner,lo)**3)/(outer**3-inner**3)
                a+=fraction*p[f'aq_{e}_mol'];b+=fraction*p[f'solid_{e}_mol']
            rows.append({**labels,'region':name,'element':e,'aqueous_mol':a,'solid_mol':b,'total_mol':a+b})
    return rows


def embedded_interval_probe(model,dt):
    """Observe splitting error, then restore the exact accepted coarse state.

    This is a diagnostic, not a time controller or an additional accepted
    reaction interval. Fine-trial fluxes never enter the accepted ledger.
    """
    import copy
    before=model.snapshot();report=copy.deepcopy(model.step(dt));accepted=model.snapshot()
    checkpoint=model.checkpoint();coarse=spatial_inventory(model)
    domains=[(np.array(s.amounts)*w,dict(s.diagnostics),phase_amounts(s.raw),w)
        for s,w in [(model.bulk,model.bulk_capacity),(model.surface,model.surface_capacity)]]
    row={'time_s':model.time_s,'dt_s':dt,'status':'OBSERVED'};scores=[]
    try:
        model.restore(before);model.step(dt/2);model.step(dt/2);fine=spatial_inventory(model)
        for name,key,tolerance in [*[(e,f'total_{e}_mol',.02) for e in ('Cu','Fe','S','Au')],
                *[(p,f'phase_{p}_mol',.05) for p in STOICH]]:
            a=np.array([r[key] for r in coarse]);b=np.array([r[key] for r in fine])
            error=float(sum(abs(a-b)));scale=float(sum(abs(b)))
            row['interior_'+name+'_relative_difference']=error/max(scale,1e-18)
            scores.append((error/(1e-18+tolerance*scale),'interior_'+name))
        for domain,(a,diagnostics,phases,w),state in zip(('bulk','surface'),domains,(model.bulk,model.surface)):
            for e in ('Cu','Fe','S','Au'):
                k=CHANNELS.index(e);b=state.amounts[k]*w;error=abs(a[k]-b)
                row[domain+'_aqueous_'+e+'_relative_difference']=error/max(abs(b),1e-18)
                scores.append((error/(1e-18+.02*abs(b)),domain+'_aqueous_'+e))
            for key in ('pH','pe'):
                error=abs(state.diagnostics[key]-diagnostics[key]);row[domain+'_'+key+'_absolute_difference']=error
                scores.append((error/.001,domain+'_chemical_pass_'+key))
            b=phase_amounts(state.raw).get('Au(element)',0)*w;a_gold=phases.get('Au(element)',0)*w
            row[domain+'_native_Au_relative_difference']=abs(a_gold-b)/max(abs(b),1e-18)
            scores.append((abs(a_gold-b)/(1e-18+.05*abs(b)),domain+'_native_Au'))
        row['max_scaled_local_difference'],row['dominant_local_component']=max(scores)
        row['within_local_independence_scales']=row['max_scaled_local_difference']<=1
    except Exception as exc:
        row.update(status='FINE_TRIAL_FAILED_COARSE_PATH_RETAINED',error=str(exc),within_local_independence_scales=False)
    finally:model.restore(accepted)
    if model.checkpoint()!=checkpoint:raise ValueError('embedded observation changed the accepted coarse checkpoint')
    row['coarse_checkpoint_restored']=True
    return report,row


def explore_stages(config,original,database,dll,outdir):
    """Original eight recipes/timing, explicitly synthetic finite-CSTR feeding.

    Same accepted state and unique mineral ownership across all89 supply slots.
    Geometric time stepping is exploratory, not an error estimator.
    """
    from phreeqpyne.interpolation import build_stage_boundary_fluids
    from .linked import CHANNEL_UNITS
    protocol=json.loads((ROOT/'cases/cfas/exploration.json').read_text(encoding='utf-8'))
    cfg={**config,**protocol['config'],'n_shells':original['n_cells']}
    chem=SavedStateChemistry(database,dll);model=LinkedEquilibriumModel(chem,cfg,original)
    fluids=build_stage_boundary_fluids(original['n_stages'],original['boundary_base'],original['boundary_interpolation'])
    interval=original['transport_params']['time_step'];time_limit=0.;maxdrift=0.
    trace=[];feeds=[];stages=[];profiles=[];regions=[];inheritance=[];speciation=[];observation_preserved=[];probes=[]
    initial=spatial_inventory(model)
    cumulative_inner=np.zeros(len(CHANNELS));cumulative_outer=cumulative_inner.copy()
    transport=np.zeros((cfg['n_shells'],len(CHANNELS)))
    try:
        for stage,(recipe,shifts) in enumerate(zip(fluids,original['stage_shifts']),1):
            start=model.time_s
            for shift in range(shifts):
                # Keep all accepted surface/interior/solid states. New recipe
                # only supplies a measured-in-the-model fluid packet to bulk.
                old_domains=json.dumps([vars(model.surface),*[vars(c) for c in model.cells]],sort_keys=True)
                if model.time_s>0:
                    fluid=dict(recipe);fluid['pressure']=cfg['pressure_atm']
                    donor=chem.initialize(fluid,0,False,domain='feed')
                    before=np.array(model.bulk.amounts);fraction=protocol['bulk_reference_replacement_fraction_per_shift']
                    incoming=fraction*model.bulk_capacity*np.array(donor.amounts)
                    outgoing=fraction*model.bulk_capacity*before
                    delta=incoming-outgoing;model.bulk.amounts=(before+delta/model.bulk_capacity).tolist()
                    model.export-=delta
                    model.bulk=chem.react(model.bulk)
                    for k,e in enumerate(CHANNELS):
                        feeds.append({'stage':stage,'shift':shift+1,'time_s':model.time_s,'channel':e,
                            'unit':CHANNEL_UNITS[e],'incoming':incoming[k],'outgoing':outgoing[k],'net_input':delta[k]})
                preserved=old_domains==json.dumps([vars(model.surface),*[vars(c) for c in model.cells]],sort_keys=True)
                if not preserved:raise ValueError('supply event reset particle states')
                inheritance.append({'stage':stage,'shift':shift+1,'time_s':model.time_s,'particle_saved_state_unchanged_by_feed':preserved})
                time_limit+=interval;dt=protocol['initial_dt_after_supply_s']
                while model.time_s<time_limit-1e-8:
                    actual=min(dt,time_limit-model.time_s)
                    if protocol.get('embedded_step_probe',False):
                        report,probe=embedded_interval_probe(model,actual);probes.append({'stage':stage,'shift':shift+1,**probe})
                    else:report=model.step(actual)
                    maxdrift=max(maxdrift,max(map(abs,report['relative_drift'].values())))
                    transport+=np.asarray(report['cell_net_transport_mol'])
                    cumulative_inner+=report['surface_to_interior_mol'];cumulative_outer+=report['bulk_to_surface_mol']
                    row={'stage':stage,'shift':shift+1,'time_s':model.time_s,'dt_s':actual,
                        'surface_pH':model.surface.diagnostics['pH'],'surface_pe':model.surface.diagnostics['pe']}
                    for e in ('Cu','Fe','S','Au'):
                        k=CHANNELS.index(e);row[f'cumulative_bulk_to_surface_{e}_mol']=cumulative_outer[k]
                        row[f'cumulative_surface_to_interior_{e}_mol']=cumulative_inner[k]
                    for p,n in phase_amounts(model.surface.raw).items():row[f'surface_{p}_mol']=n*model.surface_capacity
                    trace.append(row);dt=min(interval,dt*protocol['dt_growth'])
            row,radial=metrics(model,f'stage_{stage}',maxdrift);row.update(stage=stage,start_time_s=start,shifts=shifts)
            stages.append(row);profiles.extend({'stage':stage,'time_s':model.time_s,**r} for r in radial)
            regions+=region_inventories(radial,cfg['radius_m'],stage=stage,time_s=model.time_s)
            saved=model.checkpoint()
            speciation.extend({'stage':stage,**r} for r in validation_speciation(
                {'metrics':row,'evidence':{'checkpoint':saved}},database,dll,include_all_cells=True))
            observation_preserved.append(saved==model.checkpoint())
            if not observation_preserved[-1]:raise ValueError('observations modified the accepted particle state')
            # Keep the current single restart, not eight duplicate DUMPs.
            (outdir/'restart.json').write_text(json.dumps({'config':cfg,'checkpoint':model.checkpoint()},indent=2),encoding='utf-8')
            print(f'exploratory stage{stage}/8 accepted t={model.time_s:g}s; drift={maxdrift:.3g}',flush=True)
        pd.DataFrame(stages).to_csv(outdir/'stages.csv',index=False)
        stage_phase_changes(outdir)
        pd.DataFrame(profiles).to_csv(outdir/'profiles.csv',index=False)
        pd.DataFrame(regions).to_csv(outdir/'regions.csv',index=False)
        pd.DataFrame(trace).to_csv(outdir/'trace.csv',index=False)
        pd.DataFrame(feeds).to_csv(outdir/'feed_ledger.csv',index=False)
        pd.DataFrame(inheritance).to_csv(outdir/'inheritance.csv',index=False)
        pd.DataFrame(speciation).to_csv(outdir/'speciation.csv',index=False)
        if probes:pd.DataFrame(probes).to_csv(outdir/'time_diagnostic.csv',index=False)
        au_diagnostics=stage_au_regions(outdir)
        pd.DataFrame(region_inventories(initial,cfg['radius_m'],stage=0,time_s=0)).to_csv(outdir/'initial_regions.csv',index=False)
        protocol.update(source_sha256=hashlib.sha256((ROOT/config['source']).read_bytes()).hexdigest(),
            original_time_step_s=interval,stage_shifts=original['stage_shifts'],stage_recipes=fluids,
            effective_stage_recipes=[{**f,'pressure':cfg['pressure_atm']} for f in fluids],
            recipe_scope='Pre-speciation recipes. Each fresh feed is prepared with the existing initial Cl charge adjustment; actual incoming Cl/H/O/charge/water are recorded in feed_ledger.csv. No bulk/surface/pore charge reset.',
            initial_gradient='Original optional TRANSPORT gradient is not applied; uniform saved-state particle baseline retained.')
        (outdir/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        feed_total={e:sum(r['net_input'] for r in feeds if r['channel']==e) for e in CHANNELS}
        feed_residual={e:float(model.export[k]+feed_total[e]) for k,e in enumerate(CHANNELS)}
        if max(map(abs,feed_residual.values()))>1e-18:raise ValueError('external ledger does not match incoming/outgoing feed')
        (outdir/'verification.json').write_text(json.dumps({'status':'EXPLORATORY_NOT_CALIBRATED_NOT_CONVERGENCE_VALIDATED',
            'stages_completed':len(stages),'time_s':model.time_s,'max_relative_drift':maxdrift,
            'all_particle_inheritance_checks':all(r['particle_saved_state_unchanged_by_feed'] for r in inheritance),
            'feed_events':len(inheritance)-1,'physical_times_preserved':True,
            'endpoint_speciation_rows':len(speciation),'observation_state_preserved':all(observation_preserved),
            'embedded_step_diagnostic':{'probes':len(probes),
                'all_coarse_checkpoints_restored':all(p['coarse_checkpoint_restored'] for p in probes),
                'fine_trial_failures':sum(p['status']!='OBSERVED' for p in probes),
                'steps_exceeding_local_independence_scales':sum(not p['within_local_independence_scales'] for p in probes),
                'max_scaled_local_difference':max([p.get('max_scaled_local_difference',0.) for p in probes],default=0.),
                'scope':'Whole versus two-half intervals; coarse path retained exactly. Local2% elements/5% phases plus1e-18mol and0.001pH/pe scales do not certify global accuracy. Fine-trial fluxes discarded.'},
            'au_diagnostics':au_diagnostics,
            'external_ledger_plus_net_feed_residual':feed_residual,
            'source_pressure_atm':original['boundary_base']['pressure'],
            'effective_pressure_atm':cfg['pressure_atm'],'phase_changes_file':'phase_changes.csv',
            'limitations':['Synthetic25% bulk replacement per historical shift, not original constant boundary or measured flow.',
                'Geometric time step growth is not an accuracy-controlled solution.','40 atm is conditional; no mixture gas/liquid EOS.',
                'High-temperature polymorph and aqueous-activity limits remain.']},indent=2),encoding='utf-8')
    finally:model.close();chem.close()


def stage_phase_changes(outdir):
    """Rebuild stage-to-stage changes from saved, actually computed inventories."""
    stages=pd.read_csv(outdir/'stages.csv').sort_values('stage')
    rows=[]
    for i in range(1,len(stages)):
        a,b=stages.iloc[i-1],stages.iloc[i]
        for domain in ('surface','interior','bulk'):
            for phase in STOICH:
                key=f'{domain}_{phase}_mol'
                rows.append({'from_stage':int(a.stage),'to_stage':int(b.stage),
                    'start_time_s':a.end_time_s,'end_time_s':b.end_time_s,'domain':domain,
                    'phase':phase,'initial_mol':a[key],'final_mol':b[key],
                    'change_mol':b[key]-a[key]})
    pd.DataFrame(rows).to_csv(outdir/'phase_changes.csv',index=False)


def stage_au_regions(outdir):
    """Species inventories in fixed physical regions, never a mixed equilibrium."""
    from .linked import AU_SPECIES
    frame=pd.read_csv(outdir/'speciation.csv');rows=[]
    for stage,q in frame[frame.domain.str.startswith('cell_')].groupby('stage'):
        q=q.reset_index(drop=True);radius=q.outer_radius_m.max()
        for region,lo,hi in [('core_half_radius',0,radius/2),('outer_10_um',radius-1e-5,radius),('whole_interior',0,radius)]:
            f=np.maximum(0,np.minimum(q.outer_radius_m,hi)**3-np.maximum(q.inner_radius_m,lo)**3)/(q.outer_radius_m**3-q.inner_radius_m**3)
            water=q.water_kg*f;total_water=water.sum();active=q[f>0]
            hs=sum(q['m_'+s] for s in ('AuHS','Au(HS)2-'));cl=sum(q['m_'+s] for s in ('AuCl','AuCl2-','AuCl3-2','AuCl4-'))
            oh=q['m_AuOH']+q['m_Au(OH)2-'];gold=active[active.solid_Au_mol>1e-25]
            rows.append({'stage':stage,'time_s':q.time_s.iloc[0],'region':region,'inner_radius_m':lo,'outer_radius_m':hi,
                'water_kg':total_water,'aqueous_Au_mol':sum(q.aq_Au_mol*f),'solid_Au_mol':sum(q.solid_Au_mol*f),
                'Au_HS_mol':sum(hs*water),'Au_Cl_mol':sum(cl*water),'Au_OH_mol':sum(oh*water),
                'mean_Au_HS_mol_kgw':sum(hs*water)/total_water,'mean_Au_Cl_mol_kgw':sum(cl*water)/total_water,
                'mean_S_minus2_mol_kgw':sum(q.S_minus2_mol_kgw*water)/total_water,
                'HS_activity_min':10**active.log_activity_HS.min(),'HS_activity_max':10**active.log_activity_HS.max(),
                'pH_min':active.pH.min(),'pH_max':active.pH.max(),'pe_min':active.pe.min(),'pe_max':active.pe.max(),
                'SI_with_native_Au_min':gold['SI_Au(element)'].min(),'SI_with_native_Au_max':gold['SI_Au(element)'].max(),
                'aqueous_species_sum_residual_mol':sum(sum(q['m_'+s] for s in AU_SPECIES)*water)-sum(q.aq_Au_mol*f),
                'definition':'FV overlap; water-weighted species means, local activity/SI ranges, no re-equilibration of mixed regions.'})
    regions=pd.DataFrame(rows);regions.to_csv(outdir/'au_regions.csv',index=False)
    gold=frame[frame.domain.str.startswith('cell_')&(frame.solid_Au_mol>1e-25)&(frame['la_Au(HS)2-']>-90)]
    q2=gold['la_Au(HS)2-']-2*gold.log_activity_HS-gold.pe
    q1=gold.la_AuHS-gold.log_activity_HS-gold.pe
    result={'species_inventory_max_abs_residual_mol':float(regions.aqueous_species_sum_residual_mol.abs().max()),
        'saturation_identity':'Au +2HS- = Au(HS)2- + e-; logQ = loga(Au(HS)2-) -2loga(HS-) -pe.',
        'logQ2_range_on_cells_with_native_gold':[float(q2.min()),float(q2.max())] if len(gold) else None,
        'logQ1_range_on_cells_with_native_gold':[float(q1.min()),float(q1.max())] if len(gold) else None,
        'scope':'Chemical-equilibrium identity, not independent thermodynamic validation. Region net exchange is an FV stock difference, not an exactly resolved flux face.'}
    core=regions[regions.region=='core_half_radius'].set_index('stage')
    if 1 in core.index and 3 in core.index:
        a,b=core.loc[1],core.loc[3]
        result['core_stage1_to3']={'start_time_s':a.time_s,'end_time_s':b.time_s,
            'net_native_gold_to_aqueous_mol':a.solid_Au_mol-b.solid_Au_mol,
            'aqueous_gold_gain_mol':b.aqueous_Au_mol-a.aqueous_Au_mol,
            'net_total_gold_gain_mol':b.aqueous_Au_mol+b.solid_Au_mol-a.aqueous_Au_mol-a.solid_Au_mol}
    return result
