"""Controlled CFAS experiments using the existing saved-state/native model.

One current result set; no alternative solver or thermodynamic database.
Independent bubble-pressure screening is diagnostic, not a two-phase solver.
"""
from __future__ import annotations

import json
import math
import ctypes
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .linked import AU_SPECIES, CHANNELS, CHANNEL_UNITS, ELEMENTS, GASES, STOICH, ChemicalState, LinkedEquilibriumModel, SavedStateChemistry, phase_amounts

ROOT = Path(__file__).resolve().parents[3]

PARAMETER_DEFAULTS={"pressure_atm":27.0,"initial_pore_cu_factor":1.0,"initial_fe_factor":1.0,
    "initial_sulfur_factor":1.0,"initial_pe_offset":0.0,"excluded_phases":[]}


def experiment_jobs(config,protocol):
    jobs=[(f"grid_{n}_dt_{dt:g}",{"n_shells":n,"dt_s":dt})
          for n in protocol["joint_shell_counts"] for dt in protocol["joint_dt_s"]]
    jobs.append(("grid_24_dt_finest",{"n_shells":24,"dt_s":protocol["finest_dt_s"]}))
    for case in protocol["sensitivity_cases"]:
        changes={key:config[key]*factor for key,factor in case.get("scale",{}).items()}
        changes.update(case.get("set",{}));jobs.append((case["name"],changes))
    return jobs


def parameter_record(config):
    values={k:config[k] for k in ("radius_m","porosity","effective_diffusivity_m2_s","bulk_water_kg","surface_water_kg")}
    values.update({k:config.get(k,v) for k,v in PARAMETER_DEFAULTS.items()})
    values["excluded_phases"]=json.dumps(values["excluded_phases"])
    return values


VALIDATION_CONTROLS={
    "full":{},"inert_surface":{"surface_reaction":False},
    "inert_interior":{"internal_reaction":False},
    "no_feedback":{"interior_feedback":False},
    "no_feedback_inert":{"interior_feedback":False,"internal_reaction":False},
    "bulk_gold":{"bulk_gold":True},"bulk_minerals":{"bulk_minerals":True},
    "fixed_bulk":{"fixed_bulk":True}}


def validation_case(config, original, database, dll, job, workdir):
    """One resumable isolated calculation; caller promotes only current tables."""
    import hashlib
    import os
    workdir=Path(workdir)/job["name"];workdir.mkdir(parents=True,exist_ok=True)
    os.chdir(workdir)
    cfg={**config,**{k:v for k,v in job.items() if k not in ('name','variant')}}
    controls=VALIDATION_CONTROLS[job['variant']]
    signature={"config":cfg,"controls":controls,
        "schedule_version":2 if cfg.get('time_growth_fraction',0) else 1,
        "linked_sha256":hashlib.sha256((ROOT/'src/phreeqpyne/icdr/linked.py').read_bytes()).hexdigest(),
        "database_sha256":hashlib.sha256(Path(database).read_bytes()).hexdigest()}
    target=workdir/'result.json'
    if target.exists():
        cached=json.loads(target.read_text())
        # Observational columns may evolve without rerunning identical physics.
        # The numerical adapter hash and schedule version identify that physics;
        # bump the schedule version for any subsequent change to time stepping.
        prior={**cached['signature'],'schedule_version':cached['signature'].get('schedule_version',1)}
        if {k:v for k,v in prior.items() if k!='advance_sha256'} == {k:v for k,v in signature.items() if k!='advance_sha256'}:
            print(f"resume validated job {job['name']}",flush=True)
            return str(target)
    evidence={}
    row,profiles,ledger=advance(cfg,original,database,dll,job['name'],controls=controls,evidence=evidence)
    row['variant']=job['variant']
    target.write_text(json.dumps({'signature':signature,'metrics':row,'profiles':profiles,
        'ledger':ledger,'evidence':evidence}),encoding='utf-8')
    return str(target)


def validation_suite(config,original,database,dll,outdir,protocol,workers=2):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs=[]
    for job in protocol['jobs']:
        jobs.append({**{k:protocol[k] for k in ('pressure_atm','rim_mesh_power','end_time_s')},**job})
    workdir=ROOT/'auxiliary_outputs/cfas_validation_work'
    completed=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(validation_case,config,original,str(database),str(dll),j,workdir):j for j in jobs}
        for future in as_completed(pending):
            result=json.loads(Path(future.result()).read_text())
            cfg=result['signature']['config']
            times=[x['time_s'] for x in result['evidence']['trace']]
            sizes=np.diff([0.,*times])
            result['metrics'].update(time_schedule='graded' if cfg.get('time_growth_fraction',0) else 'fixed',
                time_growth_fraction=cfg.get('time_growth_fraction',0.),time_offset_s=cfg.get('time_offset_s',0.),
                dt_s_definition='maximum for graded, fixed interval otherwise',
                accepted_steps=len(sizes),min_dt_s=float(sizes.min()),max_dt_s=float(sizes.max()))
            checkpoint=result['evidence']['checkpoint']
            states=[(checkpoint['bulk'],checkpoint['bulk_capacity_kg']),
                (checkpoint['surface'],checkpoint['surface_capacity_kg']),
                *zip(checkpoint['cells'],checkpoint['capacity_kg'])]
            for k,e in enumerate(CHANNELS):
                result['metrics'][f'external_ledger_{e}_{CHANNEL_UNITS[e]}']=checkpoint['export'][k]
                if e not in (*ELEMENTS,'H','O'):continue
                total=checkpoint['export'][k]+sum(w*(s['amounts'][k]+sum(
                    n*STOICH[p].get(e,0) for p,n in phase_amounts(s['raw']).items())) for s,w in states)
                initial=checkpoint['initial_inventory_mol'][e]
                residual=(total-initial)/max(abs(initial),1e-25)
                if not np.isfinite(residual) or abs(residual)>1e-7:
                    raise ValueError(f'serialized {e} inventory/ledger failed for {result["metrics"]["experiment"]}')
                result['metrics'][f'final_inventory_with_external_ledger_{e}_mol']=total
                result['metrics'][f'saved_state_relative_residual_{e}']=residual
            completed.append(result)
    # Per-case JSON preserves progress. Publish each consolidated table once,
    # avoiding repeated truncation of a growing result file.
    for name,key in [('metrics','metrics'),('profiles','profiles'),('sources','ledger')]:
        rows=[r[key] for r in completed] if key=='metrics' else [
            {'experiment':r['metrics']['experiment'],**v} for r in completed for v in r[key]]
        order={'metrics':['experiment'],'profiles':['experiment','cell'],
               'ledger':['experiment','element','cell']}[key]
        pd.DataFrame(rows).sort_values(order,kind='stable').to_csv(outdir/f'validation_{name}.csv',index=False)
    for name,key in [('trace','trace'),('phase_state','phase_screen')]:
        order=['experiment','time_s'] if name=='trace' else ['experiment','domain']
        pd.DataFrame([v for r in completed for v in r['evidence'][key]]).sort_values(order,kind='stable').to_csv(outdir/f'validation_{name}.csv',index=False)
    reference_initial=None
    for r in completed:
        cfg=r['signature']['config']
        if (cfg.get('initial_pore_cu_factor',1)!=1 or cfg.get('initial_fe_factor',1)!=1
                or cfg['pressure_atm']!=protocol['pressure_atm']):continue
        inv=r['evidence']['initial_inventory']
        if reference_initial is None:reference_initial=inv
        np.testing.assert_allclose([inv[k] for k in reference_initial],list(reference_initial.values()),rtol=1e-14,atol=1e-30)
    full_results=[r for r in completed if r['metrics']['variant']=='full' and r['metrics']['experiment'].startswith('full_')]
    finest=next((r for r in completed if r['metrics']['experiment']==protocol.get('display_case')),
        min(full_results or completed,key=lambda r:(r['metrics']['dt_s'],-r['metrics']['n_shells'])))
    (outdir/'validation_restart.json').write_text(json.dumps({'experiment':finest['metrics']['experiment'],
        'signature':finest['signature'],'checkpoint':finest['evidence']['checkpoint']},indent=2),encoding='utf-8')
    verify_validation_restart(outdir/'validation_restart.json',original,database,dll,outdir)
    (outdir/'validation_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (outdir/'validation_execution.json').write_text(json.dumps([
        {'experiment':r['metrics']['experiment'],'status':'CALCULATED',
         'elapsed_s':r['metrics']['elapsed_s'],
         'signature':{k:v for k,v in r['signature'].items() if k!='advance_sha256'},
         'initial_inventory':r['evidence']['initial_inventory']} for r in completed],indent=2),encoding='utf-8')
    snapshots=[v for r in completed for v in r['evidence']['snapshots']]
    if snapshots:pd.DataFrame(snapshots).to_csv(outdir/'validation_snapshots.csv',index=False)
    speciation=[]
    for result in completed:
        speciation.extend(validation_speciation(result,database,dll))
    pd.DataFrame(speciation).to_csv(outdir/'validation_speciation.csv',index=False)
    analyze_validation(outdir,protocol)
    source_partition(outdir)
    water_eos_check(database,dll,outdir)
    vessel_reference(outdir)
    solid_reference_check(database,dll,outdir)
    return completed


def verify_validation_restart(path,original,database,dll,outdir):
    """Restore the selected computed state and check one subsequent interval.

    The continuation is a recovery check, excluded from the 20-s experiment.
    Continuous-versus-restarted bitwise evolution is tested separately.
    """
    import hashlib
    saved=json.loads(Path(path).read_text())
    chem=SavedStateChemistry(database,dll)
    model=LinkedEquilibriumModel(chem,saved['signature']['config'],original,**saved['signature']['controls'])
    try:
        model.restore_checkpoint(saved['checkpoint'])
        identical=model.checkpoint()==saved['checkpoint']
        before=model.time_s;report=model.step(saved['signature']['config']['dt_s'])
        result={'experiment':saved['experiment'],'accepted_state_restored_exactly':identical,
            'checkpoint_sha256':hashlib.sha256(json.dumps(saved['checkpoint'],sort_keys=True).encode()).hexdigest(),
            'restored_time_s':before,'continuation_time_s':model.time_s,
            'relative_drift_after_continuation':report['relative_drift'],
            'scope':'One restored continuation, not a continuous-versus-restarted trajectory equivalence test; excluded from experiment figures and inventories'}
        (outdir/'validation_restart_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        if not identical:raise ValueError('selected computed accepted state did not restore exactly')
    finally:model.close();chem.close()
    return result


def solid_reference_check(database,dll,outdir):
    """Solid-only reaction audit; source disagreement is not a fitted correction.

    Balanced combination eliminates every aqueous component and its activity.
    Compare only tabulated temperatures; do not interpolate stable polymorphs.
    """
    import re
    reference=json.loads((ROOT/'cases/cfas/solid_reference.json').read_text())
    signs=reference['reaction']['dissolution_logk_combination']
    phases=reference['phases'];text=Path(database).read_text(encoding='utf-8-sig',errors='replace')
    for element in ('Cu','Fe','S'):
        if sum(n*STOICH[p].get(element,0) for p,n in signs.items())!=0:
            raise ValueError('unbalanced solid reference reaction')
    coefficients={}
    for p in signs:
        block=text.split('\n'+p+'\n',1)[1].split('\n\n',1)[0]
        coefficients[p]=list(map(float,re.search(r'-analytic\s+([^\r\n]+)',block).group(1).split()))
        if len(coefficients[p])!=5:raise ValueError('solid reference expects original five-coefficient export')
    temperatures=[v['temperature_k'] for v in next(iter(phases.values()))['values']]
    nodes=list(map(float,re.search(r'-temperatures\s+((?:[+\-0-9.eE]+\s+)+)',text).group(1).split()))
    supported=[t for t in temperatures if min(nodes)<=t-273.15<=max(nodes)]
    pressure_atm=reference['source']['pressure_bar']/1.01325
    script='DELETE\n -all\nEND\nSELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n -headings T_K '+ ' '.join(f'logK_{i}' for i in range(len(signs)))
    script+='\n -start\n10 PUNCH TK, '+', '.join(f'LK_PHASE("{p}")' for p in signs)+'\n -end\n'
    for t in supported:
        script+=f'SOLUTION 1\n temp {t-273.15:.12g}\n pressure {pressure_atm:.16g}\nEND\n'
    chem=SavedStateChemistry(database,dll)
    try:
        chem.engine.run_string(script)
        table=chem.engine.get_selected_output_array()
        observed={round(float(r[0]),6):[float(x) for x in r[1:]] for r in table[1:]}
    finally:chem.close()
    rows=[];rln10=8.31446261815324*math.log(10)
    rounding=reference['source']['gibbs_table_rounding_half_unit_kj_mol']*sum(abs(n) for n in signs.values())
    for i,t in enumerate(temperatures):
        logk=cp=0. if t in supported else float('nan')
        for p,n in signs.items() if t in supported else ():
            a,b,c,d,e=coefficients[p]
            analytic=a+b*t+c/t+d*math.log10(t)+e/t**2
            actual=observed[round(t,6)][list(signs).index(p)]
            if abs(analytic-actual)>1e-9:raise ValueError('analytic formula differs from PHREEQC LK_PHASE')
            logk+=n*actual
            cp+=n*rln10*(2*b*t+d/math.log(10)+2*e/t**2)
        gref=-sum(n*phases[p]['values'][i]['formation_gibbs_kj_mol'] for p,n in signs.items())
        cpref=-sum(n*phases[p]['values'][i]['heat_capacity_j_mol_k'] for p,n in signs.items())
        gdb=-rln10*t*logk/1000
        rows.append({'temperature_k':t,'temperature_c':t-273.15,'pressure_bar':reference['source']['pressure_bar'],
            'status':'CALCULATED' if t in supported else 'UNEXECUTED_OUTSIDE_LLNL_TEMPERATURE_NODES',
            'reaction':reference['reaction']['description'],'database_reaction_log10K':logk,
            'reference_reaction_log10K':-gref*1000/(rln10*t),
            'database_reaction_gibbs_kj_mol':gdb,'reference_reaction_gibbs_kj_mol':gref,
            'database_minus_reference_gibbs_kj_mol':gdb-gref,
            'reference_table_rounding_bound_kj_mol':rounding,
            'database_reaction_cp_j_mol_k':cp,'reference_reaction_cp_j_mol_k':cpref,
            'scope':'Different thermodynamic source selections; no replacement, interpolation or validation of aqueous activities'})
    baseline=next(r['database_minus_reference_gibbs_kj_mol'] for r in rows if r['temperature_k']==298.15)
    for row in rows:
        row['temperature_increment_of_gibbs_discrepancy_kj_mol']=row['database_minus_reference_gibbs_kj_mol']-baseline
    pd.DataFrame(rows).to_csv(outdir/'validation_thermodynamics.csv',index=False)
    return rows


def validation_speciation(result,database,dll,*,include_all_cells=False):
    checkpoint=result['evidence']['checkpoint'];chem=SavedStateChemistry(database,dll)
    # Audit competitors for the original phosphate-bearing fluid without
    # silently changing which solids the coupled model can access.
    text=Path(database).read_text(encoding='utf-8-sig',errors='replace')
    extra=[p for p in ('Covellite','Strengite','Vivianite','Cu3(PO4)2','Cu3(PO4)2:3H2O','Pseudomalachite','Djurleite') if '\n'+p+'\n' in text]
    if extra:
        chem.output=chem.output.replace('\n -start',' '+' '.join(f'SI_extra_{i}' for i in range(len(extra)))+'\n -start')
        chem.output=chem.output.replace('\n -end',', '+', '.join(f'SI("{p}")' for p in extra)+'\n -end')
    if include_all_cells:
        chem.output=chem.output.replace('\n -start',' free_HS_mol_kgw log_activity_HS free_Cl_mol_kgw log_activity_Cl\n -start')
        chem.output=chem.output.replace('\n -end',', MOL("HS-"), LA("HS-"), MOL("Cl-"), LA("Cl-")\n -end')
    states=[('bulk',checkpoint['bulk'],checkpoint['bulk_capacity_kg']),
            ('surface',checkpoint['surface'],checkpoint['surface_capacity_kg']),
            ('core',checkpoint['cells'][0],checkpoint['capacity_kg'][0]),
            ('rim',checkpoint['cells'][-1],checkpoint['capacity_kg'][-1])]
    if include_all_cells:
        states=states[:2]+[(f'cell_{i}',cell,w) for i,(cell,w) in enumerate(zip(checkpoint['cells'],checkpoint['capacity_kg']))]
    rows=[]
    try:
        for domain,raw,w in states:
            state=ChemicalState(**raw);diag=chem.diagnose(state)
            row={'experiment':result['metrics']['experiment'],'domain':domain,'time_s':checkpoint['time_s'],
                'water_kg':state.amounts[-1]*w,'pH':diag['pH'],'pe':diag['pe'],
                'aq_Au_mol':state.amounts[CHANNELS.index('Au')]*w,'SI_Au(element)':diag['SI_Au(element)']}
            row.update({k:diag[k] for s in AU_SPECIES for k in ('m_'+s,'la_'+s)})
            if include_all_cells:
                row.update({k:diag[k] for k in ('free_HS_mol_kgw','log_activity_HS','free_Cl_mol_kgw','log_activity_Cl','water_activity','ionic_strength_mol_kgw')})
                row['S_minus2_mol_kgw']=diag['Sminus2_mol_per_kgw']
                if domain.startswith('cell_'):
                    i=int(domain[5:]);lo,hi=checkpoint['radial_faces_m'][i:i+2]
                    row.update(cell=i,inner_radius_m=lo,outer_radius_m=hi,
                        sample_radius_m=.75*(hi**4-lo**4)/(hi**3-lo**3))
            row['solid_Au_mol']=phase_amounts(state.raw).get('Au(element)',0)*w
            phases=phase_amounts(state.raw)
            row.update({f'SI_{p}':diag[f'SI_{p}'] for p in STOICH})
            row.update({f'phase_{p}_mol':phases.get(p,0)*w for p in STOICH})
            row.update({f'SI_unconfigured_{p}':diag[f'SI_extra_{i}'] for i,p in enumerate(extra)})
            rows.append(row)
        return rows
    finally:chem.close()


def profile_difference(a,b,key):
    """Exact L1 difference of two FV piecewise-constant inventory densities.

    Union of actual shell faces; no smoothing, selected sampling grid or phase
    labels. Integrates in spherical volume coordinate r**3 (common factor cancels).
    """
    edges=np.unique([r[k]**3 for rows in (a,b) for r in rows
                     for k in ('inner_radius_m','outer_radius_m')])
    def remap(rows):
        values=np.zeros(len(edges)-1)
        for r in rows:
            lo,hi=r['inner_radius_m']**3,r['outer_radius_m']**3
            values+=np.maximum(0,np.minimum(edges[1:],hi)-np.maximum(edges[:-1],lo))/(hi-lo)*r[key]
        return values
    x,y=remap(a),remap(b)
    return float(np.sum(abs(x-y))),float(np.sum(abs(y)))


def surface_equilibrium_input(trace,element,feedback):
    """Undo only the flux actually booked to the physical surface inventory.

    A cut-feedback interior flux belongs to the external intervention ledger;
    adding it back to the surface would manufacture a false feedback signal.
    """
    return (trace[f'surface_accepted_aqueous_{element}_mol']
        +(trace[f'surface_to_interior_{element}_mol'] if feedback else 0)
        -trace[f'surface_aqueous_reaction_{element}_mol'])


def analyze_validation(outdir,protocol):
    """Retain every failed comparison and compare paired effects with errors."""
    m=pd.read_csv(outdir/'validation_metrics.csv').set_index('experiment')
    p=pd.read_csv(outdir/'validation_profiles.csv')
    trace=pd.read_csv(outdir/'validation_trace.csv')
    final=trace.sort_values('time_s').groupby('experiment').tail(1).set_index('experiment')
    flux_columns=[k for k in final if k.startswith('cumulative_')]
    quantities=pd.concat([m,final.loc[m.index,flux_columns]],axis=1)
    for e in ('Cu','Fe','S','Au'):
        quantities[f'interior_total_{e}_mol']=m[f'interior_{e}_aq_mol']+m[f'interior_{e}_solid_mol']
    rows=[]
    abs_tol=protocol['absolute_inventory_tolerance_mol']
    def record(pair,quantity,error,scale,tolerance,unit='mol',absolute=abs_tol):
        relative=error/max(scale,abs_tol)
        rows.append({'comparison':pair,'quantity':quantity,'absolute_difference':error,
            'reference_scale':scale,'unit':unit,'relative_error':relative,
            'tolerance':tolerance,'absolute_tolerance':absolute,
            'passed':bool(error<=absolute+tolerance*scale)})
    for pair in protocol.get('comparisons',[]):
        a,b=pair['coarse'],pair['fine']
        if a not in m.index or b not in m.index:continue
        left=p[p.experiment==a].to_dict('records');right=p[p.experiment==b].to_dict('records')
        for e in ('Cu','Fe','S','Au'):
            error,scale=profile_difference(left,right,f'total_{e}_mol')
            record(pair['name'],f'interior_{e}_distribution_union_L1',error,scale,protocol['continuous_relative_tolerance'])
            # The preceding stage froze 24 fixed physical radial bins. Retain
            # that criterion alongside (never instead of) the stricter FV norm.
            x=conservative_profile(left,e,m.loc[b,'radius_m'],bins=24)
            y=conservative_profile(right,e,m.loc[b,'radius_m'],bins=24)
            record(pair['name'],f'interior_{e}_legacy_24_bin_L1',float(sum(abs(x-y))),float(sum(abs(y))),protocol['continuous_relative_tolerance'])
        for phase in STOICH:
            key=f'interior_{phase}_mol'
            record(pair['name'],key,abs(m.loc[b,key]-m.loc[a,key]),abs(m.loc[b,key]),protocol['phase_relative_tolerance'])
            error,scale=profile_difference(left,right,f'phase_{phase}_mol')
            record(pair['name'],f'phase_{phase}_distribution_union_L1',error,scale,protocol['phase_relative_tolerance'])
        for domain in ('surface','bulk'):
            for e in ('Cu','Fe','S','Au'):
                key=f'{domain}_{e}_aq_mol'
                record(pair['name'],key,abs(m.loc[b,key]-m.loc[a,key]),abs(m.loc[b,key]),protocol['continuous_relative_tolerance'])
            for field in ('pH','pe'):
                key=f'{domain}_{field}'
                record(pair['name'],key,abs(m.loc[b,key]-m.loc[a,key]),1.,0.,unit='dimensionless',absolute=protocol['pH_pe_absolute_tolerance'])
        for e in ('Cu','Fe','S','Au'):
            for interface in ('bulk_to_surface','surface_to_interior'):
                key=f'cumulative_{interface}_{e}_mol'
                record(pair['name'],key,abs(final.loc[b,key]-final.loc[a,key]),abs(final.loc[b,key]),protocol['continuous_relative_tolerance'])
    pd.DataFrame(rows).to_csv(outdir/'validation_reliability.csv',index=False)
    effects=[]
    for group in protocol.get('effect_comparisons',[]):
        full,control=group['full'],group['control']
        if any(v not in m.index for v in (full,control)):continue
        for key in ('surface_Au(element)_mol','surface_Chalcopyrite(alpha)_mol',
                    'interior_Chalcopyrite(alpha)_mol','surface_pH','surface_pe',
                    'bulk_pH','bulk_pe',*[f'bulk_{e}_aq_mol' for e in ('Cu','Fe','S','Au')],
                    *[f'interior_total_{e}_mol' for e in ('Cu','Fe','S','Au')],*flux_columns):
            signal=quantities.loc[control,key]-quantities.loc[full,key]
            for dim,pair in group.get('resolution_pairs',{}).items():
                fc,cc=pair
                if any(v not in m.index for v in pair):continue
                envelope=abs(quantities.loc[full,key]-quantities.loc[fc,key])+abs(quantities.loc[control,key]-quantities.loc[cc,key])
                paired_error=abs(signal-(quantities.loc[cc,key]-quantities.loc[fc,key]))
                effects.append({'intervention':group['name'],'resolution_axis':dim,'quantity':key,
                    'full_value':quantities.loc[full,key],'control_value':quantities.loc[control,key],
                    'effect':signal,'relative_effect':signal/max(abs(quantities.loc[full,key]),abs_tol),
                    'conservative_resolution_envelope':envelope,'paired_effect_resolution_change':paired_error,
                    'effect_exceeds_envelope':bool(abs(signal)>envelope),
                    'unit':'dimensionless' if key.endswith(('pH','pe')) else 'mol'})
    pd.DataFrame(effects).to_csv(outdir/'validation_feedback.csv',index=False)
    profile_effects=[]
    for group in protocol.get('effect_comparisons',[]):
        full,control=group['full'],group['control']
        for axis,(coarse_full,coarse_control) in group.get('resolution_pairs',{}).items():
            if any(name not in m.index for name in (full,control,coarse_full,coarse_control)):continue
            samples={name:p[p.experiment==name].to_dict('records') for name in (full,control,coarse_full,coarse_control)}
            for e in ('Cu','Fe','S','Au'):
                key=f'total_{e}_mol'
                signal,control_stock=profile_difference(samples[full],samples[control],key)
                full_error,_=profile_difference(samples[coarse_full],samples[full],key)
                control_error,_=profile_difference(samples[coarse_control],samples[control],key)
                envelope=full_error+control_error
                profile_effects.append({'intervention':group['name'],'resolution_axis':axis,'element':e,
                    'signal_L1_mol':signal,'control_inventory_mol':control_stock,
                    'full_resolution_difference_L1_mol':full_error,
                    'control_resolution_difference_L1_mol':control_error,
                    'conservative_envelope_L1_mol':envelope,
                    'signal_exceeds_envelope':bool(signal>envelope),
                    'signal_over_envelope':signal/envelope if envelope>0 else np.nan,
                    'signal_fraction_of_control_inventory':signal/max(control_stock,abs_tol)})
    pd.DataFrame(profile_effects).to_csv(outdir/'validation_profile_feedback.csv',index=False)
    chain=[]
    for pair in protocol.get('feedback_chain_pairs',[]):
        a=trace[trace.experiment==pair['full']].sort_values('time_s').reset_index(drop=True)
        b=trace[trace.experiment==pair['control']].sort_values('time_s').reset_index(drop=True)
        if not len(a) or not len(b):continue
        if not np.array_equal(a.time_s,b.time_s):raise ValueError('feedback chain requires matched physical times')
        for e in ('Cu','Fe','S','Au'):
            delta=lambda key:b[key].to_numpy()-a[key].to_numpy()
            accepted=delta(f'surface_accepted_aqueous_{e}_mol')
            exchange=delta(f'bulk_to_surface_{e}_mol')
            inner=delta(f'surface_to_interior_{e}_mol')
            reaction=delta(f'surface_aqueous_reaction_{e}_mol')
            a_feedback=m.loc[pair['full'],'variant'] not in ('no_feedback','no_feedback_inert')
            b_feedback=m.loc[pair['control'],'variant'] not in ('no_feedback','no_feedback_inert')
            before_eq=(surface_equilibrium_input(b,e,b_feedback)-surface_equilibrium_input(a,e,a_feedback)).to_numpy()
            for i in range(len(a)-1):
                predicted=accepted[i]+exchange[i+1]
                chain.append({'comparison':pair['name'],'element':e,'source_time_s':a.time_s.iloc[i],
                    'next_surface_equilibrium_time_s':a.time_s.iloc[i+1],
                    'delta_surface_to_interior_mol':inner[i],
                    'delta_surface_accepted_aqueous_mol':accepted[i],
                    'delta_next_bulk_to_surface_mol':exchange[i+1],
                    'delta_next_surface_equilibrium_input_mol':before_eq[i+1],
                    'next_input_balance_residual_mol':before_eq[i+1]-predicted,
                    'delta_next_surface_aqueous_reaction_mol':reaction[i+1],
                    'delta_next_surface_equilibrium_pH':delta('surface_post_equilibrium_pH')[i+1],
                    'delta_next_surface_equilibrium_pe':delta('surface_post_equilibrium_pe')[i+1],
                    'delta_next_surface_Au_reaction_mol':delta('surface_Au(element)_mol')[i+1]-delta('surface_Au(element)_mol')[i]})
    pd.DataFrame(chain).to_csv(outdir/'validation_feedback_chain.csv',index=False)
    return rows,effects


def source_partition(outdir,*,prefix='validation'):
    """Fixed physical regions; do not turn net gain into an origin percentage."""
    m=pd.read_csv(outdir/f'{prefix}_metrics.csv').set_index('experiment')
    profiles=pd.read_csv(outdir/f'{prefix}_profiles.csv')
    sources=pd.read_csv(outdir/f'{prefix}_sources.csv')
    rows=[]
    for name,r in m.iterrows():
        if r.variant not in ('full','inert_surface','inert_interior','bulk_gold','bulk_minerals') or name.startswith('pressure_'):continue
        p=profiles[profiles.experiment==name].set_index('cell').sort_index();radius=r.radius_m
        for region,lo,hi in [('whole_interior',0,radius),('core_half_radius',0,radius/2),('outer_10_um',radius-1e-5,radius)]:
            fraction=np.maximum(0,np.minimum(p.outer_radius_m,hi)**3-np.maximum(p.inner_radius_m,lo)**3)/(p.outer_radius_m**3-p.inner_radius_m**3)
            for e in ('Cu','Au','Fe','S'):
                ledger=sources[(sources.experiment==name)&(sources.element==e)].set_index('cell').sort_index()
                if not ledger.index.equals(p.index):raise ValueError('source ledger and radial cells differ')
                initial_interior=float((ledger.initial_aqueous_mol+ledger.initial_solid_mol).sum())
                # Surface and pores started with the same per-reference-water
                # composition and accessible mineral inventory. Their combined
                # initial stock is an alternative source, not bulk-derived Cu.
                initial_nonbulk=initial_interior*(1+r.surface_water_kg/p.capacity_kg.sum())
                initial_bulk=r[f'initial_{e}_mol']-initial_nonbulk
                value={'experiment':name,'region':region,'element':e,'inner_radius_m':lo,'outer_radius_m':hi,
                    'initial_aqueous_mol':float((ledger.initial_aqueous_mol*fraction).sum()),
                    'initial_solid_mol':float((ledger.initial_solid_mol*fraction).sum()),
                    'final_aqueous_mol':float((ledger.final_aqueous_mol*fraction).sum()),
                    'final_solid_mol':float((ledger.final_solid_mol*fraction).sum()),
                    'net_cell_transport_volume_integrated_mol':float((ledger.net_transport_mol*fraction).sum()),
                    'interpretation':'FV overlap inventory; partial-cell transport is volume-integrated, not an exactly resolved flux face'}
                value['initially_zero_in_surface_and_pores']=bool(e in ('Au','S') or (e=='Cu' and r.initial_pore_cu_factor==0))
                final_total=value['final_aqueous_mol']+value['final_solid_mol']
                whole_total=float((ledger.final_aqueous_mol+ledger.final_solid_mol).sum())
                clipped_lo=np.maximum(p.inner_radius_m,lo);clipped_hi=np.minimum(p.outer_radius_m,hi)
                volume=np.maximum(0.,clipped_hi**3-clipped_lo**3)
                centroid=np.zeros(len(p))
                np.divide(.75*(clipped_hi**4-clipped_lo**4),volume,out=centroid,where=volume>0)
                depth=(radius-centroid)*1e6
                total_weights=(ledger.final_aqueous_mol+ledger.final_solid_mol)*fraction
                solid_weights=ledger.final_solid_mol*fraction
                value['fraction_of_final_interior_element_stock']=final_total/whole_total if whole_total>0 else np.nan
                value['total_element_mean_depth_from_rim_um']=float(sum(total_weights*depth)/sum(total_weights)) if sum(total_weights)>0 else np.nan
                value['solid_element_mean_depth_from_rim_um']=float(sum(solid_weights*depth)/sum(solid_weights)) if sum(solid_weights)>0 else np.nan
                for field in ('total_element_mean_depth_from_rim_um','solid_element_mean_depth_from_rim_um'):
                    mean=value[field]
                    if np.isfinite(mean) and not (radius-hi)*1e6-1e-8<=mean<=(radius-lo)*1e6+1e-8:
                        raise ValueError('element-weighted depth lies outside its physical region')
                value['initial_entire_surface_and_interior_stock_mol']=initial_nonbulk
                value['bulk_derived_retained_lower_bound_mol']=max(0.,final_total-initial_nonbulk)
                if initial_bulk < -1e-25:raise ValueError('negative reconstructed initial bulk origin budget')
                value['initial_bulk_origin_budget_raw_mol']=initial_bulk
                value['bulk_derived_retained_upper_bound_mol']=min(final_total,max(0.,initial_bulk))
                value['origin_bounds_definition']='Inventory-only bounds in finite closed full model; no isotope/tracer percentage inferred from net transport'
                rows.append(value)
    pd.DataFrame(rows).to_csv(outdir/f'{prefix}_source_partition.csv',index=False)
    return rows


def water_saturation_pressure_atm(temperature_c):
    """IAPWS SR1-86(1992), 273.16 <= T <= 647.096 K; pressure in atm.

    https://www.iapws.org/relguide/Supp-sat.html
    This pure-water auxiliary correlation never replaces database log K values.
    """
    t=temperature_c+273.15
    if not 273.16 <= t <= 647.096:
        raise ValueError("outside IAPWS saturation-correlation range")
    tau=1-t/647.096
    terms=zip((-7.85951783,1.84408259,-11.7866497,22.6807411,-15.9618719,1.80122502),
              (1,1.5,3,3.5,4,7.5))
    return 22.064e6*math.exp(647.096/t*sum(a*tau**b for a,b in terms))/101325


def water_saturation_densities_kg_m3(temperature_c):
    """IAPWS SR1-86(1992) eqs. 2 and 3, pages 3-4; pure-water saturation.

    https://iapws.org/technical-guidance/release/Supp-sat
    273.16 <= T <= 647.096 K; returns liquid and vapor density, kg/m3.
    """
    t=temperature_c+273.15
    if not 273.16<=t<=647.096:raise ValueError('outside IAPWS saturation range')
    tau=1-t/647.096
    liquid=322*(1+sum(a*tau**b for a,b in zip(
        (1.99274064,1.09965342,-.510839303,-1.75493479,-45.5170352,-674694.450),
        (1/3,2/3,5/3,16/3,43/3,110/3))))
    vapor=322*math.exp(sum(a*tau**b for a,b in zip(
        (-2.03150240,-2.68302940,-5.38626492,-17.2991605,-44.7586581,-63.9201063),
        (2/6,4/6,8/6,18/6,37/6,71/6))))
    return liquid,vapor


def vessel_reference(outdir):
    """Mass/volume closure for the user's uncertain vessel-size scenario."""
    cfg=json.loads((ROOT/'cases/cfas/vessel.json').read_text(encoding='utf-8'))
    vessel=cfg['vessel_volume_ml_nominal']*1e-6
    loading=cfg['initial_liquid_volume_ml_nominal']*1e-6
    t0=cfg['initial_temperature_c_assumed'];t=cfg['temperature_c']
    rho_l0,rho_v0=water_saturation_densities_kg_m3(t0)
    rho_l,rho_v=water_saturation_densities_kg_m3(t)
    mass=loading*rho_l0+(vessel-loading)*rho_v0
    if not mass/rho_l < vessel < mass/rho_v:
        raise ValueError('nominal pure-water state is outside two-phase lever-rule region')
    vapor_volume=(vessel-mass/rho_l)/(1-rho_v/rho_l)
    liquid_volume=vessel-vapor_volume
    result={'input':cfg,'pure_water_saturation_pressure_atm':water_saturation_pressure_atm(t),
        'saturated_liquid_density_kg_m3':rho_l,'saturated_vapor_density_kg_m3':rho_v,
        'total_water_mass_kg':mass,'hot_liquid_volume_ml':liquid_volume*1e6,
        'hot_vapor_volume_ml':vapor_volume*1e6,'hot_liquid_mass_kg':rho_l*liquid_volume,
        'hot_vapor_mass_kg':rho_v*vapor_volume,
        'water_mass_residual_kg':rho_l*liquid_volume+rho_v*vapor_volume-mass,
        'volume_residual_ml':(liquid_volume+vapor_volume-vessel)*1e6,
        'illustrative_inert_gas':[]}
    for p0 in cfg['initial_noncondensable_pressure_atm_scenarios']:
        inert=p0*(t+273.15)/(t0+273.15)*(vessel-loading)/vapor_volume
        result['illustrative_inert_gas'].append({'initial_inert_pressure_atm_assumed':p0,
            'ideal_inert_hot_pressure_atm':inert,
            'ideal_additive_reference_total_atm':water_saturation_pressure_atm(t)+inert,
            'scope':'Illustration only; pure-water phase volumes held for estimate, not saline mixed-gas EOS'})
    (outdir/'validation_vessel_reference.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def water_eos_check(database,dll,outdir):
    """Isolated pure-water diagnostic, NEVER a change to the CFAS database.

    Retain Thermoddem's water reaction/logK, optionally add only the explicit
    water critical parameters from the installed official phreeqc.dat. This
    checks fugacity versus pressure; it does not validate a saline mixture EOS.
    """
    import hashlib
    official=Path(database).with_name('phreeqc.dat')
    def block(path):
        lines=path.read_text(encoding='utf-8-sig',errors='replace').splitlines();i=lines.index('H2O(g)')
        end=next((j for j in range(i+2,len(lines)) if not lines[j].strip() or
            (not lines[j][0].isspace() and '=' not in lines[j] and not lines[j].startswith('#'))),len(lines))
        return '\n'.join(lines[i:end])
    original=block(Path(database));standard=block(official)
    critical='\n'.join(line for line in standard.splitlines() if '-T_c' in line or '-P_c' in line or '-Omega' in line)
    records=[]
    for mode in ('original_ideal','water_PR_only'):
        chem=SavedStateChemistry(database,dll)
        overlay='' if mode=='original_ideal' else 'PHASES\n'+original+'\n'+critical+'\nEND\n'
        script=overlay+'''SELECTED_OUTPUT 1
 -reset false
 -high_precision true
USER_PUNCH 1
 -headings gas_pressure_atm water_fugacity_atm water_phi water_kg water_activity gas_water_mol
 -start
10 PUNCH GAS_P, SR("H2O(g)"), PR_PHI("H2O(g)"), TOT("water"), ACT("H2O"), GAS("H2O(g)")
 -end
SOLUTION 1
 temp 240
 pressure 40
 pH 7
 pe 0
GAS_PHASE 1
 -fixed_volume
 -volume 1
 -temperature 240
 H2O(g) 1
END
'''
        try:
            chem.engine.run_string(script)
            table=chem.engine.get_selected_output_array()
            row=dict(zip(map(str,table[0]),map(float,table[-1])))
            records.append({'mode':mode,'result':row,'script':script,
                'iapws_pure_water_psat_atm':water_saturation_pressure_atm(240),
                'pressure_difference_from_iapws_relative':row['gas_pressure_atm']/water_saturation_pressure_atm(240)-1})
        finally:chem.close()
    data={'scope':'Pure water only; source files untouched. No CFAS mixture or mineral EOS validation.',
        'thermoddem_sha256':hashlib.sha256(Path(database).read_bytes()).hexdigest(),
        'critical_parameter_source':str(official),'critical_parameter_source_sha256':hashlib.sha256(official.read_bytes()).hexdigest(),
        'official_water_block':standard,'cases':records}
    (outdir/'validation_water_eos.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    return data


def spatial_inventory(model):
    rows=[]
    for i,(state,w) in enumerate(zip(model.cells,model.capacity)):
        row={"cell":i,"inner_radius_m":model.faces[i],"outer_radius_m":model.faces[i+1],
             "radius_m":model.centroids[i],"capacity_kg":w}
        for k,e in enumerate(ELEMENTS):
            aq=w*state.amounts[k]
            solid=w*sum(n*STOICH[p].get(e,0) for p,n in phase_amounts(state.raw).items())
            row[f"aq_{e}_mol"]=aq;row[f"solid_{e}_mol"]=solid;row[f"total_{e}_mol"]=aq+solid
        row.update({f"phase_{p}_mol":w*phase_amounts(state.raw).get(p,0) for p in STOICH})
        rows.append(row)
    return rows


def conservative_profile(rows, element, radius, bins=24):
    """Integrate piecewise-constant mol/volume onto common equal-radial bins."""
    edges=np.linspace(0,radius,bins+1)**3
    result=np.zeros(bins)
    for row in rows:
        a,b=row["inner_radius_m"]**3,row["outer_radius_m"]**3
        overlap=np.maximum(0,np.minimum(edges[1:],b)-np.maximum(edges[:-1],a))
        result+=overlap/(b-a)*row[f"total_{element}_mol"]
    return result


def metrics(model, label, max_drift):
    row={"experiment":label,"n_shells":len(model.cells),"dt_s":model.config["dt_s"],
         "end_time_s":model.time_s,"max_relative_drift":max_drift,
         "initial_total_water_capacity_kg":model.bulk_capacity+model.surface_capacity+sum(model.capacity),
         "initial_hematite_mol":model.config["hematite_mol_per_kg_initial_water"]*(model.surface_capacity+sum(model.capacity))}
    row.update(parameter_record(model.config))
    for domain,state,w in [("bulk",model.bulk,model.bulk_capacity),("surface",model.surface,model.surface_capacity)]:
        diag=model.chemistry.diagnose(state)
        row.update({f"{domain}_{k}":diag[k] for k in ("pH","pe","water_activity","ionic_strength_mol_kgw","SI_Au(element)")})
        row.update({f"{domain}_{e}_aq_mol":w*state.amounts[k] for k,e in enumerate(ELEMENTS)})
        for phase in STOICH:
            row[f"{domain}_{phase}_mol"]=w*phase_amounts(state.raw).get(phase,0)
    profiles=spatial_inventory(model)
    for e in ("Cu","Fe","S","Au"):
        row[f"initial_{e}_mol"]=model.initial[e]
        row[f"interior_{e}_aq_mol"]=sum(p[f"aq_{e}_mol"] for p in profiles)
        row[f"interior_{e}_solid_mol"]=sum(p[f"solid_{e}_mol"] for p in profiles)
    for phase in STOICH:
        row[f"interior_{phase}_mol"]=sum(p[f"phase_{phase}_mol"] for p in profiles)
    return row,profiles


def advance(config, original, database, dll, label, *, controls=None, evidence=None, intervals_s=None):
    if intervals_s is not None:
        intervals_s=np.asarray(intervals_s,dtype=float)
        if (intervals_s.ndim!=1 or not len(intervals_s) or not np.all(np.isfinite(intervals_s))
                or np.any(intervals_s<=0) or abs(float(intervals_s.sum())-config['end_time_s'])>1e-8):
            raise ValueError('replayed positive intervals must span the declared physical time')
    growth=config.get('time_growth_fraction',0.)
    offset=config.get('time_offset_s',0.)
    if growth and (growth<=0 or offset<=0):raise ValueError('graded time requires positive growth and offset')
    chem=SavedStateChemistry(database,dll)
    model=LinkedEquilibriumModel(chem,config,original,**(controls or {}))
    maxdrift=0.;initial=spatial_inventory(model)
    cell_transport=np.zeros((config["n_shells"],len(CHANNELS)))
    cell_reaction=cell_transport.copy()
    face_net=np.zeros((config["n_shells"]+1,len(CHANNELS)))
    face_positive=face_net.copy();face_negative=face_net.copy()
    start=time.perf_counter()
    step_sizes=[]
    cumulative_outer=np.zeros(len(CHANNELS));cumulative_inner=cumulative_outer.copy()
    if evidence is not None:
        evidence.update(trace=[], snapshots=[], initial_inventory=dict(model.initial))
    try:
        while model.time_s < config["end_time_s"]-1e-10:
            if intervals_s is not None:
                if len(step_sizes)>=len(intervals_s):raise ValueError('replayed intervals exhausted before end time')
                dt=float(intervals_s[len(step_sizes)])
            else:
                dt=min(config["dt_s"],config["end_time_s"]-model.time_s)
                if growth:dt=min(dt,growth*(model.time_s+offset))
            report=model.step(dt);step_sizes.append(dt)
            maxdrift=max(maxdrift,max(map(abs,report["relative_drift"].values())))
            cell_transport+=report["cell_net_transport_mol"]
            cell_reaction+=report["cell_aqueous_reaction_change_mol"]
            face=np.array(report["face_inward_net_mol"])
            face_net+=face;face_positive+=np.maximum(face,0);face_negative+=np.minimum(face,0)
            if evidence is not None:
                cumulative_outer+=report["bulk_to_surface_mol"]
                cumulative_inner+=report["surface_to_interior_mol"]
                trace={"experiment":label,"time_s":model.time_s,
                    "surface_post_equilibrium_pH":model.surface.diagnostics["pH"],
                    "surface_post_equilibrium_pe":model.surface.diagnostics["pe"]}
                diagnostics=[s.diagnostics for s in [model.bulk,model.surface,*model.cells]]
                gas_sums=[sum(d[f'equilibrium_fugacity_{g}_atm'] for g in GASES) for d in diagnostics]
                independent=[d['water_activity']*water_saturation_pressure_atm(240)+g-d['equilibrium_fugacity_H2O(g)_atm']
                             for d,g in zip(diagnostics,gas_sums)]
                trace.update(post_equilibrium_max_ideal_gas_sum_atm=max(gas_sums),
                    post_equilibrium_max_iapws_screen_atm=max(independent),
                    post_equilibrium_max_ionic_strength_mol_kgw=max(d['ionic_strength_mol_kgw'] for d in diagnostics))
                for e in ("Cu","Fe","S","Au"):
                    k=CHANNELS.index(e)
                    trace.update({f"bulk_to_surface_{e}_mol":report["bulk_to_surface_mol"][k],
                        f"surface_to_interior_{e}_mol":report["surface_to_interior_mol"][k],
                        f"cumulative_bulk_to_surface_{e}_mol":cumulative_outer[k],
                        f"cumulative_surface_to_interior_{e}_mol":cumulative_inner[k],
                        f"surface_aqueous_reaction_{e}_mol":report["surface_aqueous_reaction_change_mol"][k],
                        f"interior_aqueous_reaction_{e}_mol":float(np.sum(report["cell_aqueous_reaction_change_mol"],axis=0)[k]),
                        f"surface_accepted_aqueous_{e}_mol":model.surface_capacity*model.surface.amounts[k]})
                for p,n in phase_amounts(model.surface.raw).items():
                    trace[f"surface_{p}_mol"]=model.surface_capacity*n
                interior_phases=[(w,phase_amounts(c.raw)) for c,w in zip(model.cells,model.capacity)]
                for p in STOICH:
                    trace[f"interior_{p}_mol"]=sum(w*amounts.get(p,0) for w,amounts in interior_phases)
                evidence["trace"].append(trace)
                if any(abs(model.time_s-t)<1e-10 for t in (.5,1.,5.,10.,20.)):
                    evidence['snapshots'] += [{'experiment':label,'time_s':model.time_s,**r} for r in spatial_inventory(model)]
                    if intervals_s is not None:print(f'replayed progress {label}: t={model.time_s:g}s steps={len(step_sizes)}',flush=True)
        if intervals_s is not None and len(step_sizes)!=len(intervals_s):raise ValueError('unused replay intervals')
        row,profiles=metrics(model,label,maxdrift)
        row["elapsed_s"]=time.perf_counter()-start
        row.update(time_growth_fraction=growth,time_offset_s=offset,accepted_steps=len(step_sizes),
            min_dt_s=min(step_sizes),max_dt_s=max(step_sizes))
        row["rim_mesh_power"]=config.get("rim_mesh_power",1.0)
        row["min_shell_width_m"]=float(np.diff(model.faces).min())
        if evidence is not None:
            evidence["checkpoint"]=model.checkpoint()
            evidence["phase_screen"]=[]
            for domain,state in [("bulk",model.bulk),("surface",model.surface),*(('interior',c) for c in model.cells)]:
                diag=chem.diagnose(state)
                gas=sum(diag[f"equilibrium_fugacity_{g}_atm"] for g in GASES)
                other=gas-diag['equilibrium_fugacity_H2O(g)_atm']
                evidence['phase_screen'].append({'experiment':label,'domain':domain,'time_s':model.time_s,
                    'pressure_atm':diag['pressure_atm'],'water_activity':diag['water_activity'],
                    'ionic_strength_mol_kgw':diag['ionic_strength_mol_kgw'],
                    'database_ideal_gas_sum_atm':gas,
                    'iapws_aw_psat_plus_other_ideal_atm':diag['water_activity']*water_saturation_pressure_atm(240)+other,
                    'screen_only_not_eos_validation':True})
        ledger=[]
        for i,(before,after) in enumerate(zip(initial,profiles)):
            for e in ("Cu","Au","Fe","S"):
                k=CHANNELS.index(e)
                ledger.append({"experiment":label,"cell":i,"element":e,
                    "initial_aqueous_mol":before[f"aq_{e}_mol"],"initial_solid_mol":before[f"solid_{e}_mol"],
                    "net_transport_mol":cell_transport[i,k],"aqueous_reaction_change_mol":cell_reaction[i,k],
                    "final_aqueous_mol":after[f"aq_{e}_mol"],"final_solid_mol":after[f"solid_{e}_mol"],
                    "aqueous_balance_residual_mol":after[f"aq_{e}_mol"]-before[f"aq_{e}_mol"]-cell_transport[i,k]-cell_reaction[i,k],
                    "solid_balance_residual_mol":after[f"solid_{e}_mol"]-before[f"solid_{e}_mol"]+cell_reaction[i,k],
                    "inner_face_net_inward_mol":face_net[i,k],"outer_face_net_inward_mol":face_net[i+1,k],
                    "outer_face_positive_time_integral_mol":face_positive[i+1,k],
                    "outer_face_negative_time_integral_mol":face_negative[i+1,k]})
        print(f"research {label}: n={len(model.cells)} dt={config['dt_s']} drift={maxdrift:.3g} elapsed={row['elapsed_s']:.1f}s",flush=True)
        return row,profiles,ledger
    finally:
        model.close();chem.close()


def phase_screen(outdir, temperature_c=240):
    records=[]
    psat=water_saturation_pressure_atm(temperature_c)
    for name in ("full","bulk_gold","bulk_minerals"):
        frame=pd.read_csv(outdir/name/"states.csv")
        for _,r in frame.iterrows():
            gas=sum(r[f"equilibrium_fugacity_{g}_atm"] for g in GASES)
            other=gas-r["equilibrium_fugacity_H2O(g)_atm"]
            records.append({"case":name,"domain":r.domain,"cell":r.cell,"time_s":r.time_s,
                "water_activity":r.water_activity,"ionic_strength_mol_kgw":r.ionic_strength_mol_kgw,
                "pressure_atm":r.pressure_atm,"database_ideal_gas_sum_atm":gas,
                "iapws_pure_water_psat_atm":psat,"iapws_aw_psat_plus_other_ideal_atm":r.water_activity*psat+other,
                "database_single_liquid_screen_pass":bool(gas<r.pressure_atm),
                "iapws_screen_pass":bool(r.water_activity*psat+other<r.pressure_atm)})
    pd.DataFrame(records).to_csv(outdir/"phase_state.csv",index=False)


def gas_flash(original,database,dll,outdir):
    """Isolated fixed-pressure flash: tests phase admissibility, not coupling.

    All gases use the unmodified database ideal-gas constants (no critical
    constants supplied). High-salinity flash results remain outside validation.
    """
    records=[]
    composition={"H2O(g)":{"H":2,"O":1},"H2S(g)":{"H":2,"S":1},
        "H2(g)":{"H":2},"O2(g)":{"O":2},"HCl(g)":{"H":1,"Cl":1},
        "Cl2(g)":{"Cl":2},"S2(g)":{"S":2},"SO2(g)":{"S":1,"O":2}}
    for pressure in (27,40):
        chem=SavedStateChemistry(database,dll)
        try:
            solution=dict(original["boundary_base"])
            solution.update({e:p["start"] for e,p in original["boundary_interpolation"].items()})
            solution["pressure"]=pressure
            state=chem.initialize(solution,0,False)
            names=["water_kg","water_activity","ionic_strength",*[f"gas_{g}_mol" for g in GASES],
                   *[f"aq_{e}_mol" for e in ("H","O","S","Cl","Cu","Fe","Au")]]
            expr=['TOT("water")','ACT("H2O")','MU',*[f'GAS("{g}")' for g in GASES],
                  *[f'TOTMOLE("{e}")' for e in ("H","O","S","Cl","Cu","Fe","Au")]]
            script="DELETE\n -all\nEND\n"+state.raw+"\nEND\nSELECTED_OUTPUT 2\n -reset false\n -high_precision true\nUSER_PUNCH 2\n -headings "+" ".join(names)+"\n -start\n10 PUNCH "+", ".join(expr)+"\n -end\n"
            script+=f"GAS_PHASE 1\n -fixed_pressure\n -pressure {pressure}\n -temperature 240\n -volume 1\n"
            script+="\n".join(f" {g} 0" for g in GASES)+"\nRUN_CELLS\n -cells 1\nEND\n"
            chem.engine.run_string(script)
            chem.lib.SetCurrentSelectedOutputUserNumber.argtypes=[ctypes.c_int,ctypes.c_int]
            chem.lib.SetCurrentSelectedOutputUserNumber(chem.engine.id_,2)
            table=chem.engine.get_selected_output_array()
            row=dict(zip(map(str,table[0]),map(float,table[-1])))
            before=dict(zip(CHANNELS,state.amounts))
            residual={}
            for e in ("H","O","S","Cl","Cu","Fe","Au"):
                after=row[f"aq_{e}_mol"]+sum(row[f"gas_{g}_mol"]*composition[g].get(e,0) for g in GASES)
                residual[e]=(after-before[e])/max(abs(before[e]),1e-25)
            records.append({"pressure_atm":pressure,"status":"CALCULATED","result":row,
                "relative_element_residual":residual,"water_fraction_remaining":row["water_kg"],
                "scope":"Isolated ideal-gas flash with database log K; not an IAPWS-consistent two-phase transport model"})
        except Exception as exc:
            records.append({"pressure_atm":pressure,"status":"FAILED","error":str(exc)})
        finally:
            chem.close()
    (outdir/"gas_flash.json").write_text(json.dumps(records,indent=2),encoding="utf-8")


def causal_comparison(outdir):
    def final(name,domain,col):
        d=pd.read_csv(outdir/name/"states.csv")
        return float(d[(d.domain==domain)&(d.time_s==d.time_s.max())][col].sum())
    rows=[]
    for domain,col in [("surface","solid_Au(element)_mol"),("surface","solid_Chalcopyrite(alpha)_mol"),
                       ("surface","aqueous_Cu_mol"),("bulk","aqueous_Cu_mol"),
                       ("interior","solid_Chalcopyrite(alpha)_mol"),("interior","solid_Au(element)_mol")]:
        full=final("full",domain,col)
        for control in ("inert_interior","inert_surface","no_feedback","bulk_gold","bulk_minerals"):
            value=final(control,domain,col)
            rows.append({"domain":domain,"quantity":col,"full_value":full,"control":control,
                         "control_value":value,"difference":value-full,"unit":"mol",
                         "relative_to_full":(value-full)/full if full else np.nan})
    for domain in ("surface","bulk"):
        for col in ("aqueous_Cu_mol","aqueous_Au_mol","solid_Au(element)_mol"):
            a=final("no_feedback",domain,col);b=final("no_feedback_inert",domain,col)
            rows.append({"domain":domain,"quantity":col,"full_value":a,"control":"no_feedback_inert minus no_feedback",
                         "control_value":b,"difference":b-a,"unit":"mol","relative_to_full":(b-a)/a if a else np.nan})
        for col in ("pH","pe"):
            a=final("full",domain,col)
            for control in ("inert_interior","inert_surface","no_feedback","bulk_gold","bulk_minerals"):
                b=final(control,domain,col)
                rows.append({"domain":domain,"quantity":col,"full_value":a,"control":control,
                    "control_value":b,"difference":b-a,"unit":"dimensionless","relative_to_full":np.nan})
            a=final("no_feedback",domain,col);b=final("no_feedback_inert",domain,col)
            rows.append({"domain":domain,"quantity":col,"full_value":a,"control":"no_feedback_inert minus no_feedback",
                "control_value":b,"difference":b-a,"unit":"dimensionless","relative_to_full":np.nan})
    pd.DataFrame(rows).to_csv(outdir/"causality.csv",index=False)


def research_suite(config,original,database,dll,outdir):
    protocol=json.loads((ROOT/"cases/cfas/research.json").read_text())
    phase_screen(outdir);gas_flash(original,database,dll,outdir);causal_comparison(outdir)
    rows=[];profiles=[];ledgers=[]
    jobs=experiment_jobs(config,protocol)
    reference_initial=None
    for label,changes in jobs:
        cfg={**config,**changes}
        row,p,l=advance(cfg,original,database,dll,label)
        if label.startswith("grid_"):
            inv=np.array([row[f"initial_{e}_mol"] for e in ("Cu","Fe","S","Au")])
            if reference_initial is None:reference_initial=inv
            if not np.allclose(inv,reference_initial,rtol=1e-14,atol=0):
                raise RuntimeError("joint grids have physically different initial inventories")
        rows.append(row);profiles.extend({"experiment":label,**item} for item in p);ledgers.extend(l)
        # Current accepted experiment results survive an interrupted later case.
        pd.DataFrame(rows).to_csv(outdir/"research_metrics.csv",index=False)
        pd.DataFrame(profiles).to_csv(outdir/"research_profiles.csv",index=False)
        pd.DataFrame(ledgers).to_csv(outdir/"source_ledger.csv",index=False)
    reliability=[]
    comparisons=[("space_16_to_24","grid_16_dt_0.0625","grid_24_dt_0.0625"),
                 ("time_24_half_to_quarter","grid_24_dt_0.0625","grid_24_dt_finest")]
    by_label={r["experiment"]:r for r in rows}
    for label,a,b in comparisons:
        pa=[r for r in profiles if r["experiment"]==a];pb=[r for r in profiles if r["experiment"]==b]
        for e in ("Cu","Au","Fe","S"):
            va=conservative_profile(pa,e,config["radius_m"]);vb=conservative_profile(pb,e,config["radius_m"])
            error=float(sum(abs(vb-va))/max(sum(abs(vb)),protocol["absolute_inventory_tolerance_mol"]))
            reliability.append({"comparison":label,"quantity":f"interior_{e}_distribution_L1","relative_error":error,
                "tolerance":protocol["continuous_relative_tolerance"],"passed":error<=protocol["continuous_relative_tolerance"]})
        for phase in STOICH:
            x=by_label[a][f"interior_{phase}_mol"];y=by_label[b][f"interior_{phase}_mol"]
            error=abs(y-x)/max(abs(y),protocol["absolute_inventory_tolerance_mol"])
            passed=abs(y-x)<=protocol["absolute_inventory_tolerance_mol"]+protocol["phase_relative_tolerance"]*abs(y)
            reliability.append({"comparison":label,"quantity":phase,"relative_error":error,
                                "tolerance":protocol["phase_relative_tolerance"],"passed":passed})
    pd.DataFrame(reliability).to_csv(outdir/"reliability.csv",index=False)
