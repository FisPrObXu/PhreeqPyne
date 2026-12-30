"""Actual next-stage source, interface and event-aligned integration cases."""
from __future__ import annotations
import csv,gzip,json,os,time
from pathlib import Path
import numpy as np
from .linked import LinkedEquilibriumModel,SavedStateChemistry,CHANNELS
from .source_tracing import TracedModel,SOURCES
from .adaptive_control import controlled_interval
from .finite_layer import FiniteLayerModel,layer_parameters
from .next_stage import ROOT,OUT,atomic_json,write_csv,digest
from .cfas_research import metrics,spatial_inventory

def base_inputs():
    cfg=json.loads((ROOT/'cases/cfas/minimal.json').read_text());original=json.loads((ROOT/cfg['source']).read_text(encoding='utf-8-sig'));r=original['runtime']
    return cfg,original,Path(r['database_path']),Path(r['dll_path'])
def identities():
    paths=[ROOT/'src/phreeqpyne/icdr'/n for n in ['linked.py','source_tracing.py','adaptive_control.py','finite_layer.py','next_experiments.py']]
    _,original,db,dll=base_inputs()
    return {str(p):digest(p) for p in [*paths,db,dll,ROOT/'Project/transport/TRANSPORT.json']}

def source_case():
    cfg,original,db,dll=base_inputs();folder=OUT/'source_tracking';folder.mkdir(parents=True,exist_ok=True);os.chdir(folder)
    cfg={**cfg,'pressure_atm':40.,'n_shells':12,'rim_mesh_power':1.5,'time_growth_fraction':.02,'time_offset_s':.00036168981481504806,'dt_s':.03125}
    chem=SavedStateChemistry(db,dll);m=TracedModel(LinkedEquilibriumModel(chem,cfg,original));start=time.perf_counter();steps=0;drift=0
    signature={'config':cfg,'identities':identities(),'mixing_convention':'Retained solid labels, net dissolution releases old labels, precipitation draws proportionally from mixed aqueous pool. No equilibrium atom-exchange tracing.'}
    atomic_json(folder/'protocol.json',signature)
    try:
        with gzip.open(folder/'source_ledger.csv.gz','wt',encoding='utf8',newline='') as f:
            writer=None
            while m.time_s<20-1e-10:
                dt=min(.03125,.02*(m.time_s+cfg['time_offset_s']),20-m.time_s);r=m.step(dt);steps+=1
                rows=m.ledger.verify();m.ledger.records.clear()
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows(rows);drift=max(drift,max(map(abs,r['relative_drift'].values())))
                if steps%100==0:
                    atomic_json(folder/'progress.json',{'steps':steps,'time_s':m.time_s,'elapsed_s':time.perf_counter()-start})
                    print(f'source tags: {steps} steps, t={m.time_s:g}s',flush=True)
        write_csv(folder/'final_sources.csv',m.ledger.verify());row,profiles=metrics(m.base,'passive_source_12cells',drift)
        write_csv(folder/'profiles.csv',profiles)
        atomic_json(folder/'verification.json',{'status':'COMPUTATION_COMPLETE_CONDITIONAL_NOT_CONVERGENCE_CERTIFIED','steps':steps,'time_s':m.time_s,
            'max_chemical_relative_drift':drift,'source_sum_residual_by_origin_mol':(m.ledger.total()-m.ledger.initial).tolist(),
            'recorded_chemical_roundoff_by_source_mol':m.ledger.roundoff.tolist(),'origin_names':SOURCES,'metrics':row,'elapsed_s':time.perf_counter()-start,
            'later_feed_contribution':'Zero in this 20s initial-stage case; actual replacement is tested separately and tracked by the eight-stage controller.'})
        atomic_json(folder/'restart.json',{'config':cfg,'checkpoint':m.base.checkpoint(),
            'source_aqueous':{k:v.tolist() for k,v in m.ledger.aqueous.items()},
            'source_solids':{k:{p:a.tolist() for p,a in v.items()} for k,v in m.ledger.solid.items()},
            'source_export':m.ledger.export.tolist(),'source_roundoff':m.ledger.roundoff.tolist()})
    except BaseException as exc:
        atomic_json(folder/'failure.json',{'time_s':m.time_s,'steps':steps,'error':str(exc)});raise
    finally:m.close();chem.close()

def layer_cases():
    cfg,original,db,dll=base_inputs();folder=OUT/'finite_layer';folder.mkdir(parents=True,exist_ok=True);os.chdir(folder);rows=[];profiles=[]
    atomic_json(folder/'provenance.json',{'identities':identities(),'status':'UNMEASURED_PARAMETER_RANGE','common_D_across_layer_and_interior':True,
        'limits':['No Darcy flow','No porosity evolution or solid-volume calibration','No independent surface-D contrast','Finite physical shell outside the original parent-grain radius; baseline model unchanged']})
    for thickness in (1e-6,5e-6,1e-5):
        for opening in (1.,.25):
            c={**cfg,'pressure_atm':40.,'dt_s':.03125,'end_time_s':1.,'surface_layer_thickness_m':thickness,'surface_layer_porosity':.2,
                'external_film_thickness_m':1e-5,'external_film_diffusivity_m2_s':1e-10,'open_surface_fraction':opening}
            parameters=layer_parameters(c)
            for kind in ('physical_layer','matched_equivalent_reservoir'):
                chem=SavedStateChemistry(db,dll)
                m=FiniteLayerModel(chem,c,original) if kind=='physical_layer' else LinkedEquilibriumModel(chem,{**c,**{k:parameters[k] for k in ('surface_water_kg','bulk_surface_diffusivity_m2_s')}},original)
                try:
                    initial=m.initial.copy();maxdrift=0
                    for _ in range(32):maxdrift=max(maxdrift,max(map(abs,m.step(.03125)['relative_drift'].values())))
                    label=f'{kind}_L{thickness:g}_open{opening:g}'
                    row,profile=metrics(m,label,maxdrift);row.update(model=kind,thickness_m=thickness,open_surface_fraction=opening,**parameters)
                    rows.append(row);profiles.extend({'case':label,**r} for r in profile)
                    atomic_json(folder/'latest_restart.json',{'config':c,'checkpoint':m.checkpoint()})
                    if kind=='physical_layer':physical_initial=initial
                    else:
                        if initial!=physical_initial:raise RuntimeError('layer comparison initial inventories differ')
                finally:m.close();chem.close()
            write_csv(folder/'comparison.csv',rows);write_csv(folder/'profiles.csv',profiles)
    atomic_json(folder/'verification.json',{'status':'FIRST_RUNNABLE_COMPARISON_COMPLETE_NOT_CALIBRATED','cases':len(rows),'time_s':1.,
        'all_pairs_initial_inventory_exactly_matched':True,'max_relative_drift':max(r['max_relative_drift'] for r in rows),
        'thickness_range_m':[1e-6,1e-5],'open_area_fractions':[1.,.25],
        'reaction_induced_porosity_and_transport_feedback':'NOT_IMPLEMENTED in version1; no Darcy or evolving-porosity claim'})

def controlled_stages(rtol=.005,chemical_atol=.001):
    from phreeqpyne.interpolation import build_stage_boundary_fluids
    cfg,original,db,dll=base_inputs();cfg={**cfg,'pressure_atm':40.,'rim_mesh_power':1.5,'n_shells':original['n_cells'],'end_time_s':original['transport_params']['time_step']*sum(original['stage_shifts'])}
    folder=OUT/('adaptive_stages_v2_'+str(rtol));folder.mkdir(parents=True,exist_ok=True);os.chdir(folder)
    chem=SavedStateChemistry(db,dll);m=TracedModel(LinkedEquilibriumModel(chem,cfg,original));recipes=build_stage_boundary_fluids(original['n_stages'],original['boundary_base'],original['boundary_interpolation'])
    interval=original['transport_params']['time_step'];target=0.;count=0;rejections=0;maxdrift=0.;start=time.perf_counter();stages=[];feeds=[];trace=[];inner=np.zeros(len(CHANNELS));outer=inner.copy()
    atomic_json(folder/'protocol.json',{'config':cfg,'identities':identities(),'element_and_species_rtol':rtol,'phase_rtol':2*rtol,'chemical_atol':chemical_atol,
        'absolute_inventory_mol':1e-18,'minimum_dt_s':1e-9,'feed_fraction':.25,'original_event_interval_s':interval,'original_stage_shifts':original['stage_shifts'],
        'original_recipes':recipes,'scope':'Accept two half steps only; event times/recipes unchanged; local control is not global time or spatial certification.'})
    def checkpoint():
        atomic_json(folder/'restart.json',{'config':cfg,'checkpoint':m.base.checkpoint(),'source_aqueous':{k:a.tolist() for k,a in m.ledger.aqueous.items()},
            'source_solid':{k:{p:a.tolist() for p,a in v.items()} for k,v in m.ledger.solid.items()},'source_export':m.ledger.export.tolist(),
            'source_roundoff':m.ledger.roundoff.tolist(),'accepted_steps':count,'rejected_trials':rejections,'inner_exchange':inner.tolist(),'outer_exchange':outer.tolist()})
    try:
        with gzip.open(folder/'source_ledger.csv.gz','wt',encoding='utf8',newline='') as f:
            writer=None
            for stage,(recipe,shifts) in enumerate(zip(recipes,original['stage_shifts']),1):
                for shift in range(shifts):
                    if m.time_s>0:
                        before_particle=json.dumps([vars(m.surface),*[vars(c) for c in m.cells]],sort_keys=True)
                        donor=chem.initialize({**recipe,'pressure':40.},0,False,domain='feed');before=np.array(m.bulk.amounts)
                        incoming=.25*m.bulk_capacity*np.array(donor.amounts);outgoing=.25*m.bulk_capacity*before;delta=incoming-outgoing
                        m.ledger.feed(.25,donor);m.base.bulk.amounts=(before+delta/m.bulk_capacity).tolist();m.base.export-=delta;m.base.bulk=m.base.chemistry.react(m.base.bulk)
                        if before_particle!=json.dumps([vars(m.surface),*[vars(c) for c in m.cells]],sort_keys=True):raise RuntimeError('feed reset particle')
                        for k,e in enumerate(CHANNELS):feeds.append({'time_s':m.time_s,'stage':stage,'shift':shift+1,'channel':e,'incoming':incoming[k],'outgoing':outgoing[k]})
                    target+=interval;dt=.03125
                    while m.time_s<target-1e-8:
                        accepted=controlled_interval(m,min(dt,target-m.time_s),rtol=rtol,phase_rtol=2*rtol,chemical_atol=chemical_atol)
                        count+=1;rejections+=sum(not t['accepted'] for t in accepted['trials'])
                        for report in accepted['reports']:
                            inner+=report['surface_to_interior_mol'];outer+=report['bulk_to_surface_mol'];maxdrift=max(maxdrift,max(map(abs,report['relative_drift'].values())))
                        records=m.ledger.verify();m.ledger.records.clear()
                        if writer is None:writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader()
                        writer.writerows(records)
                        trace.append({'time_s':m.time_s,'stage':stage,'shift':shift+1,'dt_s':accepted['dt_s'],'max_error_ratio':max(accepted['errors'].values()),'rejected_trials':rejections})
                        dt=accepted['next_dt_s']
                        if count%100==0:
                            checkpoint();write_csv(folder/'trace.csv',trace);write_csv(folder/'feed_ledger.csv',feeds)
                            atomic_json(folder/'progress.json',{'status':'RUNNING','time_s':m.time_s,'accepted':count,'rejected':rejections,'elapsed_s':time.perf_counter()-start})
                            print(f'adaptive stages {rtol}: {count} accepted t={m.time_s:g}s rejected={rejections}',flush=True)
                    checkpoint()
                row,profiles=metrics(m.base,f'stage_{stage}',maxdrift);row['stage']=stage;stages.append(row)
                write_csv(folder/'stages.csv',stages);write_csv(folder/f'stage_{stage}_profiles.csv',profiles)
            write_csv(folder/'trace.csv',trace);write_csv(folder/'feed_ledger.csv',feeds)
            atomic_json(folder/'verification.json',{'status':'EIGHT_STAGES_COMPLETED_GLOBAL_CONVERGENCE_NOT_YET_COMPARED','stages':len(stages),'time_s':m.time_s,
                'accepted_macrosteps':count,'rejected_trials':rejections,'max_relative_drift':maxdrift,'source_residual_mol':(m.ledger.total()-m.ledger.initial).tolist()})
    except BaseException as exc:
        checkpoint();write_csv(folder/'trace.csv',trace);write_csv(folder/'feed_ledger.csv',feeds)
        atomic_json(folder/'failure.json',{'status':'FAILED_NO_FORCED_ACCEPTANCE','error':str(exc),'time_s':m.time_s,'stage':stage,'shift':shift+1,
            'accepted_steps':count,'rejected_trials':rejections,'elapsed_s':time.perf_counter()-start});raise
    finally:m.close();chem.close()
