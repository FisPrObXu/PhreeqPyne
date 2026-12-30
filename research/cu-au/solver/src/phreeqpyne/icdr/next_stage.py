"""Versioned next-stage calculations; the frozen CFAS path is unchanged."""
from __future__ import annotations
import csv,hashlib,json,os,time,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from .linked import CHANNELS,STOICH,LinkedEquilibriumModel,SavedStateChemistry,phase_amounts
from .cfas_research import spatial_inventory,metrics
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/next_stage_20261110'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(path,data):
    path=Path(path); pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8');os.replace(pending,path)
def write_csv(path,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def run_refinement(job):
    folder=OUT/'p0'/job['name'];folder.mkdir(parents=True,exist_ok=True);os.chdir(folder)
    config=job['config'];original=json.loads((ROOT/config['source']).read_text(encoding='utf-8-sig'))
    database=Path(original['runtime']['database_path']);dll=Path(original['runtime']['dll_path'])
    signature={'job':job,'linked_sha256':digest(ROOT/'src/phreeqpyne/icdr/linked.py'),
        'database_sha256':digest(database),'dll_sha256':digest(dll),'runner_sha256':digest(__file__)}
    final=folder/'result.json'
    if final.exists():
        result=json.loads(final.read_text(encoding='utf8'))
        if result['signature']==signature:return str(final)
        raise ValueError('Existing formal case has different identity; do not overwrite')
    chemistry=SavedStateChemistry(database,dll);model=LinkedEquilibriumModel(chemistry,config,original,**job.get('controls',{}))
    trace=[];snapshots=[];count=0;maxdrift=0.;elapsed=0.
    outer=np.zeros(len(CHANNELS));inner=outer.copy();positive=outer.copy();negative=outer.copy()
    start=time.perf_counter();cpfile=folder/'checkpoint.json'
    try:
        initial=spatial_inventory(model)
        if cpfile.exists():
            saved=json.loads(cpfile.read_text(encoding='utf8'))
            if saved['signature']!=signature:raise ValueError('Resume identity mismatch')
            model.restore_checkpoint(saved['checkpoint']);trace=saved['trace'];count=saved['steps'];maxdrift=saved['max_relative_drift'];elapsed=saved['elapsed_s'];snapshots=saved['snapshots']
            outer=np.array(saved['outer']);inner=np.array(saved['inner']);positive=np.array(saved['positive']);negative=np.array(saved['negative'])
        def save():
            atomic_json(cpfile,{'signature':signature,'checkpoint':model.checkpoint(),'trace':trace,'steps':count,
                'max_relative_drift':maxdrift,'outer':outer.tolist(),'inner':inner.tolist(),'positive':positive.tolist(),
                'negative':negative.tolist(),'elapsed_s':elapsed+time.perf_counter()-start,'snapshots':snapshots})
            atomic_json(folder/'progress.json',{'status':'RUNNING','time_s':model.time_s,'target_time_s':config['end_time_s'],
                'steps':count,'elapsed_s':elapsed+time.perf_counter()-start,'max_relative_drift':maxdrift})
        while model.time_s<config['end_time_s']-1e-10:
            dt=min(config['dt_s'],config['time_growth_fraction']*(model.time_s+config['time_offset_s']),config['end_time_s']-model.time_s)
            before=model.time_s;report=model.step(dt);count+=1
            outer+=report['bulk_to_surface_mol'];inner+=report['surface_to_interior_mol']
            positive+=np.maximum(report['surface_to_interior_mol'],0);negative+=np.minimum(report['surface_to_interior_mol'],0)
            maxdrift=max(maxdrift,max(map(abs,report['relative_drift'].values())))
            r={'time_s':model.time_s,'dt_s':dt,'surface_pH':model.surface.diagnostics['pH'],'surface_pe':model.surface.diagnostics['pe']}
            for e in ('Cu','Fe','S','Au'):
                k=CHANNELS.index(e);r['surface_aqueous_'+e+'_mol']=model.surface_capacity*model.surface.amounts[k]
                r['cumulative_outer_'+e+'_mol']=outer[k];r['cumulative_inner_'+e+'_mol']=inner[k]
            trace.append(r)
            for point in (.5,1.,5.,10.,20.):
                if before<point<=model.time_s+1e-12:
                    snapshots.extend({'requested_observation_time_s':point,'actual_time_s':model.time_s,**p} for p in spatial_inventory(model))
            if count%100==0:
                save();print(f"{job['name']}: step={count} t={model.time_s:.7g}s drift={maxdrift:.3g}",flush=True)
        row,profiles=metrics(model,job['name'],maxdrift)
        row['elapsed_s']=elapsed+time.perf_counter()-start;row['accepted_steps']=count
        chemistry_rows=[{'cell':i,'inner_radius_m':model.faces[i],'outer_radius_m':model.faces[i+1],
            **{k:c.diagnostics[k] for k in ('pH','pe')}} for i,c in enumerate(model.cells)]
        result={'signature':signature,'metrics':row,'profiles':profiles,'chemistry':chemistry_rows,'trace':trace,
            'initial_profiles':initial,'checkpoint':model.checkpoint(),'cumulative_inner':inner.tolist(),
            'cumulative_outer':outer.tolist(),'positive_inner':positive.tolist(),'negative_inner':negative.tolist()}
        write_csv(folder/'profiles.csv',profiles);write_csv(folder/'chemistry.csv',chemistry_rows)
        write_csv(folder/'trace.csv',trace);write_csv(folder/'snapshots.csv',snapshots)
        atomic_json(final,result);save()
        atomic_json(folder/'progress.json',{'status':'COMPUTATION_COMPLETE_ACCEPTANCE_PENDING','time_s':model.time_s,'steps':count,'elapsed_s':row['elapsed_s']})
        print(f"COMPLETE {job['name']}: {row['elapsed_s']:.1f}s",flush=True)
        return str(final)
    except BaseException as exc:
        atomic_json(folder/'failure.json',{'type':type(exc).__name__,'message':str(exc),'time_s':model.time_s,'steps':count})
        raise
    finally:model.close();chemistry.close()
def p0_suite(workers=3):
    protocol=json.loads((ROOT/'cases/cfas/next_stage_20261110.json').read_text(encoding='utf8'))
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(run_refinement,j):j['name'] for j in protocol['cases']}
        for future in as_completed(pending):print('SAVED',future.result(),flush=True)
