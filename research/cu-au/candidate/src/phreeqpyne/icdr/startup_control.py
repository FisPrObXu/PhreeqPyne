"""Experimental external time control for unchanged V14 coupled BE steps.

Local estimator settings are declared before the physical experiment. They
are stricter than the formal2%/5%,1e-18mol and0.001 criteria and do not
certify accumulated time error. Independent actual-grid1/2/4 tests remain
mandatory. Internal pH/pe and front locations are diagnostic only.
"""
import copy,math
import numpy as np
from .adaptive_control import observe
from .fe_time import TotalNewtonFailure
from .native import IcdrKernelError
from .targeted_p0 import Fe_exchange_error,state_fingerprint

POLICY={'name':'V14StartupTimeControlV1','state_absolute_mol':1e-20,
    'element_rtol':.005,'mineral_rtol':.005,'bulk_surface_pH_pe_atol':.00025,
    'Fe_exchange_rtol':.005,'Fe_exchange_global_absolute_budget_mol':1e-18,
    'maximum_trials':12,'practical_macro_floor_s':2e-5,
    'accepted_state':'two actual V14 physical half steps',
    'maximum_macro_dt':'unchanged config dt_s; no historical growth cap',
    'internal_pH_pe_and_fronts':'DIAGNOSTIC_ONLY'}


class StartupTimeFailure(RuntimeError):
    def __init__(self,message,trials):super().__init__(message);self.trials=trials


def error_components(coarse,fine,whole,halves,record,*,dt,start_time,horizon):
    scores={};diagnostics={};absolute=POLICY['state_absolute_mol']
    fields={k:(a,fine[k]) for k,a in coarse.items() if k.startswith(('aq_','total_','phase_'))}
    for e in ('Cu','Fe','S','Au'):
        if 'total_'+e in coarse:
            fields['solid_'+e]=(coarse['total_'+e]-coarse['aq_'+e],fine['total_'+e]-fine['aq_'+e])
    for key,(a,b) in fields.items():
        rtol=POLICY['mineral_rtol'] if key.startswith('phase_') else POLICY['element_rtol']
        scores[key+'_L1']=float(sum(abs(a-b))/(absolute+rtol*sum(abs(b))))
        scores[key+'_local_max']=float(max(abs(a-b)/(absolute+rtol*abs(b))))
    for key in ('pH','pe'):
        scores['bulk_surface_'+key]=float(max(abs(coarse[key][:2]-fine[key][:2]))/POLICY['bulk_surface_pH_pe_atol'])
        diagnostics['internal_'+key+'_max_absolute_difference']=float(max(abs(coarse[key][2:]-fine[key][2:]))) if len(fine[key])>2 else 0.
    for key in ('bulk_to_surface_mol','surface_to_interior_mol'):
        a=np.asarray(whole[key]);b=sum(np.asarray(r[key]) for r in halves)
        for e,k in (('Cu',4),('Fe',5),('S',6),('Au',7)):
            scores[key+'_'+e]=float(abs(a[k]-b[k])/(absolute+POLICY['element_rtol']*abs(b[k])))
    independent,weights=Fe_exchange_error(whole,halves,record['cumulative_inner'][5],origin_Q=0.,
        rtol=POLICY['Fe_exchange_rtol'],dt_s=dt,horizon_s=horizon,elapsed_since_origin_s=start_time+dt)
    scores.update(independent)
    return scores,diagnostics,weights


def controlled_interval(model,record,proposed_dt,*,on_trial=None,observer=observe,minimum_macro_dt=None):
    """Evaluate whole and two halves from one full accepted state; no commit.

Only completed numerical failures may be retried. Unexpected chemistry/MPI
exceptions propagate after physical rollback, so callers abort that world.
The caller commits exclusively the returned two physical reports/states.
"""
    start=model.snapshot();history=copy.deepcopy(model.pool.history);mapping=copy.deepcopy(model.pool.last_mapping)
    before_hash=state_fingerprint(model);start_time=model.time_s;source_checkpoint=model.checkpoint()
    dt=min(float(proposed_dt),model.config['dt_s']);trials=[]
    if not math.isfinite(dt) or dt<=0:raise ValueError('Positive bounded proposal required')
    floor=min(dt,POLICY['practical_macro_floor_s']) if minimum_macro_dt is None else minimum_macro_dt
    def reset():
        model.restore(start);model.pool.history=copy.deepcopy(history);model.pool.last_mapping=copy.deepcopy(mapping)
        if state_fingerprint(model)!=before_hash:raise RuntimeError('Time rejection did not restore complete physical/Newton state')
    def step_to(target):
        report=model.step(target-model.time_s)
        if model.time_s!=target:raise RuntimeError('Controlled physical step missed its exact target')
        return {'checkpoint':model.checkpoint(),'report':copy.deepcopy(report),
            'nonlinear_iterations':copy.deepcopy(model.iteration_log),
            'rejected_chemical_trials':copy.deepcopy(getattr(model,'rejected_chemical_trials',[]))}
    try:
        for trial in range(POLICY['maximum_trials']):
            reset();target=start_time+dt;middle=start_time+dt/2;actual_dt=target-start_time
            details={'trial':trial,'source_checkpoint_sha256':before_hash,'source_checkpoint':source_checkpoint,'start_s':start_time,'target_s':target,
                'dt_s':actual_dt,'accepted':False,'physical_half_dt_s':[middle-start_time,target-middle]}
            try:
                whole=step_to(target);details['whole']=whole;before_observe=state_fingerprint(model);coarse=observer(model)
                if before_observe!=state_fingerprint(model):raise RuntimeError('Whole-step observer changed physical state')
                reset();left=step_to(middle);right_start=state_fingerprint(model);right=step_to(target)
                details['left']=left;details['right']=right
                details['right_half_from_complete_left_state']=right_start==state_fingerprint_from_checkpoint(left['checkpoint'])
                if not details['right_half_from_complete_left_state']:raise RuntimeError('Right half did not inherit the complete left state')
                before_observe=state_fingerprint(model);fine=observer(model)
                if before_observe!=state_fingerprint(model):raise RuntimeError('Time observer changed physical state')
                scores,diagnostics,weights=error_components(coarse,fine,whole['report'],(left['report'],right['report']),record,
                    dt=actual_dt,start_time=start_time,horizon=model.config['end_time_s'])
                dominant=max(scores,key=scores.get);error=scores[dominant]
                if not math.isfinite(error):raise RuntimeError('Nonfinite startup time error')
                details.update(accepted=error<=1,error_ratio=error,dominant=dominant,scores=scores,
                    diagnostic_only=diagnostics,Fe_weights=weights)
                if error<=1:
                    if on_trial:on_trial(details)
                    trials.append({k:v for k,v in details.items() if k not in ('whole','left','right','source_checkpoint')})
                    return {'frames':[left,right],'trials':trials,'dt_s':actual_dt,'source_checkpoint':source_checkpoint,
                        'source_pool_history':history,'source_pool_mapping':mapping,
                        'next_dt_s':min(model.config['dt_s'],actual_dt*min(2.,.9/math.sqrt(max(error,1e-12))))}
                reset();details['complete_rejected_state_rollback_exact']=True
                if on_trial:on_trial(details)
                trials.append({k:v for k,v in details.items() if k not in ('whole','left','right','source_checkpoint')})
                dt*=max(.1,.8/math.sqrt(error))
            except (TotalNewtonFailure,IcdrKernelError) as error:
                if isinstance(error,IcdrKernelError) and error.status!=6:raise
                details.update(numerical_failure=repr(error),nonlinear_iterations=copy.deepcopy(model.iteration_log),
                    last_nonlinear_trial=copy.deepcopy(getattr(model,'last_nonlinear_trial',None)))
                reset();details['complete_rejected_state_rollback_exact']=True
                if on_trial:on_trial(details)
                trials.append({k:v for k,v in details.items() if k not in ('whole','left','right','source_checkpoint')});dt*=.5
            except BaseException as error:
                details.update(fatal_error=repr(error),state_at_fatal_failure=model.checkpoint(),
                    last_nonlinear_trial=copy.deepcopy(getattr(model,'last_nonlinear_trial',None)),
                    do_not_reuse_incomplete_MPI_world=True)
                reset();details['complete_source_rollback_exact']=True
                if on_trial:on_trial(details)
                raise
            if dt<floor:raise StartupTimeFailure('Practical time-step floor reached; return to diagnosis without forced acceptance',trials)
        raise StartupTimeFailure('Bounded time trial budget exhausted',trials)
    except BaseException:reset();raise


def state_fingerprint_from_checkpoint(checkpoint):
    import hashlib,json
    return hashlib.sha256(json.dumps(checkpoint,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def commit_accepted(model,record,accepted):
    """Commit each real half, preserving signed flux reversals and actual dt."""
    from .targeted_p0 import book_report
    before=copy.deepcopy(record);previous=accepted['source_checkpoint']['time_s']
    if model.checkpoint()!=accepted['frames'][-1]['checkpoint']:raise ValueError('Not at the complete accepted fine state')
    try:
        for frame in accepted['frames']:
            cp=frame['checkpoint'];model.restore_checkpoint(cp)
            book_report(model,record,frame['report'],cp['time_s']-previous);previous=cp['time_s']
        record['time_control_macro_steps']=record.get('time_control_macro_steps',0)+1
        record['time_control_rejected_trials']=record.get('time_control_rejected_trials',0)+sum(not t['accepted'] for t in accepted['trials'])
    except BaseException:
        model.restore_checkpoint(accepted['source_checkpoint']);record.clear();record.update(before)
        model.pool.history=copy.deepcopy(accepted['source_pool_history']);model.pool.last_mapping=copy.deepcopy(accepted['source_pool_mapping']);raise


def checkpoint_frame(model,record,pool,next_dt):
    from .mpi_cfas import frame
    payload=frame(model,record,pool);ctrl=payload['time_controller']
    ctrl.update(frozen_reference_next_dt_s=ctrl['next_dt_s'],mode=POLICY['name'],parameters=copy.deepcopy(POLICY),
        next_dt_s=next_dt,rejected_steps=record.get('time_control_rejected_trials',0),
        budget_horizon_s=model.config['end_time_s'],origin_time_s=0.,origin_Q_Fe_mol=0.)
    return payload


def restore_frame(model,payload,pool):
    from .mpi_cfas import restore_frame as restore_global
    ctrl=payload['time_controller']
    if ctrl['mode']!=POLICY['name'] or ctrl['parameters']!=POLICY or ctrl['budget_horizon_s']!=model.config['end_time_s']:
        raise ValueError('Different startup time control policy')
    if not math.isfinite(ctrl['next_dt_s']) or not 0<ctrl['next_dt_s']<=model.config['dt_s']:
        raise ValueError('Invalid accepted next proposal')
    compatible=copy.deepcopy(payload);compatible['time_controller']['next_dt_s']=ctrl['frozen_reference_next_dt_s']
    record=restore_global(model,compatible,pool)
    pool.last_mapping=copy.deepcopy(payload['mpi']['last_completed_assignment'])
    return record
