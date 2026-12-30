"""P0 diagnostic helpers. Historical solver/chemistry/MPI are read-only.

Inventories use transported full-precision aqueous element totals plus all
stored phase amounts, including inaccessible assemblages. Positive flux is
Surface->Interior; mineral reactions are internal transfers, never sources.
"""
import copy
import hashlib
import json
import csv
import re
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from .linked import CHANNELS, STOICH, phase_amounts
from .mpi_cfas import MPILinkedModel,frame,restore_frame,next_dt as frozen_next_dt

diagnostic_phases=lru_cache(maxsize=2048)(phase_amounts)


def region_ledger(states):
    """states is (ChemicalState, initial water capacity in kg) pairs."""
    result = {'Fe_aq_mol': 0., 'Fe_solid_mol': 0., 'H_total_mol': 0., 'O_total_mol': 0.,
              'water_kg': 0., 'charge_eq': 0., 'Fe2_aq_mol_diagnostic': 0., 'Fe3_aq_mol_diagnostic': 0.}
    phases = {p: 0. for p in STOICH}
    for state, weight in states:
        amounts = dict(zip(CHANNELS, state.amounts))
        solid = diagnostic_phases(state.raw)
        result['Fe_aq_mol'] += weight*amounts['Fe']
        result['Fe_solid_mol'] += weight*sum(n*STOICH[p].get('Fe',0) for p,n in solid.items())
        for element in ('H','O'):
            result[element+'_total_mol'] += weight*(amounts[element]+sum(n*STOICH[p].get(element,0) for p,n in solid.items()))
        result['water_kg'] += weight*amounts['water']
        result['charge_eq'] += weight*(amounts['charge_positive']-amounts['charge_negative'])
        for valence in (2,3):
            result[f'Fe{valence}_aq_mol_diagnostic'] += weight*amounts['water']*state.diagnostics[f'Fe{valence}_mol_per_kgw']
        for p,n in solid.items(): phases[p] += weight*n
    result['Fe_total_mol'] = result['Fe_aq_mol']+result['Fe_solid_mol']
    result.update({'phase_'+p+'_mol':n for p,n in phases.items()})
    return result


def interior_ledger(model):
    return region_ledger(zip(model.cells, model.capacity))


def schedule_nodes(reference_trace, start, end=12., subdivision=1, events=(5.,6.,8.,10.,12.)):
    """Subdivide actual accepted intervals AFTER common event truncation."""
    if subdivision not in (1,2,4): raise ValueError('Declared diagnostic subdivisions1,2,4 only')
    original = [start]+[r['time_s'] for r in reference_trace if start<r['time_s']<end]+[end]
    base = sorted(set(original+[e for e in events if start<e<end]))
    out = [base[0]]
    for a,b in zip(base,base[1:]):
        out.extend(a+(b-a)*j/subdivision for j in range(1,subdivision+1))
    if not np.all(np.diff(out)>0): raise ValueError('Nonpositive diagnostic interval')
    if not all(e in out for e in events if start<e<=end): raise ValueError('Missing exact event boundary')
    return out


def book_report(model, record, report, dt):
    """Commit this accepted report; never reconstruct native flux from inventory."""
    record['accepted_steps'] += 1
    for name,key in [('cumulative_outer','bulk_to_surface_mol'),('cumulative_inner','surface_to_interior_mol')]:
        record[name] = (np.asarray(record[name])+report[key]).tolist()
    flux=np.asarray(report['surface_to_interior_mol'])
    record['positive_inner']=(np.asarray(record['positive_inner'])+np.maximum(flux,0)).tolist()
    record['negative_inner']=(np.asarray(record['negative_inner'])+np.minimum(flux,0)).tolist()
    record['max_relative_drift']=max(record['max_relative_drift'],max(map(abs,report['relative_drift'].values())))
    row={'time_s':model.time_s,'dt_s':dt,'surface_pH':model.surface.diagnostics['pH'],'surface_pe':model.surface.diagnostics['pe']}
    for element in ('Cu','Fe','S','Au'):
        i=CHANNELS.index(element)
        row['surface_aqueous_'+element+'_mol']=model.surface_capacity*model.surface.amounts[i]
        row['cumulative_outer_'+element+'_mol']=record['cumulative_outer'][i]
        row['cumulative_inner_'+element+'_mol']=record['cumulative_inner'][i]
    record['trace'].append(row)


def state_fingerprint(model):
    return hashlib.sha256(json.dumps(model.checkpoint(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def scheduled_frame(model,record,pool,nodes,index,seed_metadata):
    result=frame(model,record,pool)
    controller=result['time_controller']
    controller['frozen_reference_next_dt_s']=controller['next_dt_s']
    controller.update(mode='actual_interval_subdivision_v1',schedule_nodes_s=nodes,next_interval_index=index,
                      next_dt_s=nodes[index+1]-model.time_s if index+1<len(nodes) else 0.,seed_metadata=seed_metadata)
    if model.time_s!=nodes[index]:raise ValueError('Checkpoint not on an actual diagnostic interval boundary')
    return result


def restore_scheduled_frame(model,payload,pool,nodes,seed_metadata):
    controller=payload['time_controller'];index=controller['next_interval_index']
    if controller['mode']!='actual_interval_subdivision_v1' or controller['schedule_nodes_s']!=nodes or controller['seed_metadata']!=seed_metadata:
        raise ValueError('Active diagnostic controller identity differs')
    time_s=payload['global_physical_time_s']
    if time_s!=nodes[index] or controller['next_dt_s']!=(nodes[index+1]-time_s if index+1<len(nodes) else 0.):
        raise ValueError('Active diagnostic dt/index not consistent with accepted global time')
    # Reuse all frozen physical/element/water/charge checks; its dt field is
    # explicitly the inactive reference controller, not our active schedule.
    legacy=copy.deepcopy(payload)
    legacy['time_controller']['next_dt_s']=controller['frozen_reference_next_dt_s']
    record=restore_frame(model,legacy,pool)
    return record,index


def Fe_exchange_error(whole,halves,accepted_Q,*,origin_Q=0.,rtol=.005,dt_s,horizon_s,elapsed_since_origin_s):
    """Independent mol-valued Fe quadrature weights; no background Fe stock.

    The existing1e-18mol absolute floor is a global budget, allocated in time
    rather than spent afresh at every local interval. Relative weights use
    actual Fe exchange, never the much larger initial totalFe inventory.
    """
    if dt_s<=0 or horizon_s<=0:raise ValueError('Positive interval and horizon required')
    qwhole=float(whole['surface_to_interior_mol'][5])
    qfine=float(halves[0]['surface_to_interior_mol'][5]+halves[1]['surface_to_interior_mol'][5])
    defect=abs(qwhole-qfine)
    local_weight=1e-18*dt_s/horizon_s+rtol*abs(qfine)
    cumulative_fine=accepted_Q-origin_Q+qfine
    cumulative_weight=1e-18*max(dt_s,elapsed_since_origin_s)/horizon_s+rtol*abs(cumulative_fine)
    return {'Fe_native_increment_independent':defect/local_weight,
            'Fe_cumulative_exchange_independent':defect/cumulative_weight}, {
            'whole_Fe_mol':qwhole,'two_half_Fe_mol':qfine,'defect_Fe_mol':defect,
            'increment_weight_mol':local_weight,'cumulative_weight_mol':cumulative_weight,
            'cumulative_fine_Fe_mol':cumulative_fine,'absolute_budget_mol':1e-18,'budget_horizon_s':horizon_s}


class IncompleteChemicalBatch(RuntimeError):
    """Never retry an MPI map failure with potentially pending old replies."""


class FeControlFailure(RuntimeError):
    def __init__(self,message,trials):
        super().__init__(message);self.trials=copy.deepcopy(trials)


def controlled_Fe_interval(model,record,proposed_dt,*,rtol=.005,phase_rtol=.01,chemical_atol=.001,
                           minimum_dt_s=1e-9,origin_Q=0.,origin_time_s=0.):
    """Versioned stricter controller; not enabled on frozen window paths."""
    from .adaptive_control import observe,error_components
    start=model.snapshot();history=copy.deepcopy(model.pool.history);mapping=copy.deepcopy(model.pool.last_mapping)
    start_time=model.time_s;accepted_Q=record['cumulative_inner'][5];dt=float(proposed_dt);trials=[]
    if not math.isfinite(dt) or dt<=0:raise ValueError('Positive finite dt required')
    if 'dt_s' in model.config:dt=min(dt,frozen_next_dt(model))
    def reset():
        model.restore(start);model.pool.history=copy.deepcopy(history);model.pool.last_mapping=copy.deepcopy(mapping)
    try:
        while True:
            reset()
            try:
                target_time=start_time+dt;middle_time=start_time+dt/2
                actual_dt=target_time-start_time
                if hasattr(model,'stage_trace'):model.stage_trace.branch=f'controlled_trial{len(trials)}/whole'
                whole=model.step(actual_dt)
                if model.time_s!=target_time:raise RuntimeError('Whole interval did not land on its exact target')
                coarse=observe(model)
                reset()
                if hasattr(model,'stage_trace'):model.stage_trace.branch=f'controlled_trial{len(trials)}/half_left'
                left_dt=middle_time-start_time;left=model.step(left_dt);left_end=state_fingerprint(model)
                if model.time_s!=middle_time:raise RuntimeError('Left half failed its exact physical node')
                right_start=state_fingerprint(model)
                if hasattr(model,'stage_trace'):model.stage_trace.branch=f'controlled_trial{len(trials)}/half_right'
                right_dt=target_time-model.time_s;right=model.step(right_dt)
                if model.time_s!=target_time:raise RuntimeError('Right half failed its exact physical node')
                before_observe=state_fingerprint(model);fine=observe(model)
                if state_fingerprint(model)!=before_observe:raise RuntimeError('Read-only observation mutated accepted physical state')
                scores=error_components(coarse,fine,whole,(left,right),rtol=rtol,phase_rtol=phase_rtol,chemical_atol=chemical_atol)
                # Internal pH/pe and resolved-cell fronts remain diagnostics.
                diagnostics={key:value for key,value in scores.items() if key.endswith('_front_cell_displacement')}
                diagnostics.update({'internal_'+key+'_maximum_absolute_difference':float(max(abs(coarse[key][2:]-fine[key][2:])))
                                    for key in ('pH','pe')})
                scores={key:value for key,value in scores.items() if not key.endswith('_front_cell_displacement')}
                for key in ('pH','pe'):
                    scores[key]=float(max(abs(coarse[key][:2]-fine[key][:2]))/chemical_atol)
                independent,weights=Fe_exchange_error(whole,(left,right),accepted_Q,origin_Q=origin_Q,rtol=rtol,dt_s=actual_dt,
                    horizon_s=model.config['end_time_s'],elapsed_since_origin_s=model.time_s-origin_time_s)
                scores.update(independent);dominant=max(scores,key=scores.get);error=scores[dominant]
                if not math.isfinite(error):raise RuntimeError('Nonfinite error estimator')
                trials.append({'dt_s':actual_dt,'proposed_dt_s':dt,'physical_half_step_dt_s':[left_dt,right_dt],
                               'exact_target_time_s':target_time,'error_ratio':error,'dominant':dominant,'accepted':error<=1,
                               'right_half_from_left_complete_state':right_start==left_end,'diagnostic_only':diagnostics,**weights})
                if error<=1:
                    next_proposal=actual_dt*min(2.,.9/math.sqrt(max(error,1e-12)))
                    if 'dt_s' in model.config:next_proposal=min(next_proposal,frozen_next_dt(model))
                    return {'dt_s':actual_dt,'physical_half_step_dt_s':[left_dt,right_dt],
                            'reports':(left,right),'errors':scores,'diagnostic_only':diagnostics,'trials':trials,
                            'next_dt_s':next_proposal,
                            'accepted_fine_state_sha256':state_fingerprint(model),'algorithm':'FeBudgetStepDoublingV1'}
                reset();dt*=max(.1,.8/math.sqrt(error))
            except IncompleteChemicalBatch:
                # Preserve the frozen fatal-MPI-error path. Physical rollback
                # alone cannot consume replies from an incomplete old batch.
                reset();raise
            except Exception as error:
                reset();trials.append({'dt_s':dt,'accepted':False,'trial_failure':repr(error)});dt*=.5
            if dt<minimum_dt_s:raise FeControlFailure('Fe error control exhausted unchanged minimumdt; no forced acceptance',trials)
    except BaseException:reset();raise


def commit_doubled(model,record,accepted):
    """One accepted macro clock; sums both real half-step fluxes and reversals."""
    left,right=accepted['reports'];combined={}
    for key in left:
        combined[key]=right[key] if key=='relative_drift' else (np.asarray(left[key])+np.asarray(right[key])).tolist()
    positive_before=np.asarray(record['positive_inner']);negative_before=np.asarray(record['negative_inner'])
    physical_substeps=record.get('accepted_physical_substeps',record['accepted_steps'])
    book_report(model,record,combined,accepted['dt_s'])
    qleft=np.asarray(left['surface_to_interior_mol']);qright=np.asarray(right['surface_to_interior_mol'])
    record['positive_inner']=(positive_before+np.maximum(qleft,0)+np.maximum(qright,0)).tolist()
    record['negative_inner']=(negative_before+np.minimum(qleft,0)+np.minimum(qright,0)).tolist()
    record['accepted_physical_substeps']=physical_substeps+2
    record['rejected_trials']=record.get('rejected_trials',0)+sum(not row['accepted'] for row in accepted['trials'])
    record['max_relative_drift']=max(record['max_relative_drift'],max(map(abs,left['relative_drift'].values())))
    record['trace'][-1]['accepted_physical_substeps']=2
    if 'physical_half_step_dt_s' in accepted:
        record['trace'][-1]['left_half_dt_s'],record['trace'][-1]['right_half_dt_s']=accepted['physical_half_step_dt_s']


def controlled_frame(model,record,pool,*,next_dt_s,origin_Q,origin_time_s):
    payload=frame(model,record,pool);controller=payload['time_controller']
    controller.update(frozen_reference_next_dt_s=controller['next_dt_s'],mode='FeBudgetStepDoublingV1',
        next_dt_s=next_dt_s,rejected_steps=record.get('rejected_trials',0),origin_Q_Fe_mol=origin_Q,
        origin_time_s=origin_time_s,absolute_global_budget_mol=1e-18,budget_horizon_s=model.config['end_time_s'],
        rtol=.005,phase_rtol=.01,bulk_surface_chemical_atol=.001,minimum_dt_s=1e-9,
        upper_dt_rule='unchanged frozen growth/cap evaluated at accepted time',
        accepted_state='two complete physical half steps; cumulative flux sums the same two reports')
    return payload


def restore_controlled_frame(model,payload,pool):
    controller=payload['time_controller']
    expected={'mode':'FeBudgetStepDoublingV1','absolute_global_budget_mol':1e-18,'rtol':.005,'phase_rtol':.01,
              'upper_dt_rule':'unchanged frozen growth/cap evaluated at accepted time',
              'bulk_surface_chemical_atol':.001,'minimum_dt_s':1e-9,'budget_horizon_s':model.config['end_time_s']}
    if any(controller.get(k)!=v for k,v in expected.items()):raise ValueError('Fe control checkpoint settings differ')
    terminal=payload['global_physical_time_s']==model.config['end_time_s']
    if not math.isfinite(controller['next_dt_s']) or controller['next_dt_s']<0 or (controller['next_dt_s']==0 and not terminal):
        raise ValueError('Invalid controlled next dt')
    if controller['origin_time_s']>payload['global_physical_time_s']:raise ValueError('Fe budget origin is in the future')
    legacy=copy.deepcopy(payload);legacy['time_controller']['next_dt_s']=controller['frozen_reference_next_dt_s']
    return restore_frame(model,legacy,pool)


class CommandAudit:
    """Delegate each unchanged string to the same persistent engine instance."""
    def __init__(self,chemistry,path):
        self.path=Path(path);self.counts=Counter();self.examples={};self.context='initialization_or_direct_probe'
        engine=chemistry.engine;actual=engine.run_string
        def observed(command):
            keywords=re.findall(r'(?m)^\s*(RUN_CELLS|SOLUTION_MODIFY|MIX|REACTION|KINETICS|SOLUTION_RAW|EQUILIBRIUM_PHASES_RAW|SELECTED_OUTPUT|KNOBS|DUMP|DELETE)\b',command)
            self.counts.update(keywords)
            kind='seed' if 'SOLUTION 999' in command else 'physical' if 'RUN_CELLS' in command else 'dump' if command.lstrip().startswith('DUMP') else 'setup'
            domain=getattr(chemistry,'domain','unknown')
            if domain.startswith('cell_'):domain='interior'
            key=self.context+'/'+kind+'/'+domain
            if key not in self.examples:self.examples[key]={'sha256':hashlib.sha256(command.encode()).hexdigest(),'keywords':keywords,'exact_input':command}
            return actual(command)
        engine.run_string=observed
    def save(self):
        self.path.write_text(json.dumps({'actual_keyword_counts':dict(self.counts),'first_exact_inputs':self.examples,
            'high_precision_toggled_for_diagnostics':False,'extra_calls_introduced_by_observer':0,
            'frozen_declared_startup_KNOBS':{'convergence_tolerance':1e-14,'iterations':200},
            'existing_high_precision_input':True,
            'source_semantics_note':'Official same-version read.cpp:5156 high_precision=true sets convergence_tolerance=1e-12; no runtime getter claimed.'},indent=2),'utf8')


class StageTrace:
    """Record partial-step inventories without running extra equilibrium.

Transport does not define a fresh equilibrium pH/pe or Fe redox split. Such
fields are explicitly labelled old equilibrium estimates at transport stages.
"""
    def __init__(self,path,append=False):
        path=Path(path);self.previous_fields=None
        if append and path.exists():
            with path.open(newline='',encoding='utf8') as stream:self.previous_fields=next(csv.reader(stream),None)
        self.stream=path.open('a' if append else 'w',newline='',encoding='utf8');self.writer=None
        self.active=False;self.branch='scheduled';self.dt=0.;self.model=None;self.trial=0
    def emit(self,stage,*,bulk=None,surface=None,cells=None,native_Fe=0.,fresh=False):
        if not self.active:return
        m=self.model;b=bulk or m.bulk;s=surface or m.surface;inside=cells or m.cells
        groups=[('bulk',[(b,m.bulk_capacity)]),('surface',[(s,m.surface_capacity)]),('interior',list(zip(inside,m.capacity)))]
        for name,states in groups:
            ledger=region_ledger(states)
            row={'trial':self.trial,'branch':self.branch,'stage':stage,'physical_time_at_stage_s':m.time_s,
                 'actual_step_dt_s':self.dt,'domain':name,'native_inward_Fe_this_transport_mol':native_Fe,
                 'diagnostic_semantics':'fresh where chemical reaction just completed; otherwise last equilibrium estimate, not new transported-fluid speciation',
                 'chemical_diagnostics_fresh_for_this_stage':fresh and (stage==name+'_reaction' or (stage=='interior_reaction' and name=='interior')),'pH_saved':states[0][0].diagnostics['pH'] if len(states)==1 else None,
                 'pe_saved':states[0][0].diagnostics['pe'] if len(states)==1 else None,
                 'surface_Fe_reference_mol_kg':s.amounts[5],'rim_Fe_reference_mol_kg':inside[-1].amounts[5],
                 'surface_minus_rim_Fe_reference_mol_kg':s.amounts[5]-inside[-1].amounts[5],
                 'surface_Fe_actual_mol_kgw':s.amounts[5]/s.amounts[-1],
                 'rim_Fe_actual_mol_kgw':inside[-1].amounts[5]/inside[-1].amounts[-1],
                 'surface_minus_rim_transport_Fe_gradient_mol_reference_kg_m':(s.amounts[5]-inside[-1].amounts[5])/(m.faces[-1]-m.centroids[-1]),
                 'surface_pH_saved':s.diagnostics['pH'],'surface_pe_saved':s.diagnostics['pe'],
                 'rim_pH_saved':inside[-1].diagnostics['pH'],'rim_pe_saved':inside[-1].diagnostics['pe'],**ledger}
            row['rim_charge_solver_residual_eq_per_reference_kg_saved']=inside[-1].diagnostics.get('charge_solver_residual_eq_per_reference_kg')
            row['surface_charge_solver_residual_eq_per_reference_kg_saved']=s.diagnostics.get('charge_solver_residual_eq_per_reference_kg')
            for phase in STOICH:
                row['SI_'+phase+'_saved']=states[0][0].diagnostics['SI_'+phase] if len(states)==1 else None
                row['rim_SI_'+phase+'_saved']=inside[-1].diagnostics['SI_'+phase]
            if self.writer is None:
                if self.previous_fields and self.previous_fields!=list(row):raise ValueError('Diagnostic stage schema changed across resume')
                self.writer=csv.DictWriter(self.stream,fieldnames=list(row))
                if not self.previous_fields:self.writer.writeheader()
            self.writer.writerow(row)
    def close(self):self.stream.close()


class NativeStageProbe:
    def __init__(self,actual,model,which):self.actual,self.model,self.which=actual,model,which
    def __getattr__(self,name):return getattr(self.actual,name)
    def step(self,dt):
        self.actual.step(dt)
        m=self.model;kwargs={};q=-self.actual.cumulative_out_mol(5)
        if self.which=='outer':
            bulk=copy.copy(m.bulk);bulk.amounts=self.actual.bath_totals()
            surface=copy.copy(m.surface);surface.amounts=self.actual.totals()[0]
            kwargs={'bulk':bulk,'surface':surface}
        else:
            surface=copy.copy(m.surface);surface.amounts=self.actual.bath_totals()
            inside=[]
            for state,amounts in zip(m.cells,self.actual.totals()):
                new=copy.copy(state);new.amounts=amounts;inside.append(new)
            kwargs={'surface':surface,'cells':inside}
        m.stage_trace.emit(self.which+'_transport',native_Fe=q,**kwargs)


class DiagnosticModel(MPILinkedModel):
    """Observer only: delegates original step and every native/chemical call."""
    def __init__(self,pool,*args,stage_trace,**kwargs):
        super().__init__(pool,*args,**kwargs)
        self.stage_trace=stage_trace;stage_trace.model=self
        self.inner=NativeStageProbe(self.inner,self,'inner');self.outer=NativeStageProbe(self.outer,self,'outer')
        chemistry=self.chemistry;actual_react=chemistry.react
        def observed(state):
            result=actual_react(state)
            if state.domain in ('bulk','surface'):
                stage_trace.emit(state.domain+'_reaction',**{state.domain:result},fresh=True)
            return result
        chemistry.react=observed
    def _react_cells(self,reaction):
        try:result=super()._react_cells(reaction)
        except Exception as error:raise IncompleteChemicalBatch('MPI chemistry batch incomplete; restart from global checkpoint') from error
        self.stage_trace.emit('interior_reaction',cells=result,fresh=True)
        return result
    def step(self,dt):
        trace=self.stage_trace;trace.dt=dt;trace.trial+=1;trace.active=True
        if hasattr(self.pool,'command_audit'):
            self.pool.command_audit.context=trace.branch.split('/')[0]+f'/time_bin_{int(self.time_s)}s'
        try:
            trace.emit('accepted_start');result=super().step(dt)
            trace.emit('whole_step_commit',native_Fe=result['surface_to_interior_mol'][5])
            return result
        except BaseException:
            trace.emit('restored_after_failure')
            raise
        finally:trace.active=False
