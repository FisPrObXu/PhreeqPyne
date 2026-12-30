"""Versioned startup representation repair; original V10 remains read-only.

Let u=N-N0 and P=moles of stored solid atoms. The identical chemical input is
c_guess=c0+u-(P_guess-P0), rather than (c0+P0+u)-P_guess. Diffusion of a uniform
constant reference is exactly zero, so Y-ref=T(c0-ref+P0-P) is the same native
BE problem. Subtract small shifted states before re-adding solvent oxygen.
All original nonlinear weights, merit checks and chemical precision remain.
"""
import copy,time,re,math
import numpy as np
from .fe_time import TotalNewtonModel,TotalNewtonFailure,REACTIVE,REACTIVE_COLUMNS
from .fe_time import conserved_equilibrium_derivative,enforce_mineral_buffer_tangents,mineral_event_line_candidates,solve_total_newton_system
from .targeted_p0 import IncompleteChemicalBatch
from .targeted_coupling import MATRIX,PHASES,phase_vector,trial_phase_state
from .linked import CHANNELS,ChemicalState
from .native import IcdrKernelError


def increment_state(base,increment,water,charge):
    a0=np.asarray(base.amounts[:10]);phase=phase_vector(base);solid=phase@MATRIX[:,:10]
    change=np.asarray(increment,dtype=float)
    if np.any(a0+solid+change<0):raise ValueError('Negative total atoms')
    fraction=1.
    for a,d,p in zip(a0,change,solid):
        if a+d<0 and p>0:fraction=min(fraction,.999999*float(np.longdouble(a)+np.longdouble(d)+np.longdouble(p))/p)
    guess=phase*fraction;release=(phase-guess)@MATRIX[:,:10]
    aqueous=np.asarray([math.fsum((a,d,p)) for a,d,p in zip(a0,change,release)])
    if np.any(aqueous<0):raise ValueError('No nonnegative conservative partition')
    return trial_phase_state(base,guess,np.r_[aqueous,charge,water]),fraction


def water_reference(aqueous,surface,phase):
    reference=np.zeros(len(CHANNELS));oxygen=max(1e-3,4*float(max(phase@MATRIX[:,9])))
    for k in (8,9):reference[k]=min(float(min(aqueous[:,k])),float(surface[k]))-oxygen
    if np.any(aqueous-reference<0) or np.any(surface-reference<0):raise ValueError('Invalid purely numerical reference')
    return reference


def waterfree_output(output):
    """Independent aqueous O-H/2 from ALL nonwater SYS species; no precision flag."""
    body='''10 zz = SYS("O", nx, sx$, tx$, mx)
20 so = 0: co = 0
30 FOR ix = 1 TO nx
40 IF tx$(ix) <> "aq" OR sx$(ix) = "H2O" THEN GOTO 70
50 vy = mx(ix) - co
60 vt = so + vy: co = (vt - so) - vy: so = vt
70 NEXT ix
80 zz = SYS("H", nx, sx$, tx$, mx)
90 sh = 0: ch = 0
100 FOR ix = 1 TO nx
110 IF tx$(ix) <> "aq" OR sx$(ix) = "H2O" THEN GOTO 140
120 vy = mx(ix) - ch
130 vt = sh + vy: ch = (vt - sh) - vy: sh = vt
140 NEXT ix
'''
    return output.replace(' -headings ',' -headings startup_nonwater_O_mol_per_reference_kg startup_nonwater_H_mol_per_reference_kg ').replace(
        '10 PUNCH ','200 PUNCH so, sh, ').replace(' -start\n',' -start\n'+body)


def numeric_amounts(state,water_free):
    values=np.asarray(state.amounts).copy()
    if water_free:
        values[9]=math.fsum((state.diagnostics['startup_nonwater_O_mol_per_reference_kg'],
            -.5*state.diagnostics['startup_nonwater_H_mol_per_reference_kg']))
    return values


def physical_amounts(values,water_free):
    result=np.asarray(values).copy()
    if water_free:result[...,9]+=.5*result[...,8]
    return result


def install_phase_double_output(chemistry):
    """Serialize actual EQUI doubles, not rounded DUMP stocks; no solver flag changes.

Initialization retains its original state verbatim. Only ordinary react calls
preserve the already computed native phase stocks with17 significant digits.
"""
    original_read=chemistry._read;original_react=chemistry.react;context={'react':False}
    def read():
        table=chemistry.engine.get_selected_output_array();values=dict(zip(map(str,table[0]),map(float,table[-1]))) if len(table)>1 else {}
        state=original_read()
        if context['react']:
            blocks=re.split(r'(?m)(?=^\s{2}-component\s+)',state.raw)
            for i,block in enumerate(blocks):
                match=re.match(r'\s*-component\s+(\S+)',block)
                if match and match[1] in PHASES:
                    n=values['phase_'+match[1]+'_mol_per_reference_kg']
                    blocks[i],count=re.subn(r'(?m)^(\s*-moles\s+)\S+',lambda m:m[1]+format(n,'.17g'),block,count=1)
                    if count!=1:raise ValueError('Missing mineral stock')
            state.raw=''.join(blocks)
        return state
    def react(state):
        context['react']=True
        try:return original_react(state)
        finally:context['react']=False
    chemistry._read=read;chemistry.react=react


class StartupModel(TotalNewtonModel):
    algorithm='InteriorTotalNewtonBE_V11_Increment_EXPERIMENTAL'
    water_free=False
    conservative_totals=False
    def step(self,dt):
        saved=self.snapshot();history=copy.deepcopy(self.pool.history);mapping=copy.deepcopy(self.pool.last_mapping)
        self.iteration_log=[];self.work_times={'chemistry_s':0.,'native_s':0.,'linear_s':0.,'response_setup_s':0.}
        try:
            qb=self.outer_transport(dt)
            self.bulk=self.chemistry.react(self.bulk);self.surface=self.chemistry.react(self.surface)
            base_surface=copy.deepcopy(self.surface)
            base=copy.deepcopy(self.cells);a0=np.asarray([numeric_amounts(s,self.water_free) for s in base]);ph0=np.asarray([phase_vector(s) for s in base])
            surface_numeric=numeric_amounts(base_surface,self.water_free)
            if self.water_free and np.any(MATRIX[:,8]):raise ValueError('Water-free coordinate currently requires the frozen H-free mineral set')
            old_total=a0[:,:10]+ph0@MATRIX[:,:10]
            expected=(4*np.pi/3)*np.diff(self.faces**3)*self.config['porosity']*self.config['reference_water_density_kg_m3']
            if not np.all(abs(expected-self.capacity)<=64*np.finfo(float).eps*expected):
                raise ValueError('Uniform-reference transform requires the frozen common reference water density')
            reference=water_reference(a0,surface_numeric,ph0)
            self.inner.set_totals(a0-reference);self.inner.set_boundary_finite_bath(surface_numeric-reference,self.surface_capacity,
                self.surface_capacity/self.config["reference_water_density_kg_m3"])
            self.inner.capture_initial_state();self.inner.clear_source_mol();self.inner.step(dt)
            fixed_shift=np.asarray(self.inner.totals());fixed=fixed_shift+reference
            transport_delta=fixed_shift-(a0-reference)
            transported_guess=fixed[:,:10]+ph0@MATRIX[:,:10]
            predictor_surface_shift=np.asarray(self.inner.bath_totals()).copy()
            predictor_surface=predictor_surface_shift+reference
            predictor_q=np.asarray([-self.inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
            if self.water_free:predictor_q[9]+=.5*predictor_q[8]
            self.cells=copy.deepcopy(base);self.surface=base_surface
            inverse,A,bath_response=self._native_response(dt)
            scale=np.maximum(abs(old_total[:,REACTIVE_COLUMNS]),1e-12)
            scale[:,-1]=np.maximum(abs(old_total[:,9]-.5*transported_guess[:,8]),1e-6)
            if self.water_free:scale[:,-1]=np.maximum(abs(old_total[:,9]),1e-6)
            pending=set(range(len(base))) if self.newton_D is None else set()
            retry_same_state=False
            chemistry_calls=0
            def equilibrium(x,indices=None):
                nonlocal chemistry_calls
                increments=transport_delta[:,:10].copy();increments[:,REACTIVE_COLUMNS]=x
                tasks=[]
                for i in (range(len(base)) if indices is None else indices):
                    physical_change=increments[i].copy()
                    if self.water_free:physical_change[9]+=.5*physical_change[8]
                    state,_=increment_state(base[i],physical_change,fixed[i,12],fixed[i,10:12])
                    if self.water_free:
                        release=(ph0[i]-phase_vector(state))@MATRIX
                        state.amounts[9]=math.fsum((.5*state.amounts[8],a0[i,9],increments[i,9],release[9]))
                        if state.amounts[9]<0:raise ValueError('Negative physical O atoms')
                    tasks.append({'kind':'chemical','key':state.domain,'state':vars(state)})
                chemistry_calls+=len(tasks)
                tick=time.perf_counter()
                try:values=self.pool.map(tasks)
                except BaseException as error:raise IncompleteChemicalBatch('Incomplete Newton chemical batch; restart from checkpoint') from error
                self.work_times['chemistry_s']+=time.perf_counter()-tick
                results=[ChemicalState(**v) for v in values]
                if self.conservative_totals:
                    for i,result in zip((range(len(base)) if indices is None else indices),results):
                        release=(ph0[i]-phase_vector(result))@MATRIX[:,:10]
                        target=np.asarray([math.fsum((a,u,p)) for a,u,p in zip(a0[i,:10],increments[i],release)])
                        observed=np.asarray(result.amounts[:10]);error=observed-target
                        # Separate PHREEQC mass-equation check, not the external
                        # Newton weight. Upstream model.cpp check_residuals uses
                        # epsilon*N AND sqrt(N*MIN_TOTAL), active for N>MIN_TOTAL.
                        # MIN_TOTAL=1e-25 mol; this project solves at scale1000.
                        # Never replace species, SI, phase stocks, or RAW.
                        denominator=np.maximum(np.maximum(abs(old_total[i]+increments[i]),abs(target)),1e-99)
                        chemical_limit=np.maximum(1e-12*denominator,np.sqrt(denominator*1e-28))
                        if np.any((abs(error)>chemical_limit)&(denominator>1e-28)):
                            worst=int(np.argmax(abs(error)/denominator))
                            raise TotalNewtonFailure(f'Chemical species sum violates unchanged PHREEQC mass-equation tolerance: cell={i}, element={CHANNELS[worst]}, error={error[worst]:.17g}, scale={denominator[worst]:.17g}')
                        result.diagnostics.update({'startup_species_sum_error_'+e:float(v) for e,v in zip(CHANNELS[:10],error)})
                        if np.any(target<0):raise TotalNewtonFailure('Negative conservative aqueous inventory')
                        result.amounts[:10]=target.tolist()
                return results
            def evaluate(x):
                states=equilibrium(x);aq=np.asarray([numeric_amounts(s,self.water_free) for s in states]);ph=np.asarray([phase_vector(s) for s in states])
                source_per_reference=(ph0-ph)@MATRIX
                # Unconverged Newton residuals may contain negative virtual Y;
                # these are NOT chemical inputs or accepted concentrations.
                # Exact affine native responses permit crossing that artificial
                # line-search barrier without clipping. Final acceptance below
                # always runs the original native positivity/conservation gate
                # and obtains the actually committed native interface flux.
                y_shift=fixed_shift+A@source_per_reference
                y=y_shift+reference
                surface=predictor_surface+bath_response@source_per_reference
                q=predictor_q-self.surface_capacity*(bath_response@source_per_reference)
                defect=y_shift[:,REACTIVE_COLUMNS]-(aq-reference)[:,REACTIVE_COLUMNS]
                if self.conservative_totals:
                    # Y-E = delta_transport-u+(A-I)(P0-P); same equation,
                    # evaluated BEFORE adding small increments to inventories.
                    defect=(transport_delta[:,:10]+(A-np.eye(len(base)))@source_per_reference[:,:10])[:,REACTIVE_COLUMNS]-x
                weight=1e-20*dt/self.config['end_time_s']+1e-4*abs(q[REACTIVE_COLUMNS])
                scores=np.sum(abs(defect)*self.capacity[:,None],axis=0)/weight
                return {'states':states,'aq':aq,'phase':ph,'y':y,'q':q,'defect':defect,'weight':weight,'score':float(max(scores)),
                    'scores':dict(zip(REACTIVE,scores.tolist())),'surface':surface.tolist()}
            # The full native transport predictor includes the nonreactive
            # O/H/solute change, instead of starting far away at the old totals.
            x=transport_delta[:,REACTIVE_COLUMNS].copy();current=evaluate(x);refreshes=0
            for iteration in range(11):
                if self.newton_D is not None and self.newton_active is not None:
                    pending.update(np.flatnonzero(np.any((current['phase']>0)!=self.newton_active,axis=1)).tolist())
                worst=int(np.argmax(abs(current['defect'][:,1])*self.capacity))
                self.last_nonlinear_trial={'unknown_total_increments':x.tolist(),'unknown_totals':(old_total[:,REACTIVE_COLUMNS]+x).tolist(),'chemical_states':[vars(s) for s in current['states']],
                    'native_y':current['y'].tolist(),'native_q':current['q'].tolist(),
                    'waterfree_O_coordinate':self.water_free,'numerical_aqueous':current['aq'].tolist(),
                    'stable_defect':current['defect'].tolist(),
                    'Jacobian':None if self.newton_D is None else self.newton_D.tolist(),
                    'nonlinear_iterate_only_no_time_advance':True}
                self.iteration_log.append({'iteration':iteration,'dt_s':dt,'score':current['score'],
                    'element_error_ratios':current['scores'],'native_Fe_mol':float(current['q'][5]),
                    'chemical_cell_calls':chemistry_calls,'Jacobian_refreshes':refreshes,
                    'worst_Fe_residual_cell':worst,'worst_Fe_residual_mol':float(current['defect'][worst,1]*self.capacity[worst])})
                if current['score']<=1:
                    source=(ph0-current['phase'])@MATRIX*self.capacity[:,None]
                    self.inner.set_totals(a0-reference);self.inner.set_boundary_finite_bath(surface_numeric-reference,self.surface_capacity,
                        self.surface_capacity/self.config['reference_water_density_kg_m3'])
                    self.inner.capture_initial_state();self.inner.set_source_mol(source);tick=time.perf_counter()
                    try:self.inner.step(dt)
                    finally:self.inner.clear_source_mol()
                    self.work_times['native_s']+=time.perf_counter()-tick
                    actual_y_shift=np.asarray(self.inner.totals());actual_y=actual_y_shift+reference;actual_q=np.asarray([-self.inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
                    if self.water_free:actual_q[9]+=.5*actual_q[8]
                    actual_weight=1e-20*dt/self.config['end_time_s']+1e-4*abs(actual_q[REACTIVE_COLUMNS])
                    actual_score=float(np.max(np.sum(abs(actual_y_shift[:,REACTIVE_COLUMNS]-(current['aq']-reference)[:,REACTIVE_COLUMNS])*self.capacity[:,None],axis=0)/actual_weight))
                    if self.conservative_totals:
                        stable_actual=(actual_y_shift-fixed_shift)[:,REACTIVE_COLUMNS]+current['defect']-(A@((ph0-current['phase'])@MATRIX))[:,REACTIVE_COLUMNS]
                        actual_score=float(np.max(np.sum(abs(stable_actual)*self.capacity[:,None],axis=0)/actual_weight))
                    if actual_score>1:raise TotalNewtonFailure('Affine trial passed, but actual native residual did not pass')
                    current['q']=actual_q;current['y']=actual_y;current['surface']=physical_amounts(np.asarray(self.inner.bath_totals())+reference,self.water_free).tolist()
                    self.iteration_log[-1]['actual_native_error_ratio']=actual_score
                    self.cells=current['states'];self.surface.amounts=current['surface']
                    drift={e:(v-self.initial[e])/max(abs(self.initial[e]),1e-25) for e,v in self.inventory().items()}
                    if max(map(abs,drift.values()))>1e-7:raise TotalNewtonFailure('Accepted total-Newton state fails frozen conservation')
                    self.time_s=saved[0]+dt
                    net=(current['y']-a0)*self.capacity[:,None]-(ph0-current['phase'])@MATRIX*self.capacity[:,None]
                    if self.water_free:net[:,9]+=.5*net[:,8]
                    return {'bulk_to_surface_mol':qb.tolist(),'surface_to_interior_mol':current['q'].tolist(),
                        'cell_net_transport_mol':net.tolist(),'relative_drift':drift,'newton_iterations':iteration,
                        'chemical_cell_calls':chemistry_calls,'algorithm':self.algorithm,'work_times':dict(self.work_times)}
                if iteration==10:break  # test the tenth correction before rejecting
                if self.newton_D is None:pending=set(range(len(base)))
                if pending:
                    indices=np.asarray(sorted(pending));refreshes+=1;D=np.empty((len(indices),5,5))
                    hint=inverse@current['defect'];crossings={}
                    for col,k in enumerate(REACTIVE_COLUMNS):
                        h=np.maximum(1e-10,abs(old_total[indices,REACTIVE_COLUMNS[col]]+x[indices,col])*1e-5)
                        if CHANNELS[k]=='O':h[:]=1e-7
                        # One-sided derivative toward the current total-state
                        # correction, rather than always adding material across
                        # a phase-appearance switch. No negative target is used.
                        h*=np.where(hint[indices,col]<0,-1.,1.)
                        physical_total=old_total[indices,REACTIVE_COLUMNS[col]]+x[indices,col]
                        if self.water_free and col==4:physical_total+=.5*fixed[indices,8]
                        invalid=physical_total+h<0
                        h[invalid]=np.maximum(1e-12,abs(h[invalid]))
                        plus=x.copy();plus[indices,col]+=h
                        states_plus=equilibrium(plus,indices)
                        phases_plus=np.asarray([phase_vector(s) for s in states_plus])
                        D[:,:,col]=conserved_equilibrium_derivative(current['phase'][indices],phases_plus,h,col)
                        crossings[CHANNELS[k]]=int(np.count_nonzero(np.any((current['phase'][indices]>0)!=(phases_plus>0),axis=1)))
                    corrected,buffer_check=enforce_mineral_buffer_tangents(D,current['phase'][indices])
                    if self.newton_D is None:self.newton_D=np.empty((len(base),5,5))
                    if self.newton_active is None:self.newton_active=np.zeros_like(current['phase'],dtype=bool)
                    self.newton_D[indices]=corrected;self.newton_active[indices]=current['phase'][indices]>0
                    self.iteration_log[-1]['Jacobian_cells_refreshed']=indices.tolist();pending.clear()
                    self.iteration_log[-1]['FD_phase_switch_cells_by_column']=crossings
                    self.iteration_log[-1]['buffer_tangent_check']=buffer_check
                tick=time.perf_counter();delta=solve_total_newton_system(inverse,self.newton_D,current['defect'],scale)
                self.work_times['linear_s']+=time.perf_counter()-tick;accepted=False
                line_lengths,event=mineral_event_line_candidates(self.newton_D,delta,current['phase'],current['defect'],self.capacity,current['weight'])
                self.iteration_log[-1]['predicted_mineral_event']=event
                for alpha in line_lengths:
                    proposed=x+alpha*delta
                    physical_total=old_total[:,REACTIVE_COLUMNS]+proposed
                    if self.water_free:physical_total[:,-1]+=.5*fixed[:,8]
                    if np.any(physical_total<0):continue
                    try:trial=evaluate(proposed)
                    except IcdrKernelError as error:
                        if error.status==6:continue
                        raise
                    norm=float(np.max(np.sum(abs(trial['defect'])*self.capacity[:,None],axis=0)/current['weight']))
                    if norm<=(1-1e-4*alpha)*current['score'] or trial['score']<=1:
                        dsolid=(trial['phase']-current['phase'])@MATRIX[:,REACTIVE_COLUMNS]
                        da=trial['aq'][:,REACTIVE_COLUMNS]-current['aq'][:,REACTIVE_COLUMNS]
                        dy=trial['y'][:,REACTIVE_COLUMNS]-current['y'][:,REACTIVE_COLUMNS]
                        dn=proposed-x;predicted=np.einsum('nij,nj->ni',self.newton_D,dn)
                        metrics={
                            'native_linear_identity':inverse@dy+dsolid,
                            'equilibrium_total_identity':dn-da-dsolid,
                            'Newton_direction_prediction_error':-inverse@(trial['defect']-current['defect'])-(dn+inverse@predicted-predicted)}
                        self.iteration_log[-1]['direction_audit_L1_mol']={name:dict(zip(REACTIVE,np.sum(abs(value)*self.capacity[:,None],axis=0).tolist())) for name,value in metrics.items()}
                        changed=np.any((current['phase']>0)!=(trial['phase']>0),axis=1)
                        pending.update(np.flatnonzero(changed).tolist())
                        if norm>.1*current['score']:
                            local_error=np.max(abs(dn-dsolid-predicted)*self.capacity[:,None]/current['weight'],axis=1)
                            cutoff=max(.001,.01*float(max(local_error)))
                            pending.update(np.flatnonzero(local_error>cutoff).tolist())
                        x=proposed;current=trial;accepted=True
                        retry_same_state=False
                        self.iteration_log[-1]['line_search_fraction']=alpha
                        self.iteration_log[-1]['next_Jacobian_refresh_cell_count']=len(pending);break
                if not accepted:
                    if retry_same_state:raise TotalNewtonFailure('Total-variable Newton line search failed after fresh Jacobian')
                    pending=set(range(len(base)));retry_same_state=True
            raise TotalNewtonFailure('Bounded total-variable Newton failed; no forced acceptance')
        except BaseException:
            self.inner.clear_source_mol();self.restore(saved);self.pool.history=history;self.pool.last_mapping=mapping
            raise


class WaterFreeStartupModel(StartupModel):
    algorithm='InteriorTotalNewtonBE_V12_WaterFree_EXPERIMENTAL'
    water_free=True


class ConservativeStartupModel(StartupModel):
    """Mass-coordinate equilibrium: retain raw species sums as diagnostics.

    The phase map is the unchanged PHREEQC solve. Its aqueous conserved
    inventory is N-P, while species-sum roundoff is checked independently.
    No nonwater coordinate or new thermodynamic model is used.
    """
    algorithm='InteriorTotalNewtonBE_V13_Conservative_EXPERIMENTAL'
    conservative_totals=True
