"""Disabled Fe time-integration experiments; frozen chemistry/MPI stay unchanged.

P is an instantaneous equilibrium projection, not a reaction-time flow. The
native T operators are backward-Euler diffusion. No method here is labelled
second order simply because it contains two half transport intervals.
"""
import copy
import re
import time
import numpy as np
from .linked import ChemicalState,CHANNELS,ELEMENTS,STOICH
from .mpi_cfas import MPILinkedModel
from .native import SphericalDiffusion,IcdrKernelError
from .targeted_coupling import PHASES,MATRIX,phase_vector,trial_phase_state
from .targeted_p0 import IncompleteChemicalBatch
from .targeted_p0 import book_report,state_fingerprint,interior_ledger

REACTIVE=('Cu','Fe','S','Au','O')
REACTIVE_COLUMNS=np.asarray([CHANNELS.index(e) for e in REACTIVE])


class TotalNewtonFailure(RuntimeError):
    """Completed chemical batches, but no acceptable nonlinear solution."""

FE_SPECIES=('Fe+2','Fe+3','FeCl+','FeCl+2','FeCl2','FeCl2+','FeOH+','FeOH+2',
            'FeO','FeO+','HFeO2','HFeO2-','Fe(OH)4-','Fe(HS)2','FeSO4','FeSO4+',
            'FeH2PO4+','FeH2PO4+2','FeHPO4','FeHPO4+','FePO4-','FeHSO4+',
            'FeHSO4+2','Fe2(OH)2+4','Fe(CO3)2-','Fe(CO3)2-2','FeCO3+',
            'FeCO3','FeCO3OH-','FeHCO3+')


def extra_output(output):
    return output.replace(' -headings ',' -headings '+' '.join('Fe_m_'+s for s in FE_SPECIES)+' ').replace(
        '10 PUNCH ','10 PUNCH '+', '.join(f'MOL("{s}")' for s in FE_SPECIES)+', ')


def raw_amounts(raw):
    """Read the actual serialized input, not a reconstructed CSV state."""
    values={};totals={};section=None
    for line in raw.split('EQUILIBRIUM_PHASES_RAW')[0].splitlines():
        words=line.split()
        if not words:continue
        if words[0].startswith('-'):
            section=words[0]
            if len(words)==2:
                try:values[section]=float(words[1])
                except ValueError:pass
        elif section=='-totals' and len(words)==2:
            base=words[0].split('(')[0]
            if base in ELEMENTS:totals[base]=totals.get(base,0.)+float(words[1])
    cb=values['-cb']
    return [totals.get(e,0.) for e in ELEMENTS]+[values['-total_h'],values['-total_o'],max(cb,0.),max(-cb,0.),values['-mass_water']]


def install_raw_diagnostic(chemistry):
    """Only tagged diagnostic tasks omit MODIFY; canonical engine resets remain.

This is a RAW-restoration comparison, not live-engine inheritance: the old
historical engine's memory is no longer available. Untagged chemistry calls
use the identical original method and exact input strings.
"""
    original_react=chemistry.react;original_run=chemistry.engine.run_string
    active={'direct':False}
    def command(text):
        if active['direct'] and 'SOLUTION_MODIFY 1\n' in text:
            text,count=re.subn(r'SOLUTION_MODIFY 1\n.*?(?=RUN_CELLS\n)','',text,flags=re.S)
            if count!=1:raise ValueError('Direct RAW diagnostic expected exactly one MODIFY block')
        return original_run(text)
    def react(state):
        direct=state.domain.startswith('rawdirect/')
        active['direct']=direct
        try:return original_react(state)
        finally:active['direct']=False
    chemistry.engine.run_string=command;chemistry.react=react


class OperatorModel(MPILinkedModel):
    """Explicitly defined projections around unchanged native T subproblems."""
    def __init__(self,*args,method='legacy',**kwargs):
        super().__init__(*args,**kwargs);self.method=method
        if self.fixed_bulk or not self.interior_feedback or self.surface_inactive or self.interior_inactive:
            raise ValueError('Experiments require unchanged full finite-bath CFAS')
        self.last_unprojected=None

    def _react_cells(self,reaction):
        if getattr(self,'capture_chemical_inputs',False):
            self.interior_prechemical=copy.deepcopy(self.cells)
        return super()._react_cells(reaction)

    def project(self,domains='all'):
        states=([self.bulk,self.surface,*self.cells] if domains=='all' else self.cells)
        if getattr(self,'capture_chemical_inputs',False):
            self.interior_prechemical=copy.deepcopy(self.cells)
            self.preprojection_state=self.checkpoint()
        tasks=[{'kind':'chemical','key':s.domain,'state':copy.deepcopy(vars(s))} for s in states]
        result=[ChemicalState(**v) for v in self.pool.map(tasks)]
        if domains=='all':self.bulk,self.surface,*self.cells=result
        else:self.cells=result

    def outer_transport(self,dt):
        self.outer.set_totals([self.surface.amounts])
        self.outer.set_boundary_finite_bath(self.bulk.amounts,self.bulk_capacity,self.bulk_capacity/self.config['reference_water_density_kg_m3'])
        self.outer.capture_initial_state();self.outer.step(dt)
        q=np.asarray([-self.outer.cumulative_out_mol(k) for k in range(len(CHANNELS))])
        self.surface.amounts=self.outer.totals()[0];self.bulk.amounts=self.outer.bath_totals()
        return q

    def inner_transport(self,dt):
        old=np.asarray([s.amounts for s in self.cells])*self.capacity[:,None]
        self.inner.set_totals([s.amounts for s in self.cells])
        self.inner.set_boundary_finite_bath(self.surface.amounts,self.surface_capacity,self.surface_capacity/self.config['reference_water_density_kg_m3'])
        self.inner.capture_initial_state();self.inner.step(dt)
        q=np.asarray([-self.inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
        self.surface.amounts=self.inner.bath_totals()
        for state,amounts in zip(self.cells,self.inner.totals()):state.amounts=amounts
        return q,np.asarray([s.amounts for s in self.cells])*self.capacity[:,None]-old

    def step(self,dt):
        if self.method=='legacy':return super().step(dt)
        saved=self.snapshot();self.last_unprojected=None
        try:
            if self.method=='reverse_full':
                # Exact reversal of the baseline elementary operator sequence.
                self.project('interior');qi,net=self.inner_transport(dt)
                self.surface=self.chemistry.react(self.surface);self.bulk=self.chemistry.react(self.bulk)
                qb=self.outer_transport(dt);self.last_unprojected=self.checkpoint()
            elif self.method in ('reverse_inner','half_inner_projected','endpoint_projected'):
                qb=self.outer_transport(dt)
                self.bulk=self.chemistry.react(self.bulk);self.surface=self.chemistry.react(self.surface)
                if self.method=='reverse_inner':
                    self.project('interior');qi,net=self.inner_transport(dt)
                    self.last_unprojected=self.checkpoint()  # diagnostic only, never accepted
                elif self.method=='half_inner_projected':
                    q1,n1=self.inner_transport(dt/2);self.project('interior')
                    q2,n2=self.inner_transport(dt/2);qi=q1+q2;net=n1+n2
                    self.last_unprojected=self.checkpoint();self.project('all')
                else:
                    qi,net=self.inner_transport(dt);self.project('all')
            elif self.method in ('global_TC','global_half_projected'):
                qb=np.zeros(len(CHANNELS));qi=qb.copy();net=np.zeros((len(self.cells),len(CHANNELS)))
                count=2 if self.method=='global_half_projected' else 1
                for _ in range(count):
                    qb+=self.outer_transport(dt/count);q,n=self.inner_transport(dt/count);qi+=q;net+=n
                    self.project('all')
            else:raise ValueError('Unknown diagnostic integration method: '+self.method)
            inventory=self.inventory();drift={e:(inventory[e]-self.initial[e])/max(abs(self.initial[e]),1e-25) for e in inventory}
            if not all(np.isfinite(list(drift.values()))) or max(map(abs,drift.values()))>1e-7:
                raise RuntimeError('Unchanged whole-inventory conservation rejected experimental step')
            if self.last_unprojected is not None:self.last_unprojected['time_s']=saved[0]+dt
            self.time_s+=dt
            return {'bulk_to_surface_mol':qb.tolist(),'surface_to_interior_mol':qi.tolist(),
                'cell_net_transport_mol':net.tolist(),'relative_drift':drift,
                'diagnostic_unbalanced_endpoint':self.method in ('reverse_inner','reverse_full')}
        except BaseException:self.restore(saved);raise


def feasible_total_state(base,element_totals,water,charge):
    """Encode fixed total atoms as a nonnegative numerical initial partition.

No accepted concentration is clipped. When a transport trial removes more
aqueous material than is initially present, some OLD solid material is
conservatively put into the trial fluid. Every phase remains accessible, no
seed is added, and every target elemental total is unchanged. The resulting
partition is only an initial guess for the original PHREEQC equilibrium.
"""
    target=np.asarray(element_totals,dtype=float)
    if not np.all(np.isfinite(target)) or np.any(target<0):raise ValueError('Negative trial total inventory')
    phase=phase_vector(base);solid=phase@MATRIX[:,:10]
    fraction=1.
    for total,stock in zip(target,solid):
        if stock>0 and total<stock:fraction=min(fraction,.999999*total/stock)
    guess=phase*fraction;aqueous=target-guess@MATRIX[:,:10]
    if np.any(aqueous<0):raise ValueError('No nonnegative conservative trial partition')
    state=trial_phase_state(base,guess,np.r_[aqueous,charge,water])
    return state,fraction


def native_interior_resolvent(model,dt,*,with_response=False):
    """Exact native BE response to unit columns, used ONLY for Newton algebra.

No second transport discretization or geometric coefficient formula exists.
The physical residual and accepted interface flux are evaluated by the
unchanged native kernel; this response matrix supplies its linear inverse.
"""
    n=len(model.cells);s=np.empty((n,n));bath=np.empty(n)
    with SphericalDiffusion(model.faces,[model.config['porosity']]*n,model.capacity,1) as kernel:
        kernel.set_diffusion(model.config['effective_diffusivity_m2_s'])
        for j in range(n):
            values=np.zeros((n,1));values[j,0]=1.
            kernel.set_totals(values);kernel.set_boundary_finite_bath([0.],model.surface_capacity,
                model.surface_capacity/model.config['reference_water_density_kg_m3'])
            kernel.capture_initial_state();kernel.step(dt);s[:,j]=np.asarray(kernel.totals())[:,0];bath[j]=kernel.bath_totals()[0]
    inverse=np.linalg.solve(s,np.eye(n))
    if not np.all(np.isfinite(inverse)) or np.max(abs(s@inverse-np.eye(n)))>1e-9:
        raise RuntimeError('Native response inverse is inaccurate')
    return (inverse,s,bath) if with_response else inverse


def solve_total_newton_system(inverse,D,defect,scale):
    """Small-block NumPy solve; no optional numerical framework is required.

665 unknowns on the133-cell diagnostic grid. Scaling is linear-algebra
conditioning only; nonlinear acceptance still uses actual native fluxes.
"""
    n,k=scale.shape;rhs=inverse@defect/scale
    # The native BE inverse is tridiagonal after eliminating its one finite
    # bath unknown. Use block Thomas, then check/refine against the FULL
    # native response inverse, including its floating-point off-band entries.
    diagonal=np.eye(k)[None,:,:]+(np.diag(inverse)-1)[:,None,None]*D
    diagonal=diagonal*scale[:,None,:]/scale[:,:,None]
    lower=np.zeros_like(diagonal);upper=np.zeros_like(diagonal)
    for i in range(n-1):
        upper[i]=inverse[i,i+1]*D[i+1]*scale[i+1][None,:]/scale[i][:,None]
        lower[i+1]=inverse[i+1,i]*D[i]*scale[i][None,:]/scale[i+1][:,None]
    def band_solve(b):
        u=np.empty_like(upper);d=np.empty_like(b)
        for i in range(n):
            matrix=diagonal[i].copy();right=b[i].copy()
            if i:matrix-=lower[i]@u[i-1];right-=lower[i]@d[i-1]
            try:solved=np.linalg.solve(matrix,np.column_stack([upper[i],right]))
            except np.linalg.LinAlgError as error:raise TotalNewtonFailure('Singular total-inventory Newton block') from error
            u[i]=solved[:,:k];d[i]=solved[:,k]
        for i in range(n-2,-1,-1):d[i]-=u[i]@d[i+1]
        return d
    def action(z):
        dn=z*scale;da=np.einsum('nij,nj->ni',D,dn)
        return (dn+inverse@da-da)/scale
    delta=band_solve(rhs)
    for _ in range(3):
        residual=rhs-action(delta)
        if np.all(np.isfinite(delta)) and np.linalg.norm(residual)<=1e-8*max(np.linalg.norm(rhs),1e-100):return delta*scale
        delta+=band_solve(residual)
    raise TotalNewtonFailure('Inaccurate total-inventory Newton linear solve')


def conserved_equilibrium_derivative(base_phases,plus_phases,h,column):
    """d(aqueous)/d(total) = I - d(stored solid atoms)/d(total).

Computing the oxygen derivative from differences of ~55mol solvent oxygen
can lose the small redox/mineral response. This algebraic conservation identity
avoids that background subtraction; actual residuals still use original
selected-output doubles and original stored phase inventories.
"""
    value=-((plus_phases-base_phases)@MATRIX[:,REACTIVE_COLUMNS])/h[:,None]
    value[:,column]+=1.
    return value


def enforce_mineral_buffer_tangents(D,phases):
    """Existing positive equilibrium minerals are null directions of dE/dN.

Adding an infinitesimal amount of an already present equilibrium mineral
changes only its stock, not the aqueous equilibrium. Independent elemental
finite differences otherwise create a spurious response along this strongly
buffered direction. Project ONLY the approximate Jacobian; physical states,
stocks, chemical solves and the actual residual are untouched.
"""
    result=D.copy();before=0.;after=0.
    for i,stocks in enumerate(phases):
        vectors=MATRIX[stocks>0][:,REACTIVE_COLUMNS]
        if not len(vectors):continue
        _,s,vh=np.linalg.svd(vectors,full_matrices=False)
        rank=int(np.count_nonzero(s>max(s[0],1.)*1e-12));v=vh[:rank]
        before=max(before,float(np.max(abs(D[i]@vectors.T))))
        result[i]=D[i]@(np.eye(5)-v.T@v)
        after=max(after,float(np.max(abs(result[i]@vectors.T))))
    return result,{'maximum_buffer_tangent_defect_before':before,'maximum_buffer_tangent_defect_after':after}


def mineral_event_line_candidates(D,delta,phases,defect,capacity,weight):
    """Add trial lengths bracketing an imminent mineral-exhaustion kink.

These are Newton line lengths, NOT physical time steps. No phase is manually
removed. Original PHREEQC and the unchanged merit check decide every trial.
"""
    local=np.max(abs(defect)*capacity[:,None]/weight,axis=1)
    significant=np.argsort(local)[-8:];events=[]
    da=np.einsum('nij,nj->ni',D,delta)
    for i in significant:
        active=phases[i]>0
        if not np.any(active):continue
        amounts=np.linalg.lstsq(MATRIX[active][:,REACTIVE_COLUMNS].T,delta[i]-da[i],rcond=1e-12)[0]
        for k,change in zip(np.flatnonzero(active),amounts):
            if change>=0:continue
            alpha=float(phases[i,k]/(-change))
            if 1e-10<alpha<1:events.append({'cell':int(i),'phase':PHASES[k],'predicted_exhaustion_fraction':alpha})
    if not events:return [1.,*(.5**j for j in range(1,9))],None
    event=min(events,key=lambda e:e['predicted_exhaustion_fraction']);alpha=event['predicted_exhaustion_fraction']
    return list(dict.fromkeys([1.,min(1.,1.0001*alpha),.9999*alpha,*(.5**j for j in range(1,9))])),event


class NativeResponseFamily:
    """Native-derived resolvents for changing dt, without repeated dense LU.

Reference unit responses include the finite Surface bath. The generator is
inferred once from the SAME native BE kernel, not a duplicate flux formula.
Each final physical step still runs the original native kernel and flux gate.
"""
    def __init__(self,model):
        n=len(model.cells);self.reference_dt_s=.001;R=np.empty((n+1,n+1))
        with SphericalDiffusion(model.faces,[model.config['porosity']]*n,model.capacity,1) as kernel:
            kernel.set_diffusion(model.config['effective_diffusivity_m2_s'])
            for j in range(n+1):
                values=np.zeros((n,1))
                if j<n:values[j,0]=1.
                kernel.set_totals(values);kernel.set_boundary_finite_bath([1. if j==n else 0.],model.surface_capacity,
                    model.surface_capacity/model.config['reference_water_density_kg_m3'])
                kernel.capture_initial_state();kernel.step(self.reference_dt_s)
                R[:n,j]=np.asarray(kernel.totals())[:,0];R[n,j]=kernel.bath_totals()[0]
        M=np.linalg.solve(R,np.eye(n+1));band=np.diag(np.diag(M))+np.diag(np.diag(M,1),1)+np.diag(np.diag(M,-1),-1)
        self.offband_roundoff=float(np.max(abs(M-band)))
        if self.offband_roundoff>1e-10*max(1.,float(np.max(abs(M)))):raise RuntimeError('Native inverse is not the expected tridiagonal operator')
        self.reference_matrix=band

    def at(self,dt):
        n=len(self.reference_matrix);M=np.eye(n)+(dt/self.reference_dt_s)*(self.reference_matrix-np.eye(n))
        diagonal=np.diag(M).copy();upper=np.diag(M,1);lower=np.diag(M,-1);rhs=np.eye(n)
        for i in range(1,n):
            factor=lower[i-1]/diagonal[i-1];diagonal[i]-=factor*upper[i-1];rhs[i]-=factor*rhs[i-1]
        rhs[-1]/=diagonal[-1]
        for i in range(n-2,-1,-1):rhs[i]=(rhs[i]-upper[i]*rhs[i+1])/diagonal[i]
        interior_inverse=M[:-1,:-1]-np.outer(M[:-1,-1],M[-1,:-1])/M[-1,-1]
        return interior_inverse,rhs[:-1,:-1],rhs[-1,:-1]


def advance_joint_interval(model,record,endpoint,*,minimum_physical_dt_s=1e-5,calls=None,path='parent'):
    """Joint BE with dyadic subdivision ONLY after nonlinear solve rejection.

This is scheme B. Time error is assessed by independent1/2/4 window runs,
not certified by this helper. No accepted chemistry region is skipped. A
failed composite interval restores both the full state and cumulative ledger.
"""
    saved=model.snapshot();saved_record=copy.deepcopy(record)
    history=copy.deepcopy(model.pool.history);mapping=copy.deepcopy(model.pool.last_mapping)
    start=model.time_s;dt=endpoint-start;tick=time.perf_counter();before_hash=state_fingerprint(model)
    before=interior_ledger(model);row={'branch':path,'start_time_s':start,'target_time_s':endpoint,'actual_dt_s':dt,
        'before_interior_Fe_total_mol':before['Fe_total_mol'],'before_interior_Fe_aq_mol':before['Fe_aq_mol'],
        'before_interior_Fe_solid_mol':before['Fe_solid_mol']}
    call_start=len(calls) if calls is not None else 0
    if calls is not None:calls.append(row)
    try:
        try:
            report=model.step(dt);book_report(model,record,report,dt)
            after=interior_ledger(model)
            row.update(status='ACCEPTED_PHYSICAL_STEP',native_Fe_mol=report['surface_to_interior_mol'][5],
                after_interior_Fe_total_mol=after['Fe_total_mol'],after_interior_Fe_aq_mol=after['Fe_aq_mol'],
                after_interior_Fe_solid_mol=after['Fe_solid_mol'],
                Fe_boundary_residual_mol=after['Fe_total_mol']-before['Fe_total_mol']-report['surface_to_interior_mol'][5],
                newton_iterations=report['newton_iterations'],chemical_cell_calls=report['chemical_cell_calls'],
                work_times=report['work_times'],maximum_relative_drift=max(map(abs,report['relative_drift'].values())))
            if model.time_s!=endpoint:raise RuntimeError('Joint step did not land exactly on its declared endpoint')
        except (TotalNewtonFailure,IcdrKernelError) as error:
            if isinstance(error,IcdrKernelError) and error.status!=6:raise
            row.update(status='REJECTED_NONLINEAR_TRIAL',failure=repr(error),iterations=copy.deepcopy(model.iteration_log))
            row['complete_failed_step_rollback_exact']=state_fingerprint(model)==before_hash
            row['nonlinear_trial_elapsed_s']=time.perf_counter()-tick
            if not row['complete_failed_step_rollback_exact']:raise RuntimeError('Joint rejection did not restore the complete physical/solver state')
            model.restore(saved);record.clear();record.update(copy.deepcopy(saved_record))
            model.pool.history=copy.deepcopy(history);model.pool.last_mapping=copy.deepcopy(mapping)
            middle=start+dt/2
            if min(middle-start,endpoint-middle)<minimum_physical_dt_s:
                raise TotalNewtonFailure('Joint solver requires persistently impractical substeps; return to diagnosis') from error
            advance_joint_interval(model,record,middle,minimum_physical_dt_s=minimum_physical_dt_s,calls=calls,path=path+'/L')
            advance_joint_interval(model,record,endpoint,minimum_physical_dt_s=minimum_physical_dt_s,calls=calls,path=path+'/R')
            row['resolved_by_nonlinear_subdivision']=True
    except BaseException:
        model.restore(saved);record.clear();record.update(saved_record)
        model.pool.history=history;model.pool.last_mapping=mapping
        if calls is not None:
            for item in calls[call_start:]:
                if item.get('status')=='ACCEPTED_PHYSICAL_STEP':item['rolled_back_with_composite_parent']=True
        raise
    finally:
        row['elapsed_s_including_child_retries']=time.perf_counter()-tick


class TotalNewtonModel(OperatorModel):
    """Same-interval interior equilibrium-buffered backward Euler.

Unknowns: five TOTAL elemental amounts (Cu,Fe,S,Au,O) in each interior
cell. Other elemental totals, H, charge and transport water follow the same
native uncoupled linear channels. Outer transport/chemistry is performed once.
For each N, original PHREEQC gives aqueous E(N) and solid S(N); the native
solve uses old aqueous + paired [old solid - S(N)], giving Y(N).
Residual Y-E=0. With native interior resolvent A and local D=dE/dN,
the equivalent Newton Jacobian is I+(A^-1-I)D. This differs from the failed
phase Picard/Anderson iteration. No new thermodynamic equation is introduced.
"""
    algorithm='InteriorTotalNewtonBE_V10_EXPERIMENTAL'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,method='legacy',**kwargs)
        self.newton_D=None;self.newton_active=None;self.response_cache={};self.iteration_log=[]
        self.response_family=None

    def snapshot(self):
        return (*super().snapshot(),copy.deepcopy(self.newton_D),copy.deepcopy(self.newton_active))

    def restore(self,saved):
        super().restore(saved[:5])
        self.newton_D=copy.deepcopy(saved[5]) if len(saved)>5 else None
        self.newton_active=copy.deepcopy(saved[6]) if len(saved)>6 else None

    def checkpoint(self):
        cp=super().checkpoint()
        cp['experimental_solver_state']={'algorithm':self.algorithm,
            'Jacobian':None if self.newton_D is None else self.newton_D.tolist(),
            'active':None if self.newton_active is None else self.newton_active.tolist()}
        return cp

    def restore_checkpoint(self,cp):
        super().restore_checkpoint(cp)
        state=cp.get('experimental_solver_state')
        if state:
            if state['algorithm']!=self.algorithm:raise ValueError('Different experimental solver version')
            self.newton_D=None if state['Jacobian'] is None else np.asarray(state['Jacobian'])
            self.newton_active=None if state['active'] is None else np.asarray(state['active'],dtype=bool)

    def _native_response(self,dt):
        """Cache exact-dt native responses; no chemical state or guess reuse."""
        response=self.response_cache.get(dt)
        if response is None:
            tick=time.perf_counter()
            if self.response_family is None:self.response_family=NativeResponseFamily(self)
            response=self.response_family.at(dt);self.response_cache[dt]=response
            self.work_times['response_setup_s']+=time.perf_counter()-tick
        if len(self.response_cache)>8:self.response_cache={dt:response}
        return response

    def step(self,dt):
        saved=self.snapshot();history=copy.deepcopy(self.pool.history);mapping=copy.deepcopy(self.pool.last_mapping)
        self.iteration_log=[];self.work_times={'chemistry_s':0.,'native_s':0.,'linear_s':0.,'response_setup_s':0.}
        try:
            qb=self.outer_transport(dt)
            self.bulk=self.chemistry.react(self.bulk);self.surface=self.chemistry.react(self.surface)
            base_surface=copy.deepcopy(self.surface)
            base=copy.deepcopy(self.cells);a0=np.asarray([s.amounts for s in base]);ph0=np.asarray([phase_vector(s) for s in base])
            old_total=a0[:,:10]+ph0@MATRIX[:,:10]
            self.inner.clear_source_mol();self.inner_transport(dt)
            fixed=np.asarray([s.amounts for s in self.cells]);transported_guess=fixed[:,:10]+ph0@MATRIX[:,:10]
            predictor_surface=np.asarray(self.surface.amounts).copy()
            predictor_q=np.asarray([-self.inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
            self.cells=copy.deepcopy(base);self.surface=base_surface
            inverse,A,bath_response=self._native_response(dt)
            scale=np.maximum(abs(old_total[:,REACTIVE_COLUMNS]),1e-12)
            scale[:,-1]=np.maximum(abs(old_total[:,9]-.5*transported_guess[:,8]),1e-6)
            pending=set(range(len(base))) if self.newton_D is None else set()
            retry_same_state=False
            chemistry_calls=0
            def equilibrium(x,indices=None):
                nonlocal chemistry_calls
                targets=transported_guess.copy();targets[:,REACTIVE_COLUMNS]=x
                tasks=[]
                for i in (range(len(base)) if indices is None else indices):
                    s,total=base[i],targets[i]
                    state,_=feasible_total_state(s,total,fixed[i,12],fixed[i,10:12])
                    tasks.append({'kind':'chemical','key':s.domain,'state':vars(state)})
                chemistry_calls+=len(tasks)
                tick=time.perf_counter()
                try:values=self.pool.map(tasks)
                except BaseException as error:raise IncompleteChemicalBatch('Incomplete Newton chemical batch; restart from checkpoint') from error
                self.work_times['chemistry_s']+=time.perf_counter()-tick
                return [ChemicalState(**v) for v in values]
            def evaluate(x):
                states=equilibrium(x);aq=np.asarray([s.amounts for s in states]);ph=np.asarray([phase_vector(s) for s in states])
                source_per_reference=(ph0-ph)@MATRIX
                # Unconverged Newton residuals may contain negative virtual Y;
                # these are NOT chemical inputs or accepted concentrations.
                # Exact affine native responses permit crossing that artificial
                # line-search barrier without clipping. Final acceptance below
                # always runs the original native positivity/conservation gate
                # and obtains the actually committed native interface flux.
                y=fixed+A@source_per_reference
                surface=predictor_surface+bath_response@source_per_reference
                q=predictor_q-self.surface_capacity*(bath_response@source_per_reference)
                defect=y[:,REACTIVE_COLUMNS]-aq[:,REACTIVE_COLUMNS]
                weight=1e-20*dt/self.config['end_time_s']+1e-4*abs(q[REACTIVE_COLUMNS])
                scores=np.sum(abs(defect)*self.capacity[:,None],axis=0)/weight
                return {'states':states,'aq':aq,'phase':ph,'y':y,'q':q,'defect':defect,'weight':weight,'score':float(max(scores)),
                    'scores':dict(zip(REACTIVE,scores.tolist())),'surface':surface.tolist()}
            # The full native transport predictor includes the nonreactive
            # O/H/solute change, instead of starting far away at the old totals.
            x=transported_guess[:,REACTIVE_COLUMNS].copy();current=evaluate(x);refreshes=0
            for iteration in range(11):
                if self.newton_D is not None and self.newton_active is not None:
                    pending.update(np.flatnonzero(np.any((current['phase']>0)!=self.newton_active,axis=1)).tolist())
                worst=int(np.argmax(abs(current['defect'][:,1])*self.capacity))
                self.last_nonlinear_trial={'unknown_totals':x.tolist(),'chemical_states':[vars(s) for s in current['states']],
                    'native_y':current['y'].tolist(),'native_q':current['q'].tolist(),
                    'Jacobian':None if self.newton_D is None else self.newton_D.tolist(),
                    'nonlinear_iterate_only_no_time_advance':True}
                self.iteration_log.append({'iteration':iteration,'dt_s':dt,'score':current['score'],
                    'element_error_ratios':current['scores'],'native_Fe_mol':float(current['q'][5]),
                    'chemical_cell_calls':chemistry_calls,'Jacobian_refreshes':refreshes,
                    'worst_Fe_residual_cell':worst,'worst_Fe_residual_mol':float(current['defect'][worst,1]*self.capacity[worst])})
                if current['score']<=1:
                    source=(ph0-current['phase'])@MATRIX*self.capacity[:,None]
                    self.inner.set_totals(a0);self.inner.set_boundary_finite_bath(base_surface.amounts,self.surface_capacity,
                        self.surface_capacity/self.config['reference_water_density_kg_m3'])
                    self.inner.capture_initial_state();self.inner.set_source_mol(source);tick=time.perf_counter()
                    try:self.inner.step(dt)
                    finally:self.inner.clear_source_mol()
                    self.work_times['native_s']+=time.perf_counter()-tick
                    actual_y=np.asarray(self.inner.totals());actual_q=np.asarray([-self.inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
                    actual_weight=1e-20*dt/self.config['end_time_s']+1e-4*abs(actual_q[REACTIVE_COLUMNS])
                    actual_score=float(np.max(np.sum(abs(actual_y[:,REACTIVE_COLUMNS]-current['aq'][:,REACTIVE_COLUMNS])*self.capacity[:,None],axis=0)/actual_weight))
                    if actual_score>1:raise TotalNewtonFailure('Affine trial passed, but actual native residual did not pass')
                    current['q']=actual_q;current['y']=actual_y;current['surface']=self.inner.bath_totals()
                    self.iteration_log[-1]['actual_native_error_ratio']=actual_score
                    self.cells=current['states'];self.surface.amounts=current['surface']
                    drift={e:(v-self.initial[e])/max(abs(self.initial[e]),1e-25) for e,v in self.inventory().items()}
                    if max(map(abs,drift.values()))>1e-7:raise TotalNewtonFailure('Accepted total-Newton state fails frozen conservation')
                    self.time_s=saved[0]+dt
                    net=(current['y']-a0)*self.capacity[:,None]-(ph0-current['phase'])@MATRIX*self.capacity[:,None]
                    return {'bulk_to_surface_mol':qb.tolist(),'surface_to_interior_mol':current['q'].tolist(),
                        'cell_net_transport_mol':net.tolist(),'relative_drift':drift,'newton_iterations':iteration,
                        'chemical_cell_calls':chemistry_calls,'algorithm':self.algorithm,'work_times':dict(self.work_times)}
                if iteration==10:break  # test the tenth correction before rejecting
                if self.newton_D is None:pending=set(range(len(base)))
                if pending:
                    indices=np.asarray(sorted(pending));refreshes+=1;D=np.empty((len(indices),5,5))
                    hint=inverse@current['defect'];crossings={}
                    for col,k in enumerate(REACTIVE_COLUMNS):
                        h=np.maximum(1e-10,abs(x[indices,col])*1e-5)
                        if CHANNELS[k]=='O':h[:]=1e-7
                        # One-sided derivative toward the current total-state
                        # correction, rather than always adding material across
                        # a phase-appearance switch. No negative target is used.
                        h*=np.where(hint[indices,col]<0,-1.,1.)
                        invalid=x[indices,col]+h<0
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
                    if np.any(proposed<0):continue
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
