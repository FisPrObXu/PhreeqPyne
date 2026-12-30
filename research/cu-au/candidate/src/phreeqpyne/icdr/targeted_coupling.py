"""Experimental finite inner coupling, disabled on all frozen P0/window paths.

Each trial solves the SAME interval from the SAME old aqueous/solid inventory.
The existing native source RHS is a paired solid-to-aqueous redistribution,
not an external source. No repeated supply, kinetics, or physical time advance.
This is an implicit fixed-point experiment, not a claim of second order.
"""
import copy
import re
import numpy as np
from .linked import CHANNELS,STOICH,phase_amounts,split_phase_blocks
from .mpi_cfas import MPILinkedModel
from .targeted_p0 import IncompleteChemicalBatch
from .native import IcdrKernelError

PHASES=tuple(STOICH)
MATRIX=np.asarray([[STOICH[p].get(e,0) for e in CHANNELS] for p in PHASES],dtype=float)


def phase_vector(state):
    values=phase_amounts(state.raw)
    if set(values)!=set(PHASES):raise ValueError('Experiment requires the unchanged full phase set')
    return np.asarray([values[p] for p in PHASES])


def trial_phase_state(base,phase_guess,aqueous):
    """Only a numerical iterate: paired RHS preserves the old full inventory."""
    if not np.all(np.isfinite(phase_guess)) or np.any(phase_guess<0):raise ValueError('Invalid phase iterate')
    fluid,header,blocks,footer=split_phase_blocks(base.raw)
    if set(blocks)!=set(PHASES):raise ValueError('Phase accessibility differs')
    for p,n in zip(PHASES,phase_guess):
        block=blocks[p]
        for field,value in (('moles',n),('initial_moles',n),('delta',0.)):
            block,count=re.subn(r'(?m)^(\s*-'+field+r'\s+)[^\s\n]+',lambda match:match[1]+format(value,'.17g'),block)
            if count!=1:raise ValueError('Incomplete stored phase block: '+p+'/'+field)
        blocks[p]=block
    result=copy.deepcopy(base);result.raw=fluid+header+''.join(blocks.values())+footer
    result.amounts=np.asarray(aqueous).tolist()
    return result


def bounded_anderson(history,scales,residual_vectors=None):
    """Small constrained phase-iterate extrapolation, with Picard fallback.

Nonnegative line search bounds trial reactants. Accepted chemical inventories
are never clipped, floored, or replaced by this extrapolated guess.
"""
    recent=history[-4:];latest=recent[-1][1]
    if len(recent)<2:return latest.copy(),0.
    residual=(np.asarray([((f-x)/scales).ravel() for x,f in recent]) if residual_vectors is None
              else np.asarray([np.asarray(r).ravel() for r in residual_vectors[-len(recent):]]))
    gram=residual@residual.T
    ridge=max(float(np.trace(gram)),1e-300)*1e-12/len(recent)
    try:
        weights=np.linalg.solve(gram+ridge*np.eye(len(recent)),np.ones(len(recent)))
        weights/=weights.sum()
        candidate=sum(w*f for w,(_,f) in zip(weights,recent))
        if not np.all(np.isfinite(candidate)):return latest.copy(),0.
        direction=candidate-latest;negative=direction<0
        alpha=min(1.,float(np.min(.95*latest[negative]/(-direction[negative])))) if np.any(negative) else 1.
        result=latest+alpha*direction
        if np.any(result<0):return latest.copy(),0.
        return result,alpha
    except np.linalg.LinAlgError:return latest.copy(),0.


def feasible_native_trial(inner,base_aq,base_phase,requested,anchor,capacity,dt,density,maximum_backtracks=8):
    """Backtrack a numerical extent guess; never clip a physical concentration.

Every attempt resets the native solve to the same old aqueous inventories.
Only ICDR_ERR_NEGATIVE triggers feasibility backtracking. Other native errors
retain their original failure semantics. No PHREEQC call or time/feed advance
is performed by an unsuccessful feasibility attempt.
"""
    fraction=1.
    for attempt in range(maximum_backtracks+1):
        guess=anchor+fraction*(requested-anchor);guess[0]=base_phase[0]
        source=(base_phase-guess)@MATRIX*capacity[:,None]
        if np.any(source[0]!=0):raise RuntimeError('Surface mineral iterate changed its frozen outer-stage stock')
        inner.set_totals(base_aq[1:])
        inner.set_boundary_finite_bath(base_aq[0],capacity[0],capacity[0]/density)
        inner.capture_initial_state();inner.set_source_mol(source[1:])
        try:inner.step(dt)
        except IcdrKernelError as error:
            if error.status!=6:raise
            fraction*=.5;continue
        finally:inner.clear_source_mol()
        aq=np.vstack([inner.bath_totals(),inner.totals()])
        q=np.asarray([-inner.cumulative_out_mol(k) for k in range(len(CHANNELS))])
        return guess,source,aq,q,fraction,attempt
    raise RuntimeError('No feasible native phase-extent iterate within bounded backtracking')


class CoupledInnerTrial(MPILinkedModel):
    """Bounded Picard/Anderson on native transport + unchanged PHREEQC.

    Surface reaction retains its original single outer-stage pass. Only the
    interior mineral response is iterated with native inner transport; this is
    not a monolithic whole-particle solve. Only full finite-bath CFAS is supported.
    Failed coupling restores the
complete old state and clears any unconsumed native RHS; callers must reject
or reduce dt. No silently accepted unconverged iteration is possible.
"""
    algorithm='CoupledInnerElementResidualV3_EXPERIMENTAL'

    def __init__(self,*args,maximum_iterations=12,**kwargs):
        super().__init__(*args,**kwargs)
        if self.fixed_bulk or not all((self.internal_reaction,self.internal_transport,self.surface_reaction,self.interior_feedback)) or self.surface_inactive or self.interior_inactive:
            raise ValueError('Coupling experiment only supports the full finite-bath reference')
        self.maximum_iterations=maximum_iterations;self.iteration_log=[]

    def step(self,dt):
        saved=self.snapshot();self.iteration_log=[]
        try:
            # The outer finite-bath step and surface reaction happen once.
            old_surface=np.asarray(self.surface.amounts)*self.surface_capacity
            self.outer.set_totals([self.surface.amounts])
            self.outer.set_boundary_finite_bath(self.bulk.amounts,self.bulk_capacity,
                self.bulk_capacity/self.config['reference_water_density_kg_m3'])
            self.outer.capture_initial_state();self.outer.step(dt)
            self.surface.amounts=self.outer.totals()[0]
            bulk_transfer=np.asarray(self.surface.amounts)*self.surface_capacity-old_surface
            self.bulk.amounts=self.outer.bath_totals();self.bulk=self.chemistry.react(self.bulk)
            surface_before=np.asarray(self.surface.amounts)*self.surface_capacity
            self.surface=self.chemistry.react(self.surface)
            outer_reaction=np.asarray(self.surface.amounts)*self.surface_capacity-surface_before
            base=copy.deepcopy([self.surface,*self.cells])
            capacity=np.r_[self.surface_capacity,self.capacity]
            base_aq=np.asarray([s.amounts for s in base]);base_phase=np.asarray([phase_vector(s) for s in base])
            old_interior_Fe=float(np.sum((base_aq[1:,5]+(base_phase[1:]@MATRIX)[:,5])*capacity[1:]))
            guess=base_phase.copy();last_feasible=guess.copy();history=[];physical_residual_history=[]
            scales=np.maximum(abs(base_phase),1e-18/(len(base)*capacity[:,None]))
            for iteration in range(self.maximum_iterations):
                # R is exactly paired with guessed solid inventory change.
                guess,source,aq,q,feasible_fraction,backtracks=feasible_native_trial(self.inner,base_aq,base_phase,guess,last_feasible,
                    capacity,dt,self.config['reference_water_density_kg_m3'])
                last_feasible=guess.copy()
                cell_transport=aq[1:]*capacity[1:,None]-base_aq[1:]*capacity[1:,None]-source[1:]
                boundary_state=copy.deepcopy(base[0]);boundary_state.amounts=aq[0].tolist()
                trial=[boundary_state,*[trial_phase_state(s,m,a) for s,m,a in zip(base[1:],guess[1:],aq[1:])]]
                self.surface=trial[0];self.cells=trial[1:]
                try:self.cells=self._react_cells(self.chemistry.react)
                except Exception as error:raise IncompleteChemicalBatch('MPI chemistry batch incomplete; restart from global checkpoint') from error
                result=[self.surface,*self.cells]
                reacted_aq=np.asarray([s.amounts for s in result]);mapped=np.asarray([phase_vector(s) for s in result])
                defect=(reacted_aq-aq)*capacity[:,None]
                scores={}
                for e in ('Cu','Fe','S','Au','H','O'):
                    k=CHANNELS.index(e)
                    weight=1e-18*dt/self.config['end_time_s']+.001*abs(q[k])
                    scores[e]=float(np.sum(abs(defect[:,k]))/weight)
                inventory=self.inventory()
                drift={e:(inventory[e]-self.initial[e])/max(abs(self.initial[e]),1e-25) for e in inventory}
                if not all(np.isfinite(list(drift.values()))) or max(map(abs,drift.values()))>1e-7:
                    raise RuntimeError('Coupling trial violates unchanged full-inventory conservation')
                total=(reacted_aq+mapped@MATRIX)*capacity[:,None]
                interior_Fe=float(total[1:,5].sum());boundary_residual=interior_Fe-old_interior_Fe-q[5]
                if abs(boundary_residual)>1e-10*max(abs(old_interior_Fe),abs(interior_Fe),abs(q[5]),1e-30):
                    raise RuntimeError('Independent inner Fe boundary ledger does not close to native numerical precision')
                self.iteration_log.append({'iteration':iteration+1,'same_old_time_s':saved[0],'dt_s':dt,
                    'native_feasibility_fraction':feasible_fraction,'native_feasibility_backtracks':backtracks,
                    'native_inner_Fe_mol':float(q[5]),'coupling_error_ratios':scores,
                    'old_interior_total_Fe_mol':old_interior_Fe,'interior_total_Fe_mol':interior_Fe,
                    'interior_aqueous_Fe_mol':float(np.sum(reacted_aq[1:,5]*capacity[1:])),
                    'interior_solid_Fe_mol':float(np.sum((mapped[1:]@MATRIX)[:,5]*capacity[1:])),
                    'interior_Fe_boundary_residual_mol':float(boundary_residual),'Fe_other_external_sources_mol':0.,
                    'paired_internal_native_Fe_RHS_mol':float(source[1:,5].sum()),
                    'interior_H_total_mol':float(total[1:,8].sum()),'interior_O_total_mol':float(total[1:,9].sum()),
                    'interior_charge_eq':float(np.sum((reacted_aq[1:,10]-reacted_aq[1:,11])*capacity[1:])),
                    'surface_saved_pH_before_inner_transport':self.surface.diagnostics['pH'],
                    'surface_saved_pe_before_inner_transport':self.surface.diagnostics['pe'],
                    'rim_fresh_pH':self.cells[-1].diagnostics['pH'],'rim_fresh_pe':self.cells[-1].diagnostics['pe'],
                    'rim_SI':{p:self.cells[-1].diagnostics['SI_'+p] for p in PHASES},
                    'interior_phase_mol':{p:float(np.sum(mapped[1:,k]*capacity[1:])) for k,p in enumerate(PHASES)},
                    'maximum_relative_inventory_drift':max(map(abs,drift.values()))})
                if max(scores.values())<=1:
                    self.time_s+=dt
                    reaction_change=reacted_aq[1:]*capacity[1:,None]-(base_aq[1:]*capacity[1:,None]+cell_transport)
                    return {'bulk_to_surface_mol':bulk_transfer.tolist(),'surface_to_interior_mol':q.tolist(),
                        'cell_net_transport_mol':cell_transport.tolist(),'relative_drift':drift,
                        'surface_aqueous_reaction_change_mol':(outer_reaction+reacted_aq[0]*capacity[0]-(base_aq[0]*capacity[0]-q)).tolist(),
                        'cell_aqueous_reaction_change_mol':reaction_change.tolist(),
                        'face_inward_net_mol':np.vstack([np.zeros(len(CHANNELS)),np.cumsum(cell_transport,axis=0)]).tolist()}
                history.append((guess.copy(),mapped.copy()))
                # Minimize the same physical element defects that fail the
                # coupling check, not relative changes in large background
                # mineral stocks. All history uses the CURRENT native-flux
                # weights, so changing Q does not mix residual coordinate scales.
                columns=[CHANNELS.index(e) for e in ('Cu','Fe','S','Au','O')]
                physical_residual_history.append(defect[1:,columns].copy())
                weights=np.asarray([1e-18*dt/self.config['end_time_s']+.001*abs(q[k]) for k in columns])
                scaled=[r/weights[None,:] for r in physical_residual_history[-4:]]
                guess,alpha=bounded_anderson(history,scales,residual_vectors=scaled)
                guess[0]=base_phase[0]  # This boundary assemblage is not an iteration unknown.
                self.iteration_log[-1]['anderson_nonnegative_step_fraction']=alpha
                self.iteration_log[-1]['anderson_objective']='actual aqueous element defects / unchanged native-flux coupling weights; no background mineral-stock denominator'
            raise RuntimeError('Bounded inner coupling did not converge; no forced acceptance')
        except BaseException:
            self.inner.clear_source_mol();self.restore(saved);raise
