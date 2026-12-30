"""First-order surface-end projection, independent of frozen V14 source.

Phi15_h = Pi_surface o Phi14_h. Pi solves the SAME accessible mineral/fluid
equilibrium at the already reached physical time. It transports nothing,
adds no supply, and is NOT a Strang or second-order claim. Native fluxes
belong to Phi14's actual transport stage and remain unchanged.
"""
import copy,math,time
import numpy as np
from .linked import CHANNELS,STOICH,phase_amounts
from .startup_validated import ValidatedStartupModel
from .fe_time import TotalNewtonFailure


def conservative_projection(before,actual):
    """Eliminate chemical mass constraints; retain actual species/RAW separately."""
    p0=phase_amounts(before.raw);p1=phase_amounts(actual.raw)
    if set(p0)!=set(p1) or set(p0)-set(STOICH):raise TotalNewtonFailure('Surface projection changed accessible phase definitions')
    if any(not math.isfinite(v) or v<0 for v in (*p0.values(),*p1.values())):
        raise TotalNewtonFailure('Invalid surface mineral stock; no clipping')
    target=[];total=[]
    for k,e in enumerate(CHANNELS[:10]):
        old=[n*STOICH[p].get(e,0) for p,n in p0.items()];new=[n*STOICH[p].get(e,0) for p,n in p1.items()]
        total.append(math.fsum([before.amounts[k],*old]))
        target.append(math.fsum([before.amounts[k],*old,*[-v for v in new]]))
    target=np.asarray(target);observed=np.asarray(actual.amounts[:10]);total=np.asarray(total)
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(observed)) or np.any(target<0):
        raise TotalNewtonFailure('Negative/nonfinite conservative surface aqueous inventory; no clipping')
    denominator=np.maximum(np.maximum(abs(total),abs(target)),1e-99)
    limit=np.maximum(1e-12*denominator,np.sqrt(denominator*1e-28));error=observed-target
    if np.any((abs(error)>limit)&(denominator>1e-28)):
        raise TotalNewtonFailure('Surface projection violates unchanged PHREEQC chemical mass-equation check')
    result=copy.deepcopy(actual);result.amounts[:10]=target.tolist()
    result.diagnostics.update({'startup_surface_projection_species_sum_error_'+e:float(v) for e,v in zip(CHANNELS[:10],error)})
    return result,{'chemical_mass_residual_per_reference_kg':dict(zip(CHANNELS[:10],error.tolist())),
        'chemical_mass_check_limit_per_reference_kg':dict(zip(CHANNELS[:10],limit.tolist())),
        'maximum_chemical_mass_check_ratio':float(max(abs(error)/limit)),
        'same_thermodynamics_and_precision':True,'no_negative_clipping':True}


class SurfaceProjectedStartupModel(ValidatedStartupModel):
    algorithm='InteriorTotalNewtonBE_V15_SurfaceEndProjection_EXPERIMENTAL'
    def __init__(self,pool,config,original,**controls):
        defaults={'internal_transport':True,'internal_reaction':True,'fixed_bulk':False,'surface_reaction':True,
            'interior_feedback':True,'bulk_gold':False,'bulk_minerals':False}
        if any(controls.get(k,v)!=v for k,v in defaults.items()) or config.get('surface_inactive_phases') or config.get('interior_inactive_phases'):
            raise ValueError('V15 startup candidate currently validates the full model only; no causal/off claims')
        super().__init__(pool,config,original,**controls)
        self.surface_end_projection_active=False;self.last_surface_projection_trial=None

    def step(self,dt):
        saved=self.snapshot();history=copy.deepcopy(self.pool.history);mapping=copy.deepcopy(self.pool.last_mapping)
        self.last_surface_projection_trial=None
        try:
            report=super().step(dt);before=copy.deepcopy(self.surface)
            self.last_surface_projection_trial={'input':copy.deepcopy(vars(before)),'operator_time_s':self.time_s,
                'additional_physical_time_s':0.,'native_flux_report_unchanged':True}
            tick=time.perf_counter();self.surface_end_projection_active=True
            try:actual=self.chemistry.react_accessible(before,self.surface_inactive)
            finally:self.surface_end_projection_active=False
            self.last_surface_projection_trial['actual_PHREEQC_output']=copy.deepcopy(vars(actual))
            projected,check=conservative_projection(before,actual);self.surface=projected
            drift={e:(v-self.initial[e])/max(abs(self.initial[e]),1e-25) for e,v in self.inventory().items()}
            if max(map(abs,drift.values()))>1e-7:raise TotalNewtonFailure('Surface-projected state fails frozen global conservation')
            details={**self.last_surface_projection_trial,'mass_check':check,
                'chemical_free_water_change_kg':self.surface_capacity*(actual.amounts[12]-before.amounts[12])}
            report['surface_end_projection']=details;report['relative_drift']=drift
            report['work_times']['surface_end_projection_s']=time.perf_counter()-tick
            report['surface_end_equilibrium_solves']=1
            return report
        except BaseException:
            if self.last_surface_projection_trial is not None:
                self.last_nonlinear_trial=copy.deepcopy(getattr(self,'last_nonlinear_trial',None) or {})
                self.last_nonlinear_trial['surface_end_projection']=self.last_surface_projection_trial
            self.inner.clear_source_mol();self.restore(saved);self.pool.history=history;self.pool.last_mapping=mapping
            raise
