"""First finite-thickness surface layer using the same native FV kernel.

The added spherical shell has finite porosity, water and mineral inventories.
This version uses a common effective D across the layer/interior; arbitrary
heterogeneous face diffusivities and evolving pore geometry are not claimed.
"""
from __future__ import annotations
import math
import numpy as np
from .linked import LinkedEquilibriumModel,CHANNELS
from .native import SphericalDiffusion

def layer_parameters(config):
    r=float(config['radius_m']);thickness=float(config['surface_layer_thickness_m']);phi=float(config['surface_layer_porosity'])
    film=float(config['external_film_thickness_m']);area=float(config.get('open_surface_fraction',1));d=float(config['effective_diffusivity_m2_s']);db=float(config['external_film_diffusivity_m2_s']);rho=float(config['reference_water_density_kg_m3'])
    contact=float(config.get('interface_resistance_s_m3',0))
    if not all(math.isfinite(v) for v in (r,thickness,phi,film,area,d,db,rho,contact)) or min(r,thickness,film,d,db,rho)<=0 or not 0<phi<=1 or not 0<area<=1 or contact<0:raise ValueError('invalid finite-layer geometry or transport parameters')
    ro=r+thickness;volume=4*math.pi/3*(ro**3-r**3);centroid=.75*(ro**4-r**4)/(ro**3-r**3)
    resistance=(1/centroid-1/ro)/(4*math.pi*d)+(1/ro-1/(ro+film))/(4*math.pi*db)+contact
    k=area/resistance;water=volume*phi*rho;equivalent_radius=(3*water/rho/(4*math.pi))**(1/3)
    return {'outer_radius_m':ro,'layer_volume_m3':volume,'surface_water_kg':water,'surface_centroid_m':centroid,
        'area_m2':4*math.pi*ro**2*area,'bulk_to_layer_conductance_m3_s':k,
        'bulk_surface_diffusivity_m2_s':k/(16*math.pi*equivalent_radius),'total_resistance_s_m3':1/k}

class _LayerInterior:
    def __init__(self,model,parameters):
        self.m=model;self.n=len(model.cells);self.w=np.r_[model.capacity,model.surface_capacity]
        self.kernel=SphericalDiffusion([*model.faces,parameters['outer_radius_m']],
            [model.config['porosity']]*self.n+[model.config['surface_layer_porosity']],self.w,len(CHANNELS))
        self.kernel.set_diffusion(model.config['effective_diffusivity_m2_s'] if model.internal_transport else 0)
        self.transfer=np.zeros(len(CHANNELS))
    def set_totals(self,values):self.values=values
    def set_boundary_finite_bath(self,totals,water,volume):self.surface=totals
    def set_boundary_fixed_bath(self,*args):raise ValueError('finite-layer feedback-cut is not implemented in version1')
    def capture_initial_state(self):
        self.before=np.asarray(self.values)*self.w[:-1,None]
        self.kernel.set_totals([*self.values,self.surface]);self.kernel.set_boundary_closed();self.kernel.capture_initial_state()
    def step(self,dt):
        self.kernel.step(dt);self.transfer=np.sum(np.asarray(self.totals())*self.w[:-1,None]-self.before,axis=0)
    def totals(self):return self.kernel.totals()[:-1]
    def bath_totals(self):return self.kernel.totals()[-1]
    def cumulative_out_mol(self,k):return -float(self.transfer[k])
    def close(self):self.kernel.close()

class FiniteLayerModel(LinkedEquilibriumModel):
    def __init__(self,chemistry,config,original,**controls):
        if controls.get('interior_feedback') is False:raise ValueError('version1 finite layer requires physical feedback')
        self.layer=layer_parameters(config);cfg={**config,'surface_water_kg':self.layer['surface_water_kg'],
            'bulk_surface_diffusivity_m2_s':self.layer['bulk_surface_diffusivity_m2_s']}
        super().__init__(chemistry,cfg,original,**controls)
        self.inner.close();self.inner=_LayerInterior(self,self.layer)
    def checkpoint(self):
        state=super().checkpoint();state['finite_layer']={**self.layer,'version':1,
            'porosity':self.config['surface_layer_porosity'],'open_fraction':self.config.get('open_surface_fraction',1)}
        return state
    def restore_checkpoint(self,state):
        if state.get('finite_layer')!=self.checkpoint()['finite_layer']:raise ValueError('finite-layer restart geometry mismatch')
        super().restore_checkpoint(state)
