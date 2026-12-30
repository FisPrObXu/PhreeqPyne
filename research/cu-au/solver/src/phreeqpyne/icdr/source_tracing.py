"""Passive Cu/Fe source labels on the unchanged native transport/chemistry path.

Precipitation draws from an ideally mixed aqueous pool after net dissolution.
Labels identify origin under this explicit mixing convention, not unobservable
atom exchange between equilibrium phases or an experimentally measured isotope.
"""
from __future__ import annotations
import copy
import numpy as np
from .linked import CHANNELS,STOICH,phase_amounts
from .native import SphericalDiffusion
SOURCES=('initial_bulk_fluid','later_feed_fluid','initial_surface_minerals','initial_interior_minerals','initial_local_fluid')
ELEMENTS=('Cu','Fe')
class SourceLedger:
    def __init__(self,model):
        self.model=model;self.aqueous={};self.solid={};self.export=np.zeros((2,len(SOURCES)));self.roundoff=self.export.copy()
        self.domains={'bulk':model.bulk_capacity,'surface':model.surface_capacity,
            **{f'cell_{i}':w for i,w in enumerate(model.capacity)}}
        for name,state in self.states():
            w=self.domains[name];a=np.zeros((2,len(SOURCES)))
            k=0 if name=='bulk' else 4
            for j,e in enumerate(ELEMENTS):a[j,k]=w*state.amounts[CHANNELS.index(e)]
            self.aqueous[name]=a;self.solid[name]={}
            for p,n in phase_amounts(state.raw).items():
                b=np.zeros_like(a);origin=2 if name=='surface' else 3
                for j,e in enumerate(ELEMENTS):b[j,origin]=w*n*STOICH[p].get(e,0)
                self.solid[name][p]=b
        self.initial=self.total().copy();self.records=[]
        m=model;rho=m.config['reference_water_density_kg_m3']
        r=(3*m.surface_capacity/rho/(4*np.pi))**(1/3)
        self.outer=SphericalDiffusion([0,r],[1],[m.surface_capacity],2*len(SOURCES));self.outer.set_diffusion(m.config['bulk_surface_diffusivity_m2_s'])
        self.inner=SphericalDiffusion(m.faces,[m.config['porosity']]*len(m.cells),m.capacity,2*len(SOURCES));self.inner.set_diffusion(m.config['effective_diffusivity_m2_s'] if m.internal_transport else 0)
    def states(self):return [('bulk',self.model.bulk),('surface',self.model.surface),*[(f'cell_{i}',c) for i,c in enumerate(self.model.cells)]]
    def total(self):return sum(self.aqueous.values())+sum((a for phases in self.solid.values() for a in phases.values()),np.zeros((2,len(SOURCES))))+self.export-self.roundoff
    def snapshot(self):return copy.deepcopy((self.aqueous,self.solid,self.export,self.roundoff,len(self.records)))
    def restore(self,saved):
        self.aqueous,self.solid,self.export,self.roundoff,n=copy.deepcopy(saved);del self.records[n:]
    def transport(self,which,dt):
        m=self.model;rho=m.config['reference_water_density_kg_m3'];native=self.outer if which=='outer' else self.inner
        names=['surface'] if which=='outer' else [f'cell_{i}' for i in range(len(m.cells))]
        bath='bulk' if which=='outer' else 'surface';fixed=m.fixed_bulk if which=='outer' else not m.interior_feedback
        before=sum((self.aqueous[n] for n in names),np.zeros((2,len(SOURCES))))
        native.set_totals([(self.aqueous[n]/self.domains[n]).ravel().tolist() for n in names])
        setter=native.set_boundary_fixed_bath if fixed else native.set_boundary_finite_bath
        setter((self.aqueous[bath]/self.domains[bath]).ravel().tolist(),self.domains[bath],self.domains[bath]/rho)
        native.capture_initial_state();native.step(dt)
        for name,a in zip(names,native.totals()):self.aqueous[name]=np.array(a).reshape((2,len(SOURCES)))*self.domains[name]
        if fixed:self.export-=sum((self.aqueous[n] for n in names),np.zeros((2,len(SOURCES))))-before
        else:self.aqueous[bath]=np.array(native.bath_totals()).reshape((2,len(SOURCES)))*self.domains[bath]
    def reaction(self,before,after):
        name=before.domain;w=self.domains[name];a=self.aqueous[name].copy()
        old=phase_amounts(before.raw);new=phase_amounts(after.raw)
        gains={}
        for p in old.keys()|new.keys():
            owned=self.solid[name].setdefault(p,np.zeros_like(a));newmol=new.get(p,0)*w;oldmol=old.get(p,0)*w
            if newmol<oldmol:
                released=owned*(1-newmol/oldmol);a+=released;self.solid[name][p]-=released
            elif newmol>oldmol:
                gains[p]=np.array([STOICH[p].get(e,0)*(newmol-oldmol) for e in ELEMENTS])
        sums=a.sum(axis=1);fractions=np.divide(a,sums[:,None],out=np.zeros_like(a),where=sums[:,None]>0)
        for p,gain in gains.items():
            transfer=gain[:,None]*fractions;a-=transfer;self.solid[name][p]+=transfer
        actual=np.array([after.amounts[CHANNELS.index(e)]*w for e in ELEMENTS])
        error=actual-a.sum(axis=1)
        scale=np.maximum(np.array([sum(x[j].sum() for x in self.solid[name].values())+sums[j] for j in range(2)]),1e-25)
        if np.any(a < -1e-7*scale[:,None]) or np.any(abs(error)>1e-7*scale):raise RuntimeError('source-labelled chemistry balance mismatch')
        a=np.maximum(a,0)
        # Correct only recorded chemistry roundoff, never silently invent an origin.
        totals=a.sum(axis=1)
        for j in range(2):
            if totals[j]>0:
                correction=a[j]*(actual[j]/totals[j]-1);a[j]+=correction;self.roundoff[j]+=correction
            elif abs(actual[j])>1e-25:raise RuntimeError('nonzero aqueous inventory has no labelled origin')
        self.aqueous[name]=a
    def feed(self,fraction,donor):
        if not 0<=fraction<=1:raise ValueError('feed fraction outside [0,1]')
        m=self.model;outgoing=fraction*self.aqueous['bulk'];incoming=np.zeros_like(outgoing)
        for j,e in enumerate(ELEMENTS):incoming[j,1]=fraction*m.bulk_capacity*donor.amounts[CHANNELS.index(e)]
        self.aqueous['bulk']+=incoming-outgoing;self.export+=outgoing-incoming
    def verify(self):
        rows=[]
        for name,state in self.states():
            w=self.domains[name];ph=phase_amounts(state.raw)
            for j,e in enumerate(ELEMENTS):
                physical=w*state.amounts[CHANNELS.index(e)]
                solid=sum(a[j].sum() for a in self.solid[name].values());actualsolid=w*sum(n*STOICH[p].get(e,0) for p,n in ph.items())
                scale=max(physical+actualsolid,1e-25)
                if abs(self.aqueous[name][j].sum()-physical)>1e-7*scale or abs(solid-actualsolid)>1e-7*scale:raise RuntimeError('domain source sum failed')
                for p,a in [('aqueous',self.aqueous[name]),*self.solid[name].items()]:
                    for k,source in enumerate(SOURCES):rows.append({'time_s':self.model.time_s,'domain':name,'element':e,'phase':p,'source':source,'amount_mol':float(a[j,k])})
        error=self.total()-self.initial
        if np.any(abs(error)>1e-7*np.maximum(self.initial.sum(axis=1)[:,None],1e-25)):raise RuntimeError('global source conservation failed')
        self.records.extend(rows);return rows
    def close(self):self.outer.close();self.inner.close()
class _TransportProxy:
    def __init__(self,original,ledger,which):self.original=original;self.ledger=ledger;self.which=which
    def __getattr__(self,k):return getattr(self.original,k)
    def step(self,dt):
        self.original.step(dt);self.ledger.transport(self.which,dt)
class _ChemistryProxy:
    def __init__(self,original,ledger):self.original=original;self.ledger=ledger
    def __getattr__(self,k):return getattr(self.original,k)
    def react(self,state):
        result=self.original.react(state);self.ledger.reaction(state,result);return result
    def react_accessible(self,state,inactive=()):
        result=self.original.react_accessible(state,inactive);self.ledger.reaction(state,result);return result
    def speciate_inert(self,state):
        result=self.original.speciate_inert(state);self.ledger.reaction(state,result);return result
class TracedModel:
    """Observe identical physical states, with tag snapshots on trial rollback."""
    def __init__(self,model):
        self.base=model;self.ledger=SourceLedger(model)
        model.inner=_TransportProxy(model.inner,self.ledger,'inner');model.outer=_TransportProxy(model.outer,self.ledger,'outer')
        model.chemistry=_ChemistryProxy(model.chemistry,self.ledger)
    def __getattr__(self,k):return getattr(self.base,k)
    def snapshot(self):return self.base.snapshot(),self.ledger.snapshot()
    def restore(self,saved):self.base.restore(saved[0]);self.ledger.restore(saved[1])
    def step(self,dt):
        saved=self.snapshot()
        try:return self.base.step(dt)
        except BaseException:self.restore(saved);raise
    def close(self):self.base.close();self.ledger.close()
