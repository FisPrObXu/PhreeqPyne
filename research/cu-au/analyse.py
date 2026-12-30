"""Recalculate mineral, saturation, transport and source diagnostics from recorded states.
Run from this directory with Python 3.11+, pandas and numpy. Writes to a NEW directory."""
import argparse
from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).resolve().parent
arg=argparse.ArgumentParser()
arg.add_argument('output',type=Path)
out=arg.parse_args().output
out.mkdir(parents=True,exist_ok=False)
def read(g,name):return pd.read_csv(root/'reference'/g/(name+'.csv.gz'),float_precision='round_trip')
def require(x,k):
    if not x: raise ValueError(k)
def save(rows,k):pd.DataFrame(rows).to_csv(out/(k+'.csv'),float_format='%.12g',index=False,lineterminator='\n')
daily=[];limits=[];exchange=[];balance=[];contrasts=[]
for g in 'AB':
    f=read(g,'fluid_state').query("scope=='shell' and time_s>0").copy()
    f['offset']=f.SI_Bornite_alpha-f.SI_Chalcopyrite_alpha-2*f.SI_Chalcocite_alpha
    K=f.offset.mean()
    require(abs(K-4.02902985)<1e-7 and np.ptp(f.offset)<1e-9,'SI reaction cycle')
    print(g,len(f),'shell states, offset, SD, threshold',K,f.offset.std(),-K/2)
    for i,x in f.groupby('shell_index'):
        c=x.loc[x.SI_Chalcopyrite_alpha.abs()<=1e-6,'SI_Chalcocite_alpha']
        med=c.median() if len(c) else np.nan
        limits.append(dict(group=g,shell=i,sampled_states=len(x),Ccp_sat_n=len(c),Chc_median=med,
             Chc_max=c.max() if len(c) else np.nan,above_n=int((c>-K/2+1e-6).sum()),
             threshold=-K/2,formal_Cu_factor=10**((-K/2-med)/2)))
    for day,x in f[f.day.isin([1,4,9,15,20])].groupby('day'):
        x=x.set_index('shell_index')
        for i,r in x.iterrows():
            dif=x.loc[3,['log_a_Cu1','log_a_S_minus2','pH','SI_Chalcocite_alpha']]-r[['log_a_Cu1','log_a_S_minus2','pH','SI_Chalcocite_alpha']]
            eps=dif.SI_Chalcocite_alpha-2*dif.log_a_Cu1-dif.log_a_S_minus2-dif.pH
            require(abs(eps)<0.001,'master activity diagnostic precision')
            contrasts.append(dict(group=g,day=day,shell=i,SI_Ccp=r.SI_Chalcopyrite_alpha,SI_Bn=r.SI_Bornite_alpha,
                 SI_Chc=r.SI_Chalcocite_alpha,threshold=-K/2,delta_SI=dif.SI_Chalcocite_alpha,
                 Cu_term=2*dif.log_a_Cu1,HS_term=dif.log_a_S_minus2,pH_term=dif.pH,residual=eps))
    a=read(g,'particle_trajectory')
    require(a.scope.eq('shell').all() and a.groupby('step_index').size().eq(4).all(),'shell scope')
    require(a.phase_Chalcocite_alpha_mol.abs().max()==0,'unexpected attached chalcocite')
    def v(k):return (a[k]*a.population_count*1e6).to_numpy().reshape(-1,4)
    t=a.time_s.to_numpy().reshape(-1,4)/3600
    require((np.diff(t,axis=0)>0).all() and not np.ptp(t,axis=1).any(),'order')
    require((a.shell_index.to_numpy().reshape(-1,4)==np.arange(4)).all(),'shell order')
    t=t[:,0]
    H,C,B,P,Y=[v('phase_'+k+'_mol') for k in ('Hematite','Chalcopyrite_alpha','Bornite_alpha','Pyrite','Au_element')]
    mg=[v('phase_'+k+'_mass_g') for k in ('Hematite','Chalcopyrite_alpha','Bornite_alpha')]
    m=v('five_phase_mass_g'); U=C+5*B; F=C+B; E=v('total_Fe_mol')-2*H
    aq=v('aq_Au_mol')*1000
    b=read(g,'bulk_trajectory')
    require(np.array_equal(b.time_s/3600,t),'bulk alignment')
    Au=Y*1000
    total=Au.sum(axis=1)+aq.sum(axis=1)+b.total_Au_mol.to_numpy()*1e9
    for i,h in enumerate(t):
        if h==0 or h not in (24,96,216,253,360,480): continue
        hem,ccp,bn=[w[i].sum() for w in mg]
        daily.append(dict(group=g,h=h,Hem_consumed_pct=100*(1-H[i].sum()/H[0].sum()),
           Hem_pct=100*hem/m[i].sum(),Ccp_pct=100*ccp/m[i].sum(),Bn_pct=100*bn/m[i].sum(),R=bn/ccp,
           Ccp_umol=C[i].sum(),Bn_umol=B[i].sum(),Py_umol=P[i].sum(),Au_nmol=Au[i].sum(),rim_Au_nmol=Au[i,-1],
           pair_Cu_umol=U[i].sum(),pair_Fe_umol=F[i].sum(),Fe_local_cap_umol=np.minimum(U[i],E[i]).sum(),
           Fe_equal_umol=U[i].sum()*(2.73446+1)/(2.73446+5),chi=U[i].sum()/F[i].sum(),
           rim_pair_Cu_pct=100*U[i,-1]/U[i].sum()))
    for j in range(5):
        c,bb=[np.diff(vv[:,j] if j<4 else vv.sum(axis=1)) for vv in (C,B)]
        exchange.append(dict(group=g,shell=str(j) if j<4 else 'whole',intervals=len(c),
           max_Ccp_loss_umol=max(0,-c.min()),Ccp_loss_Bn_gain=int(((c< -1e-6)&(bb>1e-6)).sum())))
    flux=read(g,'face_fluxes')
    L=len(t)-1
    scale=a.population_count.iloc[0]*1e9
    reg=read(g,'step_conservation_regions_v6').query("element=='Au'")
    sh=reg.query("region_index>0").sort_values(['step_index','shell_index'])
    bh=reg.query("region_index==0").sort_values('step_index')
    morph=read(g,'morph_ledger').sort_values(['step_index','shell_index'])
    require(np.array_equal(sh[['step_index','shell_index']],morph[['step_index','shell_index']]),'water alignment')
    def col(k):return np.column_stack((sh[k].to_numpy().reshape(L,4)*scale,bh[k].to_numpy()*1e9))
    inventory=np.column_stack((a.total_Au_mol.to_numpy().reshape(-1,4)*scale,b.total_Au_mol.to_numpy()*1e9))
    div=col('baseline_mol')-inventory[:-1]
    residual=col('residual_mol')
    w=morph.transfer_Au_mol_per_particle.to_numpy().reshape(L,4)*scale
    defect=np.diff(inventory,axis=0)-div+np.column_stack((w,-w.sum(axis=1)))-residual
    require(np.abs(defect).max()<1e-5 and np.abs(div.sum(axis=1)).max()<1e-5,'regional closure (nmol)')
    errors=residual.clip(min=0).sum(axis=1)+np.abs(defect).sum(axis=1)+np.abs(div.sum(axis=1))
    for lo,hi in [(6,24),(96,216),(216,360),(360,480)]:
        if hi>t[-1]:continue
        l,r=[np.flatnonzero(t==h).item() for h in (lo,hi)]
        sel=flux[(flux.time_s>lo*3600)&(flux.time_s<=hi*3600)&(flux.channel=='Au')]
        J=sel.groupby('face_index').inward_mol_population_interval.sum()*1e9
        gain=Au[r,3]-Au[l,3]; pre=Au[l,:3].sum()+aq[l].sum()
        # Allow all positive numerical sources without cancellation plus reconstruction defects.
        bound=pd.read_csv(root/'source_budget.csv',float_precision='round_trip')
        z=bound[(bound.case==g+'4')&(bound.start_h==lo)&(bound.end_h==hi)]
        error=errors[l:r].sum()
        if len(z):
            require(abs(error-z.numerical_allowance_nmol.item())<1e-7,'error bound')
            require(total[r]-total[l]<=error+1e-7,'positive net drift beyond allowance')
            require(abs(gain-z.rim_net_Au0_nmol.item())<1e-6,'stored rim budget')
        lower=max(0,gain-pre-error)
        balance.append(dict(group=g,start_h=lo,end_h=hi,J_surface_nmol=J[4],J_inner_nmol=J[3],
            gain_rim_nmol=gain,old_nonrim_nmol=pre,allowance_nmol=error,bath_min_nmol=lower,
            minimum_over_gain_pct=100*lower/gain,minimum_over_final_pct=100*lower/Au[r,3],
            max_net_nmol_day=(np.diff(Au[l:r+1].sum(axis=1))/np.diff(t[l:r+1])*24).max(),
            net_mean_nmol_day=(Au[r].sum()-Au[l].sum())*24/(hi-lo)))
for rows,name in [(daily,'phases'),(limits,'limits'),(contrasts,'activity'),(exchange,'exchange'),(balance,'gold')]:save(rows,name)
print('Verified reference replay from accepted outputs. No equilibrium or rate fit performed.')
