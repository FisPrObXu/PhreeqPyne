"""Numerical contrast at 24 h against neighboring off-arm controls, with signed atom drift diagnostics."""
import argparse, csv, math
from pathlib import Path

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)

def endpoint(case,group):
    loc=case/group/"out"/group
    last=list(rows(loc/"particle_timeline.csv"))
    ini,fin=last[0],last[-1]
    if float(fin["time_s"])!=86400. or float(ini["time_s"])!=0.:
        raise ValueError("incomplete "+str(case))
    n=float(fin["population_count"])
    data={k:float(fin["phase_"+key+"_mol"])*n*1e6 for k,key in
          {"Ccp_umol":"Chalcopyrite_alpha","Bn_umol":"Bornite_alpha","Py_umol":"Pyrite","Hem_umol":"Hematite","Cu0_umol":"Cu_element"}.items()}
    data["X_Hem_pct"]=100.*(1.-float(fin["phase_Hematite_mol"])/float(ini["phase_Hematite_mol"]))
    data["R"]=float(fin["phase_Bornite_alpha_mass_g"])/float(fin["phase_Chalcopyrite_alpha_mass_g"])
    data["Au0_nmol"]=float(fin["phase_Au_element_mol"])*n*1e9
    shell=list(rows(loc/"particle_trajectory.csv"))
    outer=max(int(r["shell_index"]) for r in shell)
    data["outer_Au0_nmol"]=math.fsum(float(r["phase_Au_element_mol"])*n*1e9 for r in shell
                                     if float(r["time_s"])==86400. and int(r["shell_index"])==outer)
    f=list(rows(loc/"face_fluxes.csv"))
    for e in ("Cu","S","Au"):
        unit="nmol" if e=="Au" else "umol"
        data[f"inward_{e}_{unit}"]=math.fsum(float(r["inward_mol_population_interval"]) for r in f
                if r["channel"]==e and int(r["face_index"])==outer+1)*(1e9 if e=="Au" else 1e6)
    bulk=list(rows(loc/"bulk_trajectory.csv"))[-1]
    for e in ("Cu","S"):
        data[f"bath_aq_{e}_umol"]=float(bulk[f"aq_{e}_mol"])*1e6
    drift={}
    for r in rows(loc/"cumulative_global_audit_v6.csv"):
        e=r["element"]
        drift[e]=max(drift.get(e,0.),abs(float(r["delta_mol"]))*1e6)
    return data,drift,float(ini["phase_Hematite_mol"])*n*1e6

def thresholds(data,d,hem):
    cu,fe,s,au=d["Cu"],d["Fe"],d["S"],d["Au"]*1e3
    eps={"Ccp_umol":max(cu,fe),"Bn_umol":max(cu/5.,fe),"Py_umol":max(fe,s/2.),
         "Hem_umol":fe/2.,"Cu0_umol":cu,"X_Hem_pct":50.*fe/hem,"Au0_nmol":au,"outer_Au0_nmol":au,
         "inward_Cu_umol":cu,"inward_S_umol":s,"inward_Au_nmol":au,"bath_aq_Cu_umol":cu,"bath_aq_S_umol":s}
    c,b=data["Ccp_umol"],data["Bn_umol"]
    if c<=eps["Ccp_umol"] or b<=0.:
        raise ValueError("unresolved denominator")
    eps["R"]=data["R"]*((1.+eps["Bn_umol"]/b)/(1.-eps["Ccp_umol"]/c)-1.)
    return eps

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("ha","on","results"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    source=list(rows(a.results/"states.csv"))
    stats=[]
    for g in "AB":
        ref,drift,parent=endpoint(a.ha/"H08",g)
        new,d2,m=endpoint(a.on,g)
        if not math.isclose(parent,m,abs_tol=1e-10):
            raise ValueError("initial mass")
        for state,arm in [(ref,"off"),(new,"on")]:
            observed,=[r for r in source if r["group"]==g and r["bath"]==arm and float(r["h"])==24.]
            for k,v in state.items():
                if not math.isclose(float(observed[k]),v,rel_tol=1e-10,abs_tol=1e-11):
                    raise ValueError((g,arm,k,v,observed[k]))
        d1=thresholds(ref,drift,parent)
        d2=thresholds(new,d2,m)
        adjacent={key:endpoint(a.ha/key,g)[0] for key in
                  (["H04","H16","T08","C04","C08"] if g=="A" else ["H04","H16","T08"])}
        for k,v in ref.items():
            change=new[k]-v
            ds=max(abs(adjacent[c][k]-v) for c in ("H04","H16"))
            dc=max(abs(adjacent[c][k]-v) for c in ("C04","C08")) if g=="A" else 0.
            dt=abs(adjacent["T08"][k]-v)
            bound=max(ds,dc,dt)
            budget=d1[k]+d2[k]
            stats.append(dict(group=g,metric=k,off=v,on=new[k],delta=change,
                    change_pct=change/v*100. if v else None,grid_abs=ds,cold_abs=dc if g=="A" else None,
                    time_abs=dt,largest_control_abs=bound,inventory_drift_scale=budget,
                    larger_than_both=abs(change)>max(bound,budget)))
    with (a.results/"discretization.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    for r in stats:
        if r["metric"] in ("Ccp_umol","Bn_umol","R","Au0_nmol","X_Hem_pct"):
            print(r)
