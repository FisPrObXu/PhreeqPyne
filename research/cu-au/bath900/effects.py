"""Contrast two matched on/off differences on the same mesh. No solver invocation."""
import argparse
from pathlib import Path
from audit import table,records
from experiment import require

def scales(case,group,h,x,hem0):
    drift={}
    history=case/group/"out"/group/"cumulative_global_audit_v6.csv"
    for r in records(history):
        if float(r["time_s"])>h*3600.:
            break
        e=r["element"]
        drift[e]=max(drift.get(e,0.),abs(float(r["delta_mol"]))*1e6)
    cu,fe,s,au=drift["Cu"],drift["Fe"],drift["S"],drift["Au"]*1e3
    eps={"Ccp_umol":max(cu,fe),"Bn_umol":max(cu/5.,fe),"Py_umol":max(fe,s/2.),
         "Hem_umol":fe/2.,"Cu0_umol":cu,"X_Hem_pct":50.*fe/hem0,"Au0_nmol":au,"outer_Au0_nmol":au,
         "inward_Cu_umol":cu,"inward_S_umol":s,"inward_Au_nmol":au,"bath_aq_Cu_umol":cu,
         "bath_aq_S_umol":s,"bath_Chc_umol":max(cu/2.,s),"captured_Cu_umol":cu}
    c,b=x["Ccp_umol"],x["Bn_umol"]
    require(c>eps["Ccp_umol"] and b>0 and x["R"]>0,"unresolved ratio")
    eps["R"]=x["R"]*((1.+eps["Bn_umol"]/b)/(1.-eps["Ccp_umol"]/c)-1.)
    return eps

def load(summary,off,on):
    values={}; sensitivity={}; initial={}
    for r in records(summary/"states.csv"):
        g,arm,h=r["group"],r["bath"],float(r["h"])
        if h==0:
            initial[g,arm]=float(r["Hem_umol"])
        if h not in (4.,24.):
            continue
        v={k:float(x) for k,x in r.items() if k not in ("group","bath","step","h")}
        key=(g,arm,h)
        require(key not in values,"duplicate condition")
        values[key]=v
        sensitivity[key]=scales(on if arm=="on" else off,g,h,v,initial[g,arm])
    require(len(values)==8,"missing paired values")
    return values,sensitivity

def compare(a):
    coarse,cerr=load(a.h_summary,a.h_off,a.h_on)
    fine,ferr=load(a.t_summary,a.t_off,a.t_on)
    out=[]
    for g in "AB":
        for h in (4.,24.):
            off,on=(g,"off",h),(g,"on",h)
            for k in coarse[off]:
                ho,hx=coarse[off][k],coarse[on][k]
                to,tx=fine[off][k],fine[on][k]
                d1,d2=hx-ho,tx-to
                e1=cerr[off][k]+cerr[on][k]
                e2=ferr[off][k]+ferr[on][k]
                direction=d1*d2>0. and abs(d1)>e1 and abs(d2)>e2
                gap=abs(d2-d1)/abs(d1) if d1 else None
                bigger=abs(d1)>max(abs(tx-hx),abs(to-ho))
                out.append(dict(group=g,h=h,metric=k,H_off=ho,H_on=hx,T_off=to,T_on=tx,
                    change_1800=d1,change_900=d2,off_time_shift=to-ho,on_time_shift=tx-hx,
                    difference_in_differences=d2-d1,change_gap_pct=gap*100. if gap is not None else None,
                    drift_scale_1800=e1,drift_scale_900=e2,same_direction_above_drift=direction,
                    magnitude_within_10pct=bool(direction and gap<=.10),
                    h_effect_larger_than_either_time_shift=bigger))
    table(a.t_summary/"paired_effects.csv",out)
    for r in out:
        if r["h"]==24. and r["metric"] in ("Ccp_umol","Bn_umol","R","X_Hem_pct","Au0_nmol"):
            print(r["group"],r["metric"],r["change_1800"],r["change_900"],r["change_gap_pct"],
                  r["same_direction_above_drift"],r["magnitude_within_10pct"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for prefix in ("h","t"):
        for key in ("summary","on","off"):
            p.add_argument("--"+prefix+"-"+key,type=Path,required=True)
    compare(p.parse_args())
