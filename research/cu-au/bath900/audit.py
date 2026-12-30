"""Read accepted H08 states, compare off/on reservoirs, and verify domain closure."""
from collections import defaultdict
import argparse, csv, json, math
from pathlib import Path
from experiment import SPEC, TARGETS, require, write

csv.field_size_limit(256 * 1024 * 1024)
CHC = "phase_Chalcocite_alpha_mol"
MAG = "phase_Magnetite_mol"
CHANNELS = ("Na","Cl","K","P","Cu","Fe","S","Au","N","Acetate","H","O")
PHASES = {"Hem":"Hematite","Ccp":"Chalcopyrite_alpha","Bn":"Bornite_alpha","Py":"Pyrite",
          "Au0":"Au_element","Cu0":"Cu_element"}

def records(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def close(old, new):
    return abs(old-new) <= 1.e-6*abs(old)+1.e-16

def table(path, rows):
    with path.open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def examine(base,g,on):
    path=base/g
    out=path/"out"/g
    trial=json.loads((path/"trial.json").read_bytes())
    perf=json.loads((path/"performance.json").read_bytes())
    expected={**SPEC["sources"],**(SPEC["overlay"] if on else {})}
    for key,value in [("sources",expected),("resources",SPEC["resources"]),("runtime",SPEC["runtime"]),
                      ("targets_s",TARGETS),("series",g),("nonlinear","repeat_v2"),("rollback","rm_cells_v1"),
                      ("template_sha256",SPEC["config_sha256" if on else "control_sha256"])]:
        require(trial[key]==value,key)
    require(trial["pilot_bulk_chc"]["enabled"] is on,"wrong arm")
    require(perf["controls"] and perf["rejected"]==perf["verified_rm_rollbacks"],"unverified rollback")
    rejection=list(records(out/"rejections.csv"))
    require(len(rejection)==perf["rejected"] and all(r["checkpoint_rollback_equal"]=="True" for r in rejection),"physical rollback")
    count=perf["accepted"]
    checks={}
    for name, factor in [("step_conservation_v6",12),("step_conservation_regions_v6",108)]:
        gate=list(records(out/(name+".csv")))
        require(len(gate)==count*factor,name)
        checks[name]=max(float(r["ratio_to_limit"]) for r in gate)
        for r in gate:
            require(float(r["rtol"])==1.e-6 and float(r["atol_mol"])==1.e-16,"changed tolerances")
            require(r["finite"]=="True","nonfinite")
            if name=="step_conservation_v6":
                require(r["passed"]==r["vessel_passed"]=="True" and float(r["ratio_to_limit"])<=1.,"step gate")
            else:
                require(r["informational_only"]=="True","regional audit label")
        checks[name+"_flagged"]=sum(r["passed"]!="True" for r in gate)
    cumulative=list(records(out/"cumulative_global_audit_v6.csv"))
    require(len(cumulative)==count*12,"cumulative")
    checks["max_cumulative_relative"]=max(float(r["global_relative_drift"]) for r in cumulative)
    checks["cumulative_exceedances"]=len({r["step_index"] for r in cumulative if r["global_exceeds_reference_limit"]=="True"})
    closure=list(records(out/"closure_per_particle.csv"))
    require(len(closure)==count and all(r[k]=="True" for r in closure for k in
            ["step_closure_passed","morph_closure_passed","release_closure_passed"]),"local closure")
    flux=defaultdict(float)
    for r in records(out/"face_fluxes.csv"):
        if r["channel"] in ("Cu","S","Au") and int(r["face_index"])==8:
            k=(int(r["step_index"]),r["channel"])
            require(k not in flux,"duplicate face")
            flux[k]=float(r["inward_mol_population_interval"])
    require(len(flux)==3*count,"flux periods")
    shells=defaultdict(list)
    for r in records(out/"particle_trajectory.csv"):
        require(r["scope"]=="shell" and r["basis"]=="per_particle" and float(r[CHC])==float(r[MAG])==0.,"shell assemblage")
        shells[int(r["step_index"])].append(r)
    cues=[0.,*TARGETS]
    state=[]
    cumulative_in={e:0. for e in ("Cu","S","Au")}
    initial={}
    first_dt=[]
    for i,b in enumerate(records(out/"bulk_trajectory.csv")):
        require(int(b["step_index"])==i and b["basis"]=="per_vessel","bulk state")
        q=shells[i]; t=float(b["time_s"])
        require(sorted(int(r["shell_index"]) for r in q)==list(range(8)) and all(float(r["time_s"])==t for r in q),"shell count")
        if 0<t<=3600.:
            first_dt.append(float(b["segment_dt_s"]))
        m=float(b[CHC])
        require(math.isfinite(m) and m>=0. and ((on and i>0) or m==0.),"Chc stock")
        for k,v in b.items():
            if k.startswith("phase_") and k.endswith("_mol") and k!=CHC:
                require(float(v)==0.,k+" outside shells")
        sums={}
        for e in CHANNELS:
            n={"Cu":2.,"S":1.}.get(e,0.)
            require(close(n*m,float(b["solid_"+e+"_mol"])),"bath stoichiometry "+e)
            if e in ("Cu","S","Au","Fe"):
                require(close(float(b["total_"+e+"_mol"]),float(b["aq_"+e+"_mol"])+n*m),"bath closure "+e)
            if i==0:
                initial[e]=float(b["total_"+e+"_mol"])+math.fsum(float(r["total_"+e+"_mol"])*float(r["population_count"]) for r in q)
        if i:
            for e in cumulative_in:
                cumulative_in[e]+=flux[(i,e)]
        if t not in cues:
            continue
        def total(key):
            return math.fsum(float(r[key])*float(r["population_count"]) for r in q)
        for name,key in PHASES.items():
            sums[name]=total("phase_"+key+"_mol")
        if i==0:
            parent=sums["Hem"]
        ccp=total("phase_Chalcopyrite_alpha_mass_g")
        data=dict(group=g,bath="on" if on else "off",h=t/3600.,step=i,
                  bath_Chc_umol=m*1e6,captured_Cu_umol=2*m*1e6,
                  bath_aq_Cu_umol=float(b["aq_Cu_mol"])*1e6,bath_aq_S_umol=float(b["aq_S_mol"])*1e6,
                  inward_Cu_umol=cumulative_in["Cu"]*1e6,inward_S_umol=cumulative_in["S"]*1e6,
                  inward_Au_nmol=cumulative_in["Au"]*1e9,X_Hem_pct=100.*(1.-sums["Hem"]/parent),
                  R=total("phase_Bornite_alpha_mass_g")/ccp if ccp>0 else None,
                  outer_Au0_nmol=math.fsum(float(r["population_count"])*float(r["phase_Au_element_mol"])*1e9
                                            for r in q if int(r["shell_index"])==7))
        data.update({k+("_nmol" if k=="Au0" else "_umol"):v*(1e9 if k=="Au0" else 1e6) for k,v in sums.items()})
        state.append(data)
    require(i==count and len(shells)==count+1 and [r["h"] for r in state]==[0.,.5,1.,4.,24.],"incomplete trajectory")
    checks.update(accepted=count,rejected=perf["rejected"],first_hour_steps_s=first_dt,initial_mol=initial)
    return checks,state

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--off",type=Path,required=True)
    p.add_argument("--on",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True)
    checks={}; rows=[]; changes=[]
    for g in "AB":
        check,x=examine(a.off,g,False)
        checks[g+"_off"]=check
        rows.extend(x)
        if a.on:
            tested,y=examine(a.on,g,True)
            require(all(close(v,tested["initial_mol"][e]) for e,v in check["initial_mol"].items()),"t0 "+g)
            checks[g+"_on"]=tested
            rows.extend(y)
            for old,new in zip(x,y,strict=True):
                require(old["h"]==new["h"],"unmatched time")
                changes.append(dict(group=g,h=old["h"],**{k:new[k]-old[k] if old[k] is not None and new[k] is not None else None
                        for k in old if k not in ("group","bath","h","step")}))
    table(a.output/"states.csv",rows)
    if changes:
        table(a.output/"on_minus_off.csv",changes)
    write(a.output/"checks.json",checks)
    print("verified",list(checks))
