"""Decode the observer artifact, speciate the independent aqueous projection, report failures."""
import gzip, csv, sys, hashlib, json, math, io
from pathlib import Path
from observe import G, sha, verify, dump
from liquid import Projector, diag, CHANNELS, ELEMENTS, PHASES
from phreeqpyne.icdr.linked import STOICH
import pandas as pd

CAP=G/"capture"
def payload(name):
    return gzip.decompress((CAP/name).read_bytes())
def csvrows(name):
    return list(csv.DictReader(io.StringIO(payload(name).decode("utf-8-sig"))))
def solid(r,p):
    return r["solid"].get(p,0.)*r["ref"]
def rows(series,proj):
    state=json.loads(payload(series+"_states.json.gz"))
    stored={(int(r["step_index"]),int(r["shell_index"])):r for r in csvrows(series+"_fluid_state.csv.gz")}
    face={(int(r["step_index"]),int(r["face_index"])):float(r["inward_mol_per_particle_interval"])
          for r in csvrows(series+"_face_fluxes.csv.gz") if r["channel"]=="Au"}
    regions={(int(r["step_index"]),int(r["region_index"]),r["element"]):r for r in
            csvrows(series+"_step_conservation_regions_v6.csv.gz")}
    stages=[];balances=[]
    for step,rec in enumerate(state,1):
        morph=rec["morph"]
        counter=0.
        verify(rec["t1"]==step*1200 and rec["dt_s"]==1200,"timing")
        for i,(old,pre,post,saved) in enumerate(zip(*(rec[k] for k in ("before","pre","post","saved")),strict=True)):
            k=i-1
            verify(old["shell"]==post["shell"]==saved["shell"]==k and old["ref"]==post["ref"],"layout")
            a=old["ref"]; b=saved["ref"]
            stage_id=dict(series=series,step=step,t_start_s=rec["t0"],time_s=rec["t1"],dt_s=rec["dt_s"],
                scope="shell_per_particle" if k>=0 else "bulk_per_vessel",shell=k,
                population_count=saved["number"])
            # Independent comparison against pre-reaction baseline, including old solid atoms.
            deltas=[]
            for e in ELEMENTS:
                rr=regions[(step,i,e)]
                ref=float(rr["baseline_mol"])-float(rr["inert_baseline_mol"])
                x=pre["aq"][CHANNELS.index(e)]*a+math.fsum(
                   STOICH[p].get(e,0.)*m*a for p,m in old["solid"].items())
                deltas.append(abs(x-ref))
                verify(abs(x-ref)<=1e-12*max(abs(x),abs(ref))+1e-29,(series,step,i,e,x,ref))
            verify(pre["aq"][12]*a==float(rr["water_kg"]),"water")
            projrow=proj.evaluate(old["raw"],pre["aq"],a)
            postrow=diag(post["diag"],a,post["aq"])
            refreshed=saved["domain"] in rec["refresh"]
            d=rec["refresh"].get(saved["domain"],post["diag"])
            endrow=diag(d,b,saved["aq"])
            fs=stored[step,k]
            verify(d["SI_Au(element)"]==saved["diag"]["SI_Au(element)"]==float(fs["SI_Au_element"]),"saved SI")
            for stage,method,data in (("pre_react","aqueous_projection",projrow),
                ("post_react","native_before_morph",postrow),("saved","native_refresh" if refreshed
                   else "unchanged_composition",endrow)):
                stages.append({**stage_id,"stage":stage,"method":method,**data})
            tr=morph["classes"][0]["transfer_mol_per_particle_by_shell"][k] if k>=0 else [
                -x for x in morph["bulk_transfer_net_mol_by_channel_vessel"]]
            Au="Au(element)"
            net=solid(post,Au)-solid(old,Au)
            dsolid=solid(saved,Au)-solid(post,Au)
            transfer=tr[7]
            expected=(pre["aq"][7]-old["aq"][7])*a
            item=dict(**stage_id,reference_before_kg=a,reference_saved_kg=b,
                       pre_status=projrow["status"],pre_reason=projrow.get("reason",""),
                       SI_pre_react=projrow.get("SI_Au") if projrow["status"]=="ok" else None,
                       SI_post_react=postrow["SI_Au"],SI_saved=endrow["SI_Au"],refreshed=refreshed,
                       pre_Fe_mol=pre["aq"][5]*a,pre_Au_mol=pre["aq"][7]*a,
                       Au_pre_minus_old_aq_mol=expected,Au_source_to_solution_mol=pre["source"][7],
                       Au_old_solid_mol=solid(old,Au),Au_net_solid_mol=net,Au_saved_solid_mol=solid(saved,Au),
                       Au_morph_solid_error_mol=dsolid,Au_saved_aq_mol=saved["aq"][7]*b,
                       Au_morph_out_mol=transfer,water_morph_out_kg=tr[12],
                       water_morph_error_kg=post["aq"][12]*a-saved["aq"][12]*b-tr[12],
                       Au_morph_balance_mol=post["aq"][7]*a-saved["aq"][7]*b-transfer,
                       Au_reaction_balance_mol=(post["aq"][7]-pre["aq"][7])*a+net,
                       pre_max_element_mismatch_mol=max(deltas))
            for lbl,p in PHASES.items():
                if lbl=="Au":continue
                item[lbl+"_net_solid_mol"]=solid(post,p)-solid(old,p)
            if k>=0:
                item.update(Au_outer_face_inward_mol=face[step,k+1],Au_inner_face_inward_mol=face[step,k],
                     Au_face_net_minus_pre_mol=face[step,k+1]-face[step,k]-expected)
                counter+=expected*saved["number"]
            else: counter+=expected
            balances.append(item)
        balances[-1]["Au_transport_vessel_residual_mol"]=counter
    return stages,balances

def main():
    setup=json.loads((CAP/"observer_setup.json").read_bytes())
    verify(setup["channels"]==list(CHANNELS),"channels")
    proj=Projector(setup["engine_knobs"])
    stages=[];balances=[]
    try:
        for series in "AB":
            s,b=rows(series,proj)
            stages.extend(s); balances.extend(b)
    finally:
        proj.close()
    a=pd.DataFrame(stages);b=pd.DataFrame(balances)
    a.to_csv(G/"three_states.csv",index=False)
    b.to_csv(G/"step_balances.csv",index=False)
    summary=dict(n=len(a),states=a.groupby(["stage","status"]).size().unstack(fill_value=0).to_dict(),
            max_relative_error=float(a.species_relative_error.max()),
            saved_relative_error=float(a.loc[a.stage=="saved","species_relative_error"].max()),
            saved_ledger_relative_error=float(a.loc[a.stage=="saved","ledger_species_relative_error"].max()),
            max_engine_ledger_water_gap_kg=float(a.engine_minus_ledger_water_kg.abs().max()),
            refreshed_by_scope=a.loc[a.method=="native_refresh","scope"].value_counts().to_dict(),
            max_balance={k:float(b[k].abs().max()) for k in ["Au_morph_solid_error_mol","Au_morph_balance_mol",
                "water_morph_error_kg","Au_reaction_balance_mol","pre_max_element_mismatch_mol",
                "Au_face_net_minus_pre_mol","Au_transport_vessel_residual_mol"]},
            runtime=proj.files,cwd=str(Path.cwd()),tool=sys.executable,argv=sys.argv,
            capture_sha256={p.name:sha(p) for p in CAP.iterdir()})
    print({k:v for k,v in summary.items() if k not in ("capture_sha256","runtime")})
    dump(G/"export_summary.json",summary)
    verify(len(a)==90 and all(a.loc[a.stage!="pre_react","status"]=="ok"),"post/saved diagnostics failed")
if __name__=="__main__": main()
