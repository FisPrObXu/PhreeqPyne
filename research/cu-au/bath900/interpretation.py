"""Exact log-ratio decomposition at 24 h. Read summary tables only."""
from pathlib import Path
import argparse,csv,math

def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def contrast(folder,cap,group):
    day=[r for r in read(folder/"states.csv") if r["group"]==group and float(r["h"])==24.]
    off,=[r for r in day if r["bath"]=="off"]
    on,=[r for r in day if r["bath"]=="on"]
    delta=lambda field:float(on[field])-float(off[field])
    dl=lambda field:math.log(float(on[field])/float(off[field]))
    cc,bn=delta("Ccp_umol"),delta("Bn_umol")
    lc,lb,lr=dl("Ccp_umol"),dl("Bn_umol"),dl("R")
    if not math.isclose(lr,lb-lc,abs_tol=1e-13):
        raise ValueError("ratio identity")
    held=delta("captured_Cu_umol")
    return dict(group=group,cap_s=cap,delta_ln_R=lr,delta_ln_Bn=lb,minus_delta_ln_Ccp=-lc,
                Bn_share_log_pct=100*lb/lr if lr else None,Ccp_share_log_pct=-100*lc/lr if lr else None,
                delta_pair_Cu_umol=5*bn+cc,delta_pair_Fe_umol=bn+cc,delta_pyrite_Fe_umol=delta("Py_umol"),
                delta_inward_Cu_umol=delta("inward_Cu_umol"),delta_aqueous_bath_Cu_umol=delta("bath_aq_Cu_umol"),
                bath_solid_Cu_umol=held,aqueous_decrease_over_solid_Cu_pct=-100*delta("bath_aq_Cu_umol")/held)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--h-summary",type=Path,required=True)
    p.add_argument("--t-summary",type=Path,required=True)
    opts=p.parse_args()
    values=[contrast(folder,cap,g) for g in "AB" for folder,cap in [(opts.h_summary,1800),(opts.t_summary,900)]]
    with (opts.t_summary/"log_ratio.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    for row in values:
        print(row["group"],row["cap_s"],row["Bn_share_log_pct"],row["Ccp_share_log_pct"],
              row["aqueous_decrease_over_solid_Cu_pct"])
