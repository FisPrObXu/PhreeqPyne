"""Find all B outer-shell SI crossings and derive three interval rates from four inventories."""
from pathlib import Path
import csv,io,gzip,json,math,hashlib,sys
HERE=Path(__file__).resolve().parent
def check(x,label):
    if not x: raise ValueError(label)
def read(name):
    p=HERE/name
    b=gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
def compute():
    allrows=read("outer_endpoints.csv.gz")
    bycase={}
    for r in allrows:
        case=r["case"]
        check(case.endswith("B"),"series")
        steps=bycase.setdefault(case,[])
        check(len(steps)==int(r["step"]),"step sequence")
        steps.append(r)
    high={(c,i) for c,g in bycase.items() for i,r in enumerate(g) if float(r["outer_SI"])>1.}
    starts=sorted((c,i) for c,i in high if (c,i-1) not in high)
    check(len(high)==940 and len(starts)==9 and len(bycase)==8,"screen")
    pairs={(r["case"],int(r["first_high_step"])):r for r in read("threshold_transitions.csv")}
    pred={(r["case"],int(r["step"])):float(r["SI_Au"]) for r in read("historical_transport_only.csv.gz")}
    check(high==set(pred) and set(starts)==set(pairs),"coverage")
    output=[]
    for case,first in starts:
        group=bycase[case];pair=pairs[case,first]
        before=float(pair["prior_prediction"])
        reference=float(pair["prior_net_pmol_per_h"])
        for offset,stage in [(-1,"prior"),(0,"first_high"),(1,"after")]:
            idx=first+offset
            old=group[idx-1];new=group[idx]
            start=float(old["t_s"]);end=float(new["t_s"])
            n0=float(old["outer_solid_mol"]);n1=float(new["outer_solid_mol"])
            rate=(n1-n0)*3.6e15/(end-start)
            check(rate==float(pair[stage+"_net_pmol_per_h"]),"inventory rate")
            si=float(new["outer_SI"])
            p=before if offset<0 else pred.get((case,idx))
            if offset<1:
                check(si==float(pair[stage+"_saved"]) and
                      float(new["water_in_kg"])==float(pair[stage+"_water_in_kg"]),"water and SI")
            output.append(dict(case=case,first_high_step=first,offset=offset,stage=stage,
                     step=idx,shell=int(new["rim_shell"]),start_s=start,time_s=end,hour=end/3600.,dt_s=end-start,
                     saved_SI=si,transport_only_SI=p,water_in_kg=float(new["water_in_kg"]),
                     solid_before_mol=n0,solid_after_mol=n1,net_pmol_per_particle_h=rate,
                     relative_to_prior_pct=100.*(rate/reference-1.)))
    stream=io.StringIO()
    csvout=csv.DictWriter(stream,fieldnames=output[0],lineterminator="\n")
    csvout.writeheader();csvout.writerows(output)
    return stream.getvalue()
if __name__=="__main__":
    table=compute()
    if "--stdout" in sys.argv:
        sys.stdout.write(table)
    else:
        check(table==(HERE/"three_intervals.csv").read_text(encoding="utf-8"),"three-interval table")
        print("All 27 signed rates reconstructed from outer-shell inventories and endpoint times.")
