"""Standard-library validation of the transport-only screen and its preceding controls."""
from pathlib import Path
import csv,json,gzip,math,io,statistics
G=Path(__file__).resolve().parent
def check(ok,reason):
    if not ok:raise ValueError(reason)
def read(p):
    return gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()
def rows(name):return list(csv.DictReader(io.StringIO(read(G/name).decode("utf-8-sig"))))
def key(r):return r["case"],int(r["step"])
def main():
    payload=json.loads(read(G/"transport_only_inputs.json.gz"))
    estimates=rows("historical_transport_only.csv.gz")
    pairs=rows("threshold_transitions.csv")
    earlier=json.loads(read(G/"transition_inputs.json"))
    keys={key(r) for r in estimates}
    check(len(keys)==len(estimates)==len(payload["table"])==940,"sample identity")
    check(keys=={key(r) for r,a in payload["table"]},"input coverage")
    for r in estimates:
        check(r["status"]=="ok" and float(r["SI_Au"])>1 and float(r["saved_SI"])>1,"projection")
        check(float(r["max_transport_fraction"])<=1 and float(r["nonactive_check_fraction"])<=1,"balance")
        species=[float(v) for k,v in r.items() if k.startswith("m_Au")]
        check(len(species)==12 and abs(math.fsum(species)*float(r["water_kg"])/float(r["aq_Au_total_mol"])-1)<1e-12,
             "species")
    check(sum(r["next_faster"]=="True" for r in estimates)==6,"net rate")
    starts={(case,step) for case,step in keys if (case,step-1) not in keys}
    check(starts=={(r["case"],int(r["first_high_step"])) for r in pairs},"crossing identity")
    check(len(pairs)==len(starts)==9 and len(set(c for c,_ in keys))==8,"event clustering")
    check(starts=={(r["case"],int(r["step"])+1) for r in earlier},"preceding controls")
    check(sum(float(r["prior_water_in_kg"])==0 for r in pairs)==8,"previous water")
    check(sum(float(r["prior_dt_s"])==float(r["first_high_dt_s"]) for r in pairs)==3,"same dt")
    for r in pairs:
        check(int(r["prior_step"])+1==int(r["first_high_step"]),"step order")
        check(float(r["prior_prediction"])>1 and float(r["prior_saved"])<=1<float(r["first_high_saved"]),
              "prior observation")
        check(float(r["first_high_water_in_kg"])>0,"water uptake")
        check(float(r["prior_net_pmol_per_h"])>float(r["first_high_net_pmol_per_h"])>
             float(r["after_net_pmol_per_h"]),"rate direction")
    print("940 selected observations and nine preceding intervals verified.")
if __name__=="__main__":main()
