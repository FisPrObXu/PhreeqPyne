"""Pure standard-library checks on the distributed data. No solver installation required."""
import csv, gzip, json, hashlib, io, math, statistics
from pathlib import Path
G=Path(__file__).resolve().parent
def check(test,message):
    if not test:
        raise ValueError(message)
def read(name):
    p=G/name
    return gzip.decompress(p.read_bytes()) if p.suffix==".gz" else p.read_bytes()
def rows(name):
    return list(csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))))
def main():
    paired=json.loads(read("capture/paired_verification.json"))
    for series,proof in paired.items():
        check(proof["on"]==proof["off"] and proof["on"]["controls"] and proof["on"]["accepted"]==3
              and proof["on"]["rejected"]==0,"paired worker hashes")
        for filename,h in proof["on"]["checksums"].items():
            f=Path(filename).name
            if f not in ("trial.json","states_hash.json"): f+=".gz"
            entry="capture/"+series+"_"+f
            if (G/entry).is_file():check(hashlib.sha256(read(entry)).hexdigest()==h,entry)
        final=json.loads(read("capture/"+series+"_final_checkpoint.json.gz"))
        check(final["time_s"]==3600 and final["accepted_steps"]==3,"native checkpoint")
        captures=json.loads(read("capture/"+series+"_states.json.gz"))
        for item,cert in zip(captures,json.loads(read("capture/"+series+"_states_hash.json"))[1:],strict=True):
            payload=json.dumps(item["before"],ensure_ascii=False,allow_nan=False,sort_keys=True).encode()
            check(hashlib.sha256(payload).hexdigest()==cert["sha256"] and cert["time_s"]==item["t0"],"initial states")
        for st,ref in zip(captures[-1]["saved"],[final["bulk"],*final["classes"][0]["states"]],strict=True):
            check(st["raw"]==ref["raw"] and st["aq"]==ref["amounts"],"last state")
    d=rows("three_states.csv")
    known=[r for r in d if r["status"]=="ok"]
    check(len(d)==90 and len(known)==80 and all(r["stage"]=="pre_react" and r["reason"]=="Fe"
          for r in d if r["status"]!="ok"),"stage masks")
    check(all(r["series"]=="B" and r["step"]=="1" and r["shell"]=="-1" and r["SI_missing"]=="SI_Ccp,SI_Bn"
              for r in d if r["SI_missing"]),"missing phase SI")
    pred=rows("transport_only_prediction.csv")
    check(len(pred)==30 and all(r["nonactive_bitwise"]=="True" and r["status"]=="ok" for r in pred),"predictor")
    for r in [*known,*pred]:
        ms=[float(r[k]) for k in r if k.startswith("m_Au")]
        check(len(ms)==12 and min(ms)>=0,"species count")
        amount=math.fsum(ms)*float(r["water_kg"])
        expected=float(r["aq_Au_total_mol"])
        check(abs(amount-expected)<max(1e-30,1e-12*abs(expected)),"species closure")
    balance=rows("step_balances.csv")
    check(len(balance)==30 and all(abs(float(r["Au_morph_solid_error_mol"]))<1.e-27 for r in balance),"morph")
    a=[r for r in balance if r["series"]=="A" and r["shell"]=="0" and r["step"] in ("2","3")]
    check(len(a)==2 and all(abs(float(r["SI_post_react"]))<1.e-8 and float(r["SI_saved"])>1.5
          and float(r["water_morph_out_kg"])<0 and r["refreshed"]=="True" for r in a),"timing")
    hist=rows("history_input.csv.gz")
    check(len(hist)==940 and all(float(r["water_imbibed_kg"])>0 and float(r["SI_saved"])>1 for r in hist),"screen")
    usable=[r for r in hist if float(r["pre_Fe_mol"])>=0]
    check(len(usable)==420 and sum(float(r["projection_SI_Au"])>1 for r in usable)==419,"historical projection")
    check(sum(float(r["pre_Fe_mol"])<0 and float(r["reconstructed_Fe_mol"])<0
              for r in hist)==520,"negative Fe")
    check(sum(float(r["projection_SI_Au"])>1 and r["case"]=="M1m8t3600B" for r in usable)==419,"clustering")
    alt=rows("projection_realized.csv.gz")
    check(len(alt)==420 and sum(r["status"]=="negative_input" for r in alt)==2
          and sum(r["status"]=="ok" and float(r["SI_Au"])>1 for r in alt)==417,"realized budget")
    check(sum(r["status"]=="ok" and float(r["SI_Au"])>1 and r["next_faster"]=="True" for r in alt)==6,"rate")
    print("Paired state hashes, 12-species closure, timing and archived SI checks passed.")
if __name__=="__main__":main()
