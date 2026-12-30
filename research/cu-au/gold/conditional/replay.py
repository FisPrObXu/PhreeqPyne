"""Optional native fluid-only speciation of the archived independent transport predictions."""
from pathlib import Path
import sys,gzip,json,csv,io
from verify import read,rows,key,check
HERE=Path(__file__).resolve().parent
M0=next((p for p in (HERE.parent,HERE.parent/"gold",HERE.parent/"portable") if (p/"liquid.py").exists()),None)
if M0 is None: raise FileNotFoundError("Place this directory inside or beside the study gold package.")
sys.path.insert(0,str(M0))
from liquid import Projector,CHANNELS
def main():
    payload=json.loads(read(HERE/"transport_only_inputs.json.gz"))
    earlier=json.loads(read(HERE/"transition_inputs.json"))
    check(tuple(payload["channels"])==tuple(CHANNELS),"channel order")
    expected={key(r):float(r["SI_Au"]) for r in rows("historical_transport_only.csv.gz")}
    expected.update({(r["case"],int(r["prior_step"])):float(r["prior_prediction"])
                     for r in rows("threshold_transitions.csv")})
    setup=json.loads(read(M0/"capture/observer_setup.json"))
    proj=Projector(setup["engine_knobs"])
    errors=[]
    try:
        for r,a in [*payload["table"],*((s,s["aq"]) for s in earlier)]:
            data=proj.evaluate(payload["seeds"][r["case"]],a,r.get("reference_kg",r.get("ref")))
            check(data["status"]=="ok",key(r))
            errors.append(abs(data["SI_Au"]-expected[key(r)]))
    finally:proj.close()
    check(len(errors)==949 and max(errors)<1.e-8,"projection replay")
    print("Maximum absolute SI difference",max(errors))
if __name__=="__main__":main()
