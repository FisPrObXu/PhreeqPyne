"""Replay a compact historical SI projection or use the realized-inventory reconstruction."""
import csv,gzip,json,math,sys
from observe import G,dump,verify
from liquid import CHANNELS, ELEMENTS, Projector
import pandas as pd

def run(variant):
    verify(variant in ("pre","reconstructed"),variant)
    mode="audit" if variant=="pre" else "realized"
    seeds=json.loads((G/"history_seeds.json").read_bytes())
    data=pd.read_csv(G/"history_input.csv.gz",float_precision="round_trip")
    setup=json.loads((G/"capture"/"observer_setup.json").read_bytes())
    proj=Projector(setup["engine_knobs"])
    out=[]
    try:
        for _,r in data.iterrows():
            if not math.isfinite(r.net_charge_eq):
                verify(r.pre_Fe_mol<0,"missing charge")
                continue
            amounts=[r[variant+"_"+key+"_mol"] if key in ELEMENTS else r.water_input_kg
                     if key=="water" else max(0.,r.net_charge_eq if key=="charge_positive" else -r.net_charge_eq)
                     for key in CHANNELS]
            result=proj.evaluate(seeds[r["case"]]["raw"],[x/r.reference_kg for x in amounts],r.reference_kg)
            out.append(dict(case=r["case"],step=int(r.step),time_s=r.time_s,
                       SI_saved=r.SI_saved,audit_SI_Au=r.projection_SI_Au,
                       next_faster=r.next_net_native_Au_pmol_per_h>r.net_native_Au_pmol_per_h,**result))
    finally:
        proj.close()
    frame=pd.DataFrame(out)
    good=frame[frame.status=="ok"]
    stats=dict(method=mode,attempted=len(frame),counts=frame.status.value_counts().to_dict(),
               n_above_one=int((good.SI_Au>1.).sum()),n_higher_next=int(((good.SI_Au>1.)&good.next_faster).sum()),
               min_SI=float(good.SI_Au.min()),median_SI=float(good.SI_Au.median()),max_SI=float(good.SI_Au.max()),
               max_abs_difference=float((good.SI_Au-good.audit_SI_Au).abs().max()),
               median_abs_difference=float((good.SI_Au-good.audit_SI_Au).abs().median()),
               max_relative_error=float(good.species_relative_error.max()))
    print(stats)
    frame.to_csv(G/("projection_"+mode+".csv"),index=False)
    dump(G/("projection_"+mode+".json"),stats)
    if variant=="pre":
        verify(stats["max_abs_difference"]<1.e-8 and len(good)==420,"audit replay")
if __name__=="__main__": run(sys.argv[1] if len(sys.argv)>1 else "reconstructed")
