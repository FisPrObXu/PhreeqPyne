"""Compare the four completed workers, and archive the unique replay data."""
from pathlib import Path
from observe import G, SCR, sha, verify, dump
import sys, json, csv, shutil, hashlib, gzip

def collect(tag):
    out=G/"capture"
    out.mkdir(exist_ok=True)
    report={}
    def save(source,name,compress=False):
        p=out/name
        if not p.exists():
            if compress:
                p.write_bytes(gzip.compress(source.read_bytes(),mtime=0))
            else: shutil.copyfile(source,p)
        h=hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest() if compress else sha(p)
        verify(sha(source)==h,str(source))
    for series in "AB":
        receipt={}
        for mode in ["on","off"]:
            folder=SCR/tag/(series+"_"+mode)
            rec=json.loads((G/(tag+"_"+series+"_"+mode+".json")).read_bytes())
            verify(rec["exit_code"]==0 and Path(rec["cwd"])==folder,folder)
            native=folder/"out"/series
            metrics=json.loads((folder/"performance.json").read_bytes())
            verify(metrics["controls"] and metrics["accepted"]==3 and metrics["rejected"]==0,metrics)
            tests=["particle_trajectory.csv","bulk_trajectory.csv","fluid_state.csv","face_fluxes.csv",
                   "morph_ledger.csv","step_conservation_regions_v6.csv","step_conservation_v6.csv",
                   "checkpoints/ckpt_day000.json","checkpoints/final_checkpoint.json"]
            h={name:sha(native/name) for name in tests}
            for key in ("trial.json","states_hash.json"): h[key]=sha(folder/key)
            receipt[mode]=dict(checksums=h,controls=metrics["controls"],accepted=metrics["accepted"],
                                rejected=metrics["rejected"],observer_sha256=rec["observer_sha256"])
            if mode=="on":
                save(folder/"observer_setup.json","observer_setup.json")
                for name in ("states_hash.json","trial.json"): save(folder/name,series+"_"+name)
                save(folder/"states.json",series+"_states.json.gz",True)
                for name in ("checkpoints/ckpt_day000.json","checkpoints/final_checkpoint.json","face_fluxes.csv","step_conservation_regions_v6.csv","fluid_state.csv"):
                    save(native/name,series+"_"+Path(name).name+".gz",True)
        verify(receipt["on"]==receipt["off"],receipt)
        report[series]=receipt
    dump(out/"paired_verification.json",report)
    print("Control and observed worker agree in all comparisons.")
if __name__=="__main__": collect(sys.argv[1])
