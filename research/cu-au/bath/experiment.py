"""Verified H08 bath-only overlay. Default action validates the configuration only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch
import psutil

HOME = Path(__file__).resolve().parent
SPEC = json.loads((HOME/"protocol.json").read_bytes())
CONFIG = HOME/"condition.json"
TARGETS = [1800.,3600.,14400.,86400.]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def require(ok, what):
    if not ok:
        raise ValueError(what)

def write(path, data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)

def prepare(source, scratch):
    require(digest(CONFIG)==SPEC["config_sha256"],"unexpected bath input")
    base = source/"phreeqpyne"
    for key,value in SPEC["sources"].items():
        require(digest(base/key)==value,key)
    package = scratch/"phreeqpyne"
    shutil.copytree(base,package,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for key,value in SPEC["overlay"].items():
        src = HOME/Path(key).name
        require(digest(src)==value,"overlay hash")
        shutil.copyfile(src,package/key)
    return scratch

def child(opts):
    sys.path.insert(0,str(opts.source))
    os.environ.pop("PYNERAL_PILOT_CHC_RATE",None)
    os.environ.update(PYNERAL_RUNTIME=str(opts.runtime),PHREEQPYNE_AUDIT_SCALE_MODE="legacy",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    import numpy as np
    from phreeqpyne.particle import geometry,worker
    from phreeqpyne.particle.model import trajectory,pilot_chc
    from phreeqpyne.particle.runtime import verify_runtime
    require(Path(worker.__file__).resolve().is_relative_to(opts.source),"wrong import")
    require(digest(CONFIG)==SPEC["config_sha256"],"input changed")
    settings=json.loads(CONFIG.read_bytes())
    require(set(settings["experiment"]["faces_um"])=={6.25*i for i in range(9)},"H08 radii")
    expected = {**SPEC["sources"],**SPEC["overlay"]}
    files = verify_runtime()
    require(files==SPEC["runtime"],"runtime")
    original=worker.prepare
    def prepare_config(args,runner,files):
        template,inputs=original(args,runner,files)
        require(inputs["sources"]==expected and inputs["resources"]==SPEC["resources"],"source identity")
        require(inputs["pilot_bulk_chc"]==dict(settings["bath_chc_ledger_v1"],enabled=True),"bath config")
        require(inputs["nonlinear"]=="repeat_v2" and inputs["rollback"]=="rm_cells_v1","rollback")
        inputs["targets_s"]=sorted(set(inputs["targets_s"]+TARGETS))
        require(inputs["targets_s"]==TARGETS,"target order")
        inputs["diagnostic_experiment"]={**settings["experiment"],"source_hash":digest(Path(__file__)),
                                         "control_sha256":SPEC["control_sha256"]}
        return template,inputs
    def faces(radius_m,n_shells,mesh_power=1.0):
        fractions=np.asarray(settings["experiment"]["faces_um"],float)/50.
        require(len(fractions)==n_shells+1 and abs(radius_m-50e-6)<1e-15 and mesh_power==1.,"grid")
        require(fractions[0]==0 and fractions[-1]==1 and np.all(np.diff(fractions)>0),"ordered faces")
        return fractions*radius_m

    args = argparse.Namespace(action="resume" if opts.resume else "run",hours=24,series=opts.group,
                              interval_s=600,config=CONFIG,import_v70=False,interrupt_at=None,audit="legacy",
                              resume_dir=opts.resume/opts.group if opts.resume else None)
    with patch.object(geometry,"shell_faces",faces),patch.object(worker,"prepare",prepare_config):
        _,trial=worker.prepare(args,trajectory,files)
        require(pilot_chc.enabled() and trial["series"]==opts.group,"inactive selection")
        if opts.action=="check":
            # Negative tests exercise the fail-closed interface without opening RM.
            for key,value in [("tau_s",86400.),("allowed_phases",["Pyrite"]),("initial_mol",1.)]:
                altered=json.loads(CONFIG.read_bytes())
                altered["bath_chc_ledger_v1"][key]=value
                try:
                    pilot_chc.configure(altered)
                except ValueError:
                    require(not pilot_chc.enabled(),"invalid configuration left bath enabled")
                else:
                    raise ValueError("invalid override accepted")
            require(pilot_chc.increment(0.,0.,1800.)==0.,"spurious precipitation")
            require(0.<pilot_chc.increment(0.,1e-6,1800.)<1e-6,"increment")
            print(opts.group,"validated, no native integration",trial["targets_s"],flush=True)
        else:
            worker.run(args)

def launch(opts,source,group):
    case=opts.output/group
    case.mkdir()
    cmd=[sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),opts.action,
         "--source",str(source),"--runtime",str(opts.runtime),"--output",str(opts.output),"--group",group]
    if opts.resume:
        cmd.extend(["--resume",str(opts.resume)])
    log=opts.output/f"{group}.log"
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONSAFEPATH="1",PYTHONPATH=str(source))
    with log.open("x",encoding="utf8") as f:
        start=time.perf_counter()
        proc=subprocess.Popen(cmd,cwd=case,env=env,stdout=f,stderr=subprocess.STDOUT,
                              creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
        write(opts.output/f"{group}_start.json",dict(cmd=cmd,cwd=str(case),pid=proc.pid,
              created=psutil.Process(proc.pid).create_time(),started=datetime.datetime.now().astimezone().isoformat(),
              config_sha256=digest(CONFIG),launcher_sha256=digest(Path(__file__))))
        rc=proc.wait()
    write(opts.output/f"{group}_exit.json",dict(exit_code=rc,wall_s=time.perf_counter()-start,
                                               output_sha256=digest(log)))
    print(opts.action,group,rc,flush=True)
    return rc

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["check","run"],nargs="?",default="check")
    for key in ["source","runtime","output"]:
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--group",choices=list("AB"),help=argparse.SUPPRESS)
    opts=p.parse_args()
    opts.runtime=opts.runtime.resolve(strict=True)
    opts.source=opts.source.resolve(strict=True)
    opts.output=opts.output.resolve()
    if opts.resume:
        opts.resume=opts.resume.resolve(strict=True)
    if opts.group:
        require(Path.cwd().resolve()==opts.output/opts.group,"wrong working directory")
        child(opts)
        return
    opts.output.mkdir(parents=True)
    scratch=opts.output/"_temp"/"src"
    source=prepare(opts.source,scratch)
    with ThreadPoolExecutor(2) as pool:
        status=list(pool.map(lambda g:launch(opts,source,g),"AB"))
    if any(status):
        raise SystemExit(1)

if __name__=="__main__":
    main()
