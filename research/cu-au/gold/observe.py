"""Off-model collection of actual aqueous diagnostics before the geometry rewrite."""
import argparse, hashlib, json, sys, os, platform, subprocess, time, datetime, copy
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

G=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("M0_ROOT",G.parent)).resolve()
BASE=ROOT/"reference"
CAND=ROOT/"candidate/src"
RT=ROOT/"runtime/win-x64"
SCR=G/"scratch"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda v: v.tolist() if hasattr(v,"tolist") else str(v)),encoding="utf-8")
def verify(valid,detail):
    if not valid: raise ValueError(detail)
def child(group,observe):
    sys.path[:0]=[str(CAND)]
    import numpy as np
    from phreeqpyne.particle import worker
    from phreeqpyne.particle.checkpoint import rolling
    from phreeqpyne.particle.model import trajectory
    from phreeqpyne.particle.model.moving_boundary import ACTIVE, CHANNELS
    from phreeqpyne.icdr.linked import phase_amounts
    opts=argparse.Namespace(action="run",hours=1,resume_dir=None,interval_s=600,series=group,
        audit="legacy",config=BASE/group/"input.json",import_v70=False,interrupt_at=None)
    prepare0=worker.prepare
    def prepare(options,runner,files):
        cfg,inputs=prepare0(options,runner,files)
        inputs["targets_s"]=[1200.,2400.,3600.]
        return cfg,inputs
    states=[]; proof=[]; output=Path.cwd()
    def snapshot(m):
        item=m.classes[0]
        verify(len(m.classes)==1 and not getattr(m,"bath_gold",None),"unsupported model")
        ret=[]
        for i,st,c in [(-1,m.bulk,m.bulk_water_kg),*[(k,s,w) for k,(s,w)
                in enumerate(zip(item["states"],item["capacities"]))]]:
            ret.append(dict(domain=st.domain,shell=i,ref=float(c),
                  number=1 if i==-1 else float(item["count"]),aq=list(st.amounts),
                  diag=dict(st.diagnostics),raw=st.raw,solid=phase_amounts(st.raw)))
        return ret
    def confirm(m,stage):
        snap=snapshot(m)
        payload=json.dumps(snap,ensure_ascii=False,allow_nan=False,sort_keys=True).encode()
        proof.append(dict(time_s=m.time_s,stage=stage,sha256=hashlib.sha256(payload).hexdigest()))
    with ExitStack() as scope:
        class Monitor(rolling.Rolling):
            def begin(self,runner,state):
                result=super().begin(runner,state)
                model=state["model"]
                confirm(model,"t0")
                if not observe: return result
                step0=model.step;solve0=model._solve;morph0=model._apply_morph
                inert0=model.chemistry.speciate_inert
                record={}
                def solve(dt):
                    ev,it=solve0(dt)
                    if record.get("capturing"):
                        pre=[]
                        for r in record["before"]:
                            k=r["shell"]
                            a=np.array(ev["new_bulk_nonactive"] if k<0 else ev["profiles_nonactive"][0][k],
                                       dtype=float,copy=True)
                            a[list(ACTIVE)]=ev["new_bulk_active"] if k<0 else ev["profiles_active"][0][k]
                            # The native step applies and records this correction
                            # to transported profiles BEFORE the reaction audit.
                            prof=np.maximum(a,0.)
                            source=np.zeros_like(prof)
                            if k>=0: source[list(ACTIVE)]=ev["source"][0][k]
                            pre.append(dict(raw_profile=a.tolist(),profile=prof.tolist(),source=source.tolist(),
                                            aq=(prof-source/r["ref"]).tolist()))
                        record["pre"]=pre
                    return ev,it
                def inert(state):
                    value=inert0(state)
                    if record.get("morphing"):
                        record["refresh"][state.domain]=dict(value.diagnostics)
                    return value
                def morph(dt):
                    record["post"]=snapshot(model)
                    record["morphing"]=True
                    event=morph0(dt)
                    record["morphing"]=False
                    return event
                def step(dt):
                    record.clear()
                    record.update(capturing=True,before=snapshot(model),refresh={},dt_s=dt,t0=model.time_s)
                    rec=step0(dt)
                    record["capturing"]=False
                    if rec.get("accepted"):
                        record["saved"]=snapshot(model)
                        record["t1"]=model.time_s
                        record["morph"]=rec["moving_boundary"]
                        states.append(copy.deepcopy(record))
                    return rec
                for obj,name,fn in ((model,"_solve",solve),(model,"_apply_morph",morph),
                                    (model.chemistry,"speciate_inert",inert),(model,"step",step)):
                    scope.enter_context(patch.object(obj,name,fn))
                dump(output/"observer_setup.json",dict(channels=CHANNELS,active=ACTIVE,
                     engine_knobs=model.chemistry.engine_knobs,db=model.chemistry._database,
                     rm_dll=model.chemistry._rm_dll,mode=model.chemistry.mode))
                return result
            def boundary(self,runner,state):
                confirm(state["model"],"accepted")
                return super().boundary(runner,state)
        scope.enter_context(patch.object(worker,"prepare",prepare))
        scope.enter_context(patch.object(rolling,"Rolling",Monitor))
        worker.run(opts)
    dump(output/"states_hash.json",proof)
    if observe:
        verify(len(states)+1==len(proof) and all("pre" in r for r in states),"capture count")
        dump(output/"states.json",states)
def launch(tag,group,mode):
    case=SCR/tag/(group+"_"+mode)
    case.mkdir(parents=True)
    env=os.environ.copy()
    updates=dict(PYTHONPATH=str(CAND),PYTHONDONTWRITEBYTECODE="1",PYTHONSAFEPATH="1",
                 PYNERAL_RUNTIME=str(RT),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                 PHREEQPYNE_AUDIT_SCALE_MODE="legacy",PYNERAL_PILOT_CHC_RATE="off")
    env.update(updates)
    args=[sys.executable,"-B","-X","utf8",str(Path(__file__)),"--child",group,mode]
    label=f"{tag}_{group}_{mode}"
    receipt=dict(argv=args,env=updates,cwd=str(case),python=platform.python_version(),
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 observer_sha256=sha(Path(__file__)),config=str(BASE/group/"input.json"),
                 config_sha256=sha(BASE/group/"input.json"),runtime_sha256=sha(RT/"manifest.json"))
    t=time.perf_counter()
    with (G/(label+".log")).open("xb") as log:
        proc=subprocess.Popen(args,cwd=case,env=env,stdout=log,stderr=subprocess.STDOUT,
               creationflags=subprocess.IDLE_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
        receipt.update(pid=proc.pid); dump(G/(label+".json"),receipt)
        code=proc.wait()
    receipt.update(exit_code=code,wall_s=time.perf_counter()-t)
    dump(G/(label+".json"),receipt)
    print(label,code,receipt["wall_s"],flush=True)
    if code: raise SystemExit(code)
if __name__=="__main__":
    if sys.argv[1]=="--child": child(sys.argv[2],sys.argv[3]=="on")
    else:
        for group in sys.argv[2:]:
            verify(group in ("A","B"),group)
            for mode in ("on","off"):
                launch(sys.argv[1],group,mode)
