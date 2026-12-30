"""Use a new CWD for each detached liquid projection job. Preserve the result and exit code."""
from observe import G, SCR, sha, verify, dump
from pathlib import Path
import time, os, sys, datetime, subprocess

def launch(task,tag):
    verify(task in ("export","predictor","history_replay"),task)
    verify(tag.isalnum(),tag)
    folder=SCR/tag
    folder.mkdir(parents=True)
    argv=[sys.executable,"-B","-X","utf8",str(G/(task+".py"))]
    env=os.environ.copy()
    e=dict(PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
          MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    env.update(e)
    report=dict(argv=argv,cwd=str(folder),env=e,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        sha256={n:sha(G/n) for n in (task+".py","observe.py","liquid.py","run_offline.py")})
    start=time.perf_counter()
    with (G/(tag+".log")).open("xb") as stream:
        p=subprocess.Popen(argv,cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
        report["pid"]=p.pid; dump(G/(tag+".json"),report)
        code=p.wait()
    report.update(exit_code=code,wall_s=time.perf_counter()-start)
    dump(G/(tag+".json"),report)
    print(tag,code,flush=True)
    raise SystemExit(code)
if __name__=="__main__": launch(*sys.argv[1:])
