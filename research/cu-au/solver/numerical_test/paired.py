"""B 24 h diagnostic pair. Never modifies any installed package, source, or prior case."""
import datetime, json, os, shutil, sys, time, subprocess, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import psutil
import hashlib
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMP = HERE / "_temp"
ARCHIVE = HERE
RUNTIME = Path(os.environ["PYNERAL_RUNTIME"]).resolve(strict=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")

MODES = ("legacy", "repeat_prefix48_v1")
THREADS = {"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}

def prepare(target):
    location = target / "bench"
    shutil.copytree(ROOT / "src", location, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    package = location / "phreeqpyne/particle"
    phase = package / "model/phase_selection.py"
    prior = ARCHIVE / "phase_selection.py"
    source = ARCHIVE / "B_off4.json"
    shutil.copyfile(prior, phase)
    worker = package / "worker.py"
    old = b'mode=inputs["nonlinear"], case=case'
    new = b'mode=("monitor_repeat_v2" if inputs["nonlinear"] == "legacy" else inputs["nonlinear"]), case=case'
    code = worker.read_bytes()
    if code.count(old) != 1:
        raise ValueError("observer anchor")
    worker.write_bytes(code.replace(old,new))
    return location, dict(source_checksums=sha(ROOT/"SHA256SUMS"), config_source=sha(source), bench_phase=sha(phase),
                          bench_worker=sha(worker),design=sha(HERE/"DESIGN.md"), launcher=sha(Path(__file__)))

def run(mode, base, module):
    dest = base / mode
    dest.mkdir()
    paths = dict(PYTHONPATH=str(module), PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1",
                 PYNERAL_RUNTIME=str(RUNTIME),PHREEQPYNE_AUDIT_SCALE_MODE="legacy",**THREADS)
    cfg = json.loads((ARCHIVE / "B_off4.json").read_bytes())
    cfg["description"] = "B 24 h from zero, no bulk sink, pre-init shell Chc/Mag exclusion. Numerical test."
    cfg["execution"] = dict(rollback="rm_cells_v1", nonlinear=mode)
    cfg["schedule"].update(warmup_first_s=1800.0, warmup_second_s=84600.0)
    path = dest / "input.json"
    save(path, cfg)
    for label, stop, expected in (("before",1800,75), ("after",None,0)):
        case = dest/label
        case.mkdir()
        arg = dict(action="run" if stop else "resume",hours=24,series="B",audit="legacy",
                   config=str(path),resume_dir=None if stop else str(dest/"before"),
                   interval_s=600, import_v70=False, interrupt_at=stop)
        cmd = [sys.executable,"-B","-X","utf8","-m","phreeqpyne.particle.worker",json.dumps(arg)]
        log = dest / f"{label}.log"
        meta = dict(cmd=cmd, cwd=str(case), config_sha256=sha(path), environment=paths,
                    started=datetime.datetime.now().astimezone().isoformat(), expected=expected)
        with log.open("x",encoding="utf8") as f:
            start = time.perf_counter()
            p = subprocess.Popen(cmd,cwd=case,env={**os.environ,**paths},stdout=f,stderr=subprocess.STDOUT,
                                 creationflags=subprocess.IDLE_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
            meta.update(pid=p.pid, created=psutil.Process(p.pid).create_time())
            save(dest/f"{label}_start.json", meta)
            print(mode, label, p.pid, flush=True)
            rc = p.wait()
            wall = time.perf_counter()-start
        result = dict(rc=rc,wall_s=wall,output_sha256=sha(log),finished=datetime.datetime.now().astimezone().isoformat())
        save(dest/f"{label}_exit.json", result)
        print(mode, label, result, flush=True)
        if rc != expected:
            raise RuntimeError(f"{mode}/{label}: exit {rc} expected {expected}")
    return mode

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv)>1 else "paired"
    if not name.isidentifier():
        raise ValueError("invalid run name")
    base = HERE / name
    base.mkdir()
    module, identity = prepare(TEMP/name)
    save(base/"provenance.json", identity)
    with ThreadPoolExecutor(2) as executor:
        tasks = [executor.submit(run,mode,base,module) for mode in MODES]
        for item in tasks:
            print("completed",item.result(),flush=True)
