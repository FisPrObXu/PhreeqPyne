"""Four-shell reference. Check by default. Native solving requires --run and a new directory."""
from pathlib import Path
import argparse, sys, os, json, contextlib, hashlib
from unittest.mock import patch
base=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=('A','B'))
    parser.add_argument('--runtime',type=Path,default=base/'runtime/win-x64')
    parser.add_argument('--run',type=Path,help='new isolated result directory')
    opt=parser.parse_args()
    os.environ.update(PYNERAL_RUNTIME=str(opt.runtime.resolve()),PYNERAL_PILOT_CHC_RATE='off',
           PHREEQPYNE_AUDIT_SCALE_MODE='legacy',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    sys.path.insert(0,str(base/'candidate/src'))
    from phreeqpyne.particle import worker
    from phreeqpyne.particle.model import trajectory
    from phreeqpyne.particle.runtime import verify_runtime
    from phreeqpyne.particle.checkpoint import rolling
    from cost_control import activate
    files=verify_runtime()
    proto=json.loads((base/'ha/protocol.json').read_bytes())
    entry=worker.prepare
    hours=253 if opt.group=='A' else 480
    cfg=base/'reference'/opt.group/'input.json'
    args=argparse.Namespace(action='run',hours=hours,resume_dir=None,interval_s=600,series=opt.group,
                           audit='legacy',config=cfg,import_v70=False,interrupt_at=None)
    def prepare(opts,runner,files):
        template,record=entry(opts,runner,files)
        for key in ('runtime','resources','sources'):
            if record[key]!=proto[key]:raise RuntimeError(key)
        if record['pilot_bulk_chc']['enabled']:raise RuntimeError('bath sink')
        record['targets_s']=sorted(set(record['targets_s']+[14400.]+[i*86400. for i in range(1,hours//24+1)]))
        record['diagnostic_experiment']={'cost_rule':'cost_history_v1','case':'reference',
             'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        return template,record
    _,meta=prepare(args,trajectory,files)
    print(opt.group,'verified reference configuration and hashes',meta['targets_s'],flush=True)
    if not opt.run:return
    opt.run.mkdir(parents=True,exist_ok=False)
    os.chdir(opt.run)
    with contextlib.ExitStack() as stack:
        class Proposal(rolling.Rolling):
            def begin(self,runner,state):
                decision=super().begin(runner,state)
                activate(state,stack,{})
                return decision
        stack.enter_context(patch.object(rolling,'Rolling',Proposal))
        stack.enter_context(patch.object(worker,'prepare',prepare))
        worker.run(args)
if __name__=='__main__':main()
