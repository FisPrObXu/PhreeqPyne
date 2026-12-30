"""Strict persistent MPI chemistry pool, preserving result order and isolation."""
import copy
import json
import os
import sys
import time
import datetime
from pathlib import Path
from .mpi_runtime import MPI,bind_rank
from .performance import CachedPersistentChemistry,working_set,compare_states
from .linked import ChemicalState
from .checkpoint_io import atomic_json


class ChemistryPool:
    def __init__(self,mpi,database,dll,directory,*,schedule='dynamic',output=None,benchmark=None):
        self.mpi=mpi;self.schedule=schedule;self.directory=Path(directory)
        self.affinity=bind_rank(mpi.rank)
        self.directory.mkdir(parents=True,exist_ok=True);os.chdir(self.directory)
        atomic_json(self.directory/'process.json',{'pid':os.getpid(),'parent':os.getppid(),'exe':sys.executable,'argv':sys.argv,'cwd':str(self.directory),'registered_at':datetime.datetime.now().astimezone().isoformat(),'affinity':self.affinity})
        self.chemistry=CachedPersistentChemistry(database,dll)
        if output is not None:self.chemistry.output=output
        self.benchmark=benchmark;self.history={};self.executed=0;self.compute_s=0.;self.cpu_start=time.process_time();self.start=time.perf_counter();self.last_mapping={}
    def execute(self,task):
        tick=time.perf_counter();kind=task['kind']
        if kind=='benchmark':
            data,reference=self.benchmark;index=task['index'];state=ChemicalState(**copy.deepcopy(data[index]))
            result=self.chemistry.react(state);expected=ChemicalState(**reference[index]);check=compare_states(expected,result)
            if not all(check[k] for k in ('raw_exact','amounts_exact','diagnostics_exact','phases_exact')):raise RuntimeError(f'Benchmark mismatch: {index}')
            value={'exact':True}
        else:
            state=ChemicalState(**task['state'])
            result=(self.chemistry.speciate_inert(state) if task.get('inert') else self.chemistry.react_accessible(state,task.get('inactive',())))
            value=vars(result)
        elapsed=time.perf_counter()-tick;self.executed+=1;self.compute_s+=elapsed
        return {'value':value,'wall_s':elapsed,'rank':self.mpi.rank}
    def stats(self):
        return {'rank':self.mpi.rank,'affinity':self.affinity,'executed':self.executed,'compute_s':self.compute_s,
            'cpu_s':time.process_time()-self.cpu_start,'wall_s':time.perf_counter()-self.start,
            'communication_wait_s':self.mpi.communication_s,'memory':working_set()}
    def worker(self):
        try:
            while True:
                _,command=self.mpi.receive(0,tag=41)
                op=command['op']
                if op=='close':break
                if op=='stats':self.mpi.send(self.stats(),0,tag=42);continue
                if op=='one':result=self.execute(command['task'])
                elif op=='block':result=[(i,self.execute(task)) for i,task in command['tasks']]
                else:raise ValueError('Unknown strict pool operation')
                self.mpi.send(result,0,tag=42)
        except BaseException as error:
            atomic_json(self.directory/'failure.json',{'error':repr(error)})
            self.mpi.lib.MPI_Abort(self.mpi.WORLD,1)
            raise
        finally:self.chemistry.close()
    def map(self,tasks):
        if self.mpi.rank:raise RuntimeError('Root-only map')
        results={};mapping={};size=self.mpi.size
        if self.schedule=='fixed' or size==1:
            for rank in range(1,size):self.mpi.send({'op':'block','tasks':list(enumerate(tasks))[rank::size]},rank,tag=41)
            for index in range(0,len(tasks),size):results[index]=self.execute(tasks[index]);mapping[index]=0
            for rank in range(1,size):
                _,rows=self.mpi.receive(rank,tag=42)
                for index,value in rows:results[index]=value;mapping[index]=rank
        else:
            queue=sorted(range(len(tasks)),key=lambda i:self.history.get(tasks[i].get('key',str(i)),0),reverse=True)
            busy={}
            def dispatch(rank):
                index=queue.pop(0);busy[rank]=index;self.mpi.send({'op':'one','task':tasks[index]},rank,tag=41)
            for rank in range(1,size):
                if queue:dispatch(rank)
            while queue or busy:
                while busy and (self.mpi.ready(tag=42) or not queue):
                    rank,value=self.mpi.receive(tag=42);index=busy.pop(rank);results[index]=value;mapping[index]=rank
                    if queue:dispatch(rank)
                if queue:
                    index=queue.pop(0);results[index]=self.execute(tasks[index]);mapping[index]=0
        if set(results)!=set(range(len(tasks))):raise RuntimeError('Incomplete global chemistry batch')
        for i,task in enumerate(tasks):self.history[task.get('key',str(i))]=results[i]['wall_s']
        self.last_mapping={str(i):mapping[i] for i in range(len(tasks))}
        return [results[i]['value'] for i in range(len(tasks))]
    def collect_stats(self):
        for rank in range(1,self.mpi.size):self.mpi.send({'op':'stats'},rank,tag=41)
        return [self.stats()]+[self.mpi.receive(rank,tag=42)[1] for rank in range(1,self.mpi.size)]
    def close(self):
        if self.mpi.rank==0:
            for rank in range(1,self.mpi.size):self.mpi.send({'op':'close'},rank,tag=41)
            self.chemistry.close()
