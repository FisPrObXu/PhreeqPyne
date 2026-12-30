"""Opt-in chemistry performance experiments; production scheduling is unchanged."""
from __future__ import annotations
import copy
import ctypes
import time
import hashlib
import json
import re
from collections import defaultdict
import numpy as np
from .linked import SavedStateChemistry, ChemicalState, CHANNELS, STOICH, phase_amounts


def working_set():
    """Windows current/peak process working set in bytes, not GPU memory."""
    class Counters(ctypes.Structure):
        _fields_ = [('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(x,ctypes.c_size_t) for x in
            ('peak','current','paged_peak','paged','nonpaged_peak','nonpaged','pagefile','pagefile_peak')]
    data=Counters();data.cb=ctypes.sizeof(data)
    kernel=ctypes.WinDLL('kernel32');kernel.GetCurrentProcess.restype=ctypes.c_void_p
    api=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    api.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not api(kernel.GetCurrentProcess(),ctypes.byref(data),data.cb):raise ctypes.WinError()
    return {'working_set_bytes':data.current,'peak_working_set_bytes':data.peak,'page_fault_count':data.faults}


class MeasuredEngine:
    def __init__(self,actual,owner):self.actual,self.owner=actual,owner
    def __getattr__(self,name):return getattr(self.actual,name)
    def run_string(self,command):
        kind=('workspace_seed' if 'SOLUTION 999' in command else 'physical_equilibrium' if 'RUN_CELLS' in command
              else 'dump' if command.lstrip().startswith('DUMP') else 'setup')
        start=time.perf_counter();ok=False
        try:
            result=self.actual.run_string(command);ok=True;return result
        finally:
            elapsed=time.perf_counter()-start
            event={'domain':self.owner.domain,'stage':self.owner.stage,'kind':kind,'wall_s':elapsed,'converged':ok}
            if self.owner.capture_logs:
                log=(self.owner.lib.GetLogString(self.actual.id_) or b'').decode('utf8','replace')
                event['newton_iterations_by_attempt']=[int(n) for n in re.findall(r'Number of iterations:\s*(\d+)',log)]
                event['log_characters']=len(log)
            self.owner.events.append(event)
    def get_selected_output_array(self):
        start=time.perf_counter()
        try:return self.actual.get_selected_output_array()
        finally:self.owner.times['output_extraction']+=time.perf_counter()-start


class MeasuredChemistry(SavedStateChemistry):
    def __init__(self,*args,pool=False,log_iterations=False,**kwargs):
        self.pool=pool;self.domain='shared';self.stage='initialization';self.events=[];self.regions=[]
        self.capture_logs=log_iterations
        self.times=defaultdict(float)
        from phreeqpy.iphreeqc.phreeqc_dll import IPhreeqc
        create,load=IPhreeqc.__init__,IPhreeqc.load_database
        def measured_create(engine,*a,**k):
            start=time.perf_counter()
            try:return create(engine,*a,**k)
            finally:self.times['instance_initialization']+=time.perf_counter()-start
        def measured_load(engine,*a,**k):
            start=time.perf_counter()
            try:return load(engine,*a,**k)
            finally:self.times['database_load']+=time.perf_counter()-start
        IPhreeqc.__init__,IPhreeqc.load_database=measured_create,measured_load
        try:super().__init__(*args,**kwargs)
        finally:IPhreeqc.__init__,IPhreeqc.load_database=create,load
        # ITERATIONS is an observation only. No KNOBS, equations or stocks change.
        self.output=self.output.replace(' -headings pH',' -headings solver_iterations pH').replace('10 PUNCH ','10 PUNCH ITERATIONS, ')
        if self.capture_logs:
            self.lib.GetLogString.argtypes=[ctypes.c_int];self.lib.GetLogString.restype=ctypes.c_char_p
            self.lib.SetLogStringOn.argtypes=[ctypes.c_int,ctypes.c_int]
            self.lib.SetLogFileOn.argtypes=[ctypes.c_int,ctypes.c_int]
        self._wrap()
    def _wrap(self):
        for key,engine in list(self._engines.items()):
            if not isinstance(engine,(MeasuredEngine,WarmEngine)):
                if self.capture_logs:
                    self.lib.SetLogStringOn(engine.id_,1);self.lib.SetLogFileOn(engine.id_,0)
                    engine.run_string('KNOBS\n -logfile true\nEND\n');self.lib.SetLogFileOn(engine.id_,0)
                self._engines[key]=MeasuredEngine(engine,self)
        self.engine=self._engines['shared' if self.pool else self.domain]
    def _activate(self,domain):
        self.domain=domain
        if self.pool:self.engine=self._engines['shared'];return
        from phreeqpy.iphreeqc.phreeqc_dll import IPhreeqc
        if domain not in self._engines:
            start=time.perf_counter();engine=IPhreeqc(self._dll);self.times['instance_initialization']+=time.perf_counter()-start
            start=time.perf_counter();engine.load_database(self._database);self.times['database_load']+=time.perf_counter()-start
            if engine.phc_database_error_count:raise RuntimeError(engine.get_error_string())
            engine.run_string('KNOBS\n -convergence_tolerance 1e-14\n -iterations 200\nEND\n')
            self.lib.SetDumpStringOn(engine.id_,1);self._engines[domain]=engine
        self._wrap()
    def react(self,state):
        start=time.perf_counter();first=len(self.events);result=None
        try:
            result=super().react(state);return result
        finally:
            self.regions.append({'domain':state.domain,'stage':self.stage,'wall_s':time.perf_counter()-start,
                'calls':len(self.events)-first,'iterations':None if result is None else result.diagnostics.get('solver_iterations'),
                'converged':result is not None})


class PersistentChemistry(SavedStateChemistry):
    """One long-lived official C++ IPhreeqc instance, canonical reset per cell.

    No cross-cell nonlinear workspace is reused: the original seed and DELETE
    transaction boundaries remain intact. Only instance ownership is pooled.
    """
    def _activate(self,domain):self.engine=self._engines['shared']


class CachedReadEngine:
    """Reuse the exact selected-output doubles until the next actual command."""
    def __init__(self,actual):self.actual=actual;self.rows=None
    def __getattr__(self,name):return getattr(self.actual,name)
    def run_string(self,command):
        self.rows=None
        return self.actual.run_string(command)
    def get_selected_output_array(self):
        if self.rows is None:self.rows=self.actual.get_selected_output_array()
        return self.rows


class CachedPersistentChemistry(PersistentChemistry):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.engine=CachedReadEngine(self.engine);self._engines['shared']=self.engine


class NativeBulkEngine(CachedReadEngine):
    def __init__(self,actual,dll,bridge):
        super().__init__(actual)
        self.bridge=ctypes.CDLL(str(bridge))
        self.bridge.pp_attach.argtypes=[ctypes.c_wchar_p,ctypes.c_int];self.bridge.pp_attach.restype=ctypes.c_void_p
        self.bridge.pp_detach.argtypes=[ctypes.c_void_p]
        self.bridge.pp_table.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_double),ctypes.c_int]
        self.context=self.bridge.pp_attach(str(dll),actual.id_)
        if not self.context:raise RuntimeError('Native output bridge attach failed')
    def get_selected_output_array(self):
        if self.rows is None:
            count=self.actual.column_count;headers=ctypes.create_string_buffer(32768);values=(ctypes.c_double*count)()
            n=self.bridge.pp_table(self.context,headers,len(headers),values,count)
            if n<0:
                # Initialization can have no data row; preserve normal API behavior.
                if n==-2:self.rows=self.actual.get_selected_output_array()
                else:raise RuntimeError(f'Native selected-output bridge failed: {n}')
            else:self.rows=[[s.decode('utf8') for s in headers.raw[:n].split(b'\0')[:-1]],list(values)]
        return self.rows
    def destroy_iphreeqc(self):
        if self.context:self.bridge.pp_detach(self.context);self.context=None
        self.actual.destroy_iphreeqc()


class NativePersistentChemistry(PersistentChemistry):
    def __init__(self,database,dll,*,bridge):
        super().__init__(database,dll)
        self.engine=NativeBulkEngine(self.engine,dll,bridge);self._engines['shared']=self.engine


class ExactScheduledChemistry(CachedPersistentChemistry):
    """Adaptive experiment allowing only exact memoization of identical states.

    Every changed state still gets a full solve. Surface, bulk and all cells
    neighboring an actual Cu/Fe/S/Au or mineral jump are always strict. No
    approximate temporal extrapolation or chemical acceptance tolerance exists.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.memo={};self.strict_domains=set();self.hits=0;self.solves=0
    def protect_front(self,model):
        self.strict_domains={'bulk','surface'}|{f'cell_{i}' for i in range(max(0,len(model.cells)-3),len(model.cells))}
        for i in range(1,len(model.cells)):
            left,right=model.cells[i-1],model.cells[i]
            changed=any(left.amounts[CHANNELS.index(e)]!=right.amounts[CHANNELS.index(e)] for e in ('Cu','Fe','S','Au'))
            if changed or phase_amounts(left.raw)!=phase_amounts(right.raw):
                self.strict_domains.update((f'cell_{i-1}',f'cell_{i}'))
    def react(self,state):
        if not state.domain.startswith('cell_') or state.domain in self.strict_domains:
            self.solves+=1;return super().react(state)
        key=hashlib.sha256(json.dumps({'raw':state.raw,'amounts':state.amounts,'diagnostics':state.diagnostics},sort_keys=True,allow_nan=False).encode()).digest()
        if key in self.memo:
            self.hits+=1;result=copy.deepcopy(self.memo[key]);result.domain=state.domain;return result
        self.solves+=1;result=super().react(state)
        if len(self.memo)>=1024:self.memo.pop(next(iter(self.memo)))
        self.memo[key]=copy.deepcopy(result)
        return result


class WarmChemistry(MeasuredChemistry):
    """Experimental domain-local workspace reuse, never enabled by default."""
    def __init__(self,*args,**kwargs):
        self.warm_enabled=True;self.fallbacks=0
        super().__init__(*args,**kwargs)
    def _wrap(self):
        super()._wrap()
        # Only omit the disposable seed. RAW + MODIFY + RUN_CELLS still solve
        # the entire current state to the unchanged convergence tolerance.
        actual=self.engine
        if not isinstance(actual,WarmEngine):
            self.engine=WarmEngine(actual,self);self._engines[self.domain]=self.engine
    def react(self,state):
        try:return super().react(state)
        except Exception:
            self.fallbacks+=1;self.warm_enabled=False
            try:return super().react(state)
            finally:self.warm_enabled=True


class WarmEngine:
    def __init__(self,actual,owner):self.actual,self.owner=actual,owner
    def __getattr__(self,name):return getattr(self.actual,name)
    def run_string(self,command):
        if self.owner.warm_enabled and command.startswith('DELETE\n -all\nEND\nSOLUTION 999\n'):return None
        return self.actual.run_string(command)


def state_inventory(state):
    result=dict(zip(CHANNELS,state.amounts))
    for phase,n in phase_amounts(state.raw).items():
        for element,coefficient in STOICH[phase].items():result[element]+=coefficient*n
    return result


def compare_states(a,b):
    keys=set(a.diagnostics)|set(b.diagnostics)
    diagnostics={k:abs(a.diagnostics.get(k,float('inf'))-b.diagnostics.get(k,float('inf'))) for k in keys if k!='solver_iterations'}
    aa,bb=np.array(a.amounts),np.array(b.amounts)
    return {'raw_exact':a.raw==b.raw,'amounts_exact':a.amounts==b.amounts,
            'diagnostics_exact':all(v==0 for v in diagnostics.values()),
            'max_diagnostic_absolute_error':max(diagnostics.values(),default=0),
            'max_amount_absolute_error':float(np.max(abs(aa-bb))),
            'max_amount_relative_error':float(np.max(abs(aa-bb)/np.maximum(abs(aa),1e-25))),
            'phases_exact':phase_amounts(a.raw)==phase_amounts(b.raw)}
