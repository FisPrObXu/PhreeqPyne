"""Small MS-MPI ABI adapter for bounded benchmarks; no mpi4py install required.

Constants/layout match microsoft/Microsoft-MPI src/include/mpi.h. This module
is Windows/MS-MPI only and does not pretend to be a portable MPI binding.
"""
import ctypes as C
import json
import time
import struct


class Status(C.Structure):
    _fields_=[('internal',C.c_int*2),('source',C.c_int),('tag',C.c_int),('error',C.c_int)]


class MPI:
    WORLD=0x44000000
    BYTE=0x4c00010d
    def __init__(self):
        self.lib=C.WinDLL('msmpi.dll');self.communication_s=0.
        signatures={'MPI_Init':[C.c_void_p,C.c_void_p],'MPI_Finalize':[],
            'MPI_Comm_rank':[C.c_int,C.POINTER(C.c_int)],'MPI_Comm_size':[C.c_int,C.POINTER(C.c_int)],
            'MPI_Barrier':[C.c_int],
            'MPI_Send':[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int],
            'MPI_Recv':[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.POINTER(Status)],
            'MPI_Probe':[C.c_int,C.c_int,C.c_int,C.POINTER(Status)],
            'MPI_Iprobe':[C.c_int,C.c_int,C.c_int,C.POINTER(C.c_int),C.POINTER(Status)],
            'MPI_Get_count':[C.POINTER(Status),C.c_int,C.POINTER(C.c_int)],
            'MPI_Abort':[C.c_int,C.c_int]}
        for name,args in signatures.items():
            func=getattr(self.lib,name);func.argtypes=args;func.restype=C.c_int
        self.call('MPI_Init',None,None)
        rank,size=C.c_int(),C.c_int()
        self.call('MPI_Comm_rank',self.WORLD,C.byref(rank));self.call('MPI_Comm_size',self.WORLD,C.byref(size))
        self.rank,self.size=rank.value,size.value
    def call(self,name,*args):
        start=time.perf_counter()
        try:
            result=getattr(self.lib,name)(*args)
            if result:raise RuntimeError(f'{name} failed: {result}')
        finally:self.communication_s+=time.perf_counter()-start
    def barrier(self):self.call('MPI_Barrier',self.WORLD)
    def send(self,value,destination,tag=0):
        raw=json.dumps(value,separators=(',',':')).encode();buffer=C.create_string_buffer(raw)
        self.call('MPI_Send',buffer,len(raw),self.BYTE,destination,tag,self.WORLD)
    def receive(self,source=-2,tag=0):
        status=Status();self.call('MPI_Probe',source,tag,self.WORLD,C.byref(status))
        n=C.c_int();self.call('MPI_Get_count',C.byref(status),self.BYTE,C.byref(n))
        if not 0<n.value<100_000_000:raise RuntimeError('Invalid benchmark message size')
        buffer=C.create_string_buffer(n.value)
        self.call('MPI_Recv',buffer,n.value,self.BYTE,status.source,tag,self.WORLD,C.byref(status))
        return status.source,json.loads(buffer.raw)
    def ready(self,tag=0):
        flag=C.c_int();status=Status()
        self.call('MPI_Iprobe',-2,tag,self.WORLD,C.byref(flag),C.byref(status))
        return bool(flag.value)
    def close(self):self.call('MPI_Finalize')


def cpu_topology():
    kernel=C.WinDLL('kernel32',use_last_error=True)
    api=kernel.GetSystemCpuSetInformation
    api.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_ulong),C.c_void_p,C.c_ulong]
    needed=C.c_ulong();api(None,0,C.byref(needed),None,0)
    buffer=C.create_string_buffer(needed.value)
    if not api(buffer,needed.value,C.byref(needed),None,0):raise C.WinError(C.get_last_error())
    rows=[];offset=0
    while offset<needed.value:
        size,kind=struct.unpack_from('<II',buffer.raw,offset)
        if size<32:raise RuntimeError('Unknown CPU Set ABI')
        if kind==0:
            identifier,group,logical,core,cache,numa,eff,flags=struct.unpack_from('<IHBBBBBB',buffer.raw,offset+8)
            rows.append({'id':identifier,'group':group,'logical_cpu':logical,'physical_core':core,'efficiency_class':eff})
        offset+=size
    if any(r['group']!=0 for r in rows):raise RuntimeError('This bounded test supports one processor group')
    return rows


def bind_rank(rank):
    """One hardware thread of each P core, then one E core, verified topology."""
    topology=cpu_topology();performance=max(r['efficiency_class'] for r in topology)
    physical={}
    for r in sorted(topology,key=lambda r:r['logical_cpu']):physical.setdefault(r['physical_core'],r)
    ordered=sorted(physical.values(),key=lambda r:(-r['efficiency_class'],r['logical_cpu']))
    if len(ordered)!=10:raise RuntimeError('Expected verified i7-12650H 10-core topology')
    chosen=ordered[rank];logical=chosen['logical_cpu']
    kernel=C.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=C.c_void_p
    kernel.SetProcessAffinityMask.argtypes=[C.c_void_p,C.c_size_t]
    handle=kernel.GetCurrentProcess()
    if not kernel.SetProcessAffinityMask(handle,1<<logical):raise C.WinError(C.get_last_error())
    process_mask,system_mask=C.c_size_t(),C.c_size_t()
    kernel.GetProcessAffinityMask.argtypes=[C.c_void_p,C.POINTER(C.c_size_t),C.POINTER(C.c_size_t)]
    if not kernel.GetProcessAffinityMask(handle,C.byref(process_mask),C.byref(system_mask)):raise C.WinError(C.get_last_error())
    if process_mask.value!=1<<logical:raise RuntimeError('Affinity not applied')
    return {'logical_cpu':logical,'mask':process_mask.value,'core_class':'P' if chosen['efficiency_class']==performance else 'E'}
