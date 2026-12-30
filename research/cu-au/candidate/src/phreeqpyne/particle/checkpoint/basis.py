"""PHREEQC workspace basis identity and compact anchor conversion."""
import ctypes
import math


def check(flag, message):
    if not flag:
        raise ValueError(message)


def number(value):
    check(type(value) in (float,int) and math.isfinite(value), "invalid basis value")
    return format(value, ".17g")


def build(data, chemistry, rm):
    keys = ("-temp", "-pressure", "-total_h", "-total_o", "-cb", "-mass_water")
    elems = tuple(rm.STAGE10_ELEMENTS)
    lines = [chemistry._engine_knobs_block()]
    phases = data["phases"]
    if phases:
        lines.append("EQUILIBRIUM_PHASES 1")
        for phase,si,moles in phases:
            check(phase in rm.linked.STOICH, "unexpected equilibrium phase")
            lines.append(f" {phase} {number(si)} {number(moles)}")
    else:
        lines += ["DELETE"," -equilibrium_phases 1"]
    lines += ["END","SOLUTION_MODIFY 1"]
    lines += [f" {k} {number(v)}" for k,v in zip(keys,data["props"],strict=True)]
    lines += [" -totals"]
    lines += [f"  {k} {number(v)}" for k,v in zip(elems,data["amounts"],strict=True)]
    return "\n".join(lines+["RUN_CELLS"," -cells 1","END",""])


def parse(text, chemistry, rm):
    lines = text.splitlines()
    phases = []
    if "EQUILIBRIUM_PHASES 1" in lines:
        i = lines.index("EQUILIBRIUM_PHASES 1")+1
        for row in lines[i:lines.index("END",i)]:
            phase,si,moles = row.split()
            phases.append((phase,float(si),float(moles)))
    i = lines.index("SOLUTION_MODIFY 1")+1
    j = lines.index(" -totals",i)
    data = dict(phases=phases, props=[float(row.split()[1]) for row in lines[i:j]],
                amounts=[float(row.split()[1]) for row in lines[j+1:lines.index("RUN_CELLS")]])
    check(build(data,chemistry,rm)==text, "unsupported domain configuration")
    return data


class Basis:
    def __init__(self,cells):
        self.cells = cells
        self.buffer = ctypes.create_string_buffer(65536)
        self.names = cells.lib.pyneral_basis
        self.names.argtypes = [ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t]
        self.names.restype = ctypes.c_int
        self.history = {}
        self.chem = None
        self.transitions = 0

    def signature(self,engine):
        n = self.names(engine.rm_id,self.buffer,len(self.buffer))
        check(n>0, "missing PHREEQC basis")
        return self.buffer.value.decode("ascii")
