"""History-only pilot limiter. Pure proposal logic, no persistent solver globals."""
from statistics import median
from unittest.mock import patch
import math


def limit(entries, proposal):
    if not math.isfinite(proposal) or proposal <= 0:
        raise ValueError("invalid time step")
    rows=[]
    for e in reversed(entries):
        if e["event"]=="accept":
            rows.append(e)
        if len(rows)==31:
            break
    rows.reverse()

    def expensive(e):
        return e.get("reused_precomputed",False) or e.get("reject_cooldown_remaining_before",0)>=2

    for end in range(len(rows),7,-1):
        recent=rows[end-8:end]
        if not expensive(recent[-1]) or sum(expensive(r) for r in recent)<3:
            continue
        steps=[r["dt_s"] for r in recent]
        if not all(math.isfinite(x) and x>0 for x in steps):
            raise ValueError("invalid accepted history")
        delay=len(rows)-end
        cap=0.5*median(steps)*1.1**max(0,delay-15)
        return min(proposal,cap),dict(age=delay,cap_s=cap,initial_median_s=median(steps))
    return proposal,None


def activate(state,stack,stats):
    from phreeqpyne.particle.model import solver
    ctrl=state["dt_ctrl"]
    original=solver.propose_next_dt
    logs=stats.setdefault("cost_control",[])
    def restrict(data,x):
        y,rule=limit(data,x)
        if rule:
            logs.append(dict(proposed=x,limited=y,**rule))
        return y

    def propose(dt_accepted,iterations,**kw):
        value,factor,ceiled=original(dt_accepted,iterations,**kw)
        row=dict(event="accept",dt_s=dt_accepted,iterations=iterations,
                 reject_cooldown_remaining_before=kw["cooldown_steps"])
        # Entries are only used at an accepted boundary. Presolve success
        # is recorded just before its cache is consumed.
        entries=ctrl["entries"]
        if entries and entries[-1]["event"]=="presolve_ready_reused":
            row["reused_precomputed"]=True
        revised=restrict(entries+[row],value)
        if revised < value:
            return revised,revised/dt_accepted,True
        return value,factor,ceiled

    ctrl["next_dt_s"]=restrict(ctrl["entries"],ctrl["next_dt_s"])
    ctrl["policy"]="cost_history_v1"
    stack.enter_context(patch.object(solver,"propose_next_dt",propose))
