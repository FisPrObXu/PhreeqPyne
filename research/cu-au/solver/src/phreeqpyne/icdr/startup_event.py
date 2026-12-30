"""Bounded V15 event quadrature after ordinary retries run out.

Each node is a complete V15 step. The independent estimates compare two
composite paths over the same macro interval with the original weights.
"""
import copy
import math
import numpy as np
from . import startup_retry as retry
from . import startup_control as control
from .fe_time import TotalNewtonFailure
from .linked import phase_amounts
from .native import IcdrKernelError
from .startup_control import StartupTimeFailure, commit_accepted

POLICY = dict(retry.POLICY, name="V15CuEventV3", pilot_parts=16,
              event_parts=16, preceding_parts=4, following_parts=2,
              max_event_panels=64, accepted_state="V2 or the fine V15 composite after Cu appearance")


def copper(cp):
    return phase_amounts(cp["surface"]["raw"])["Cu(element)"]


def event_nodes(start, pilot):
    """Bracket first appearance and grade the preceding redox transition."""
    j = next((i for i, (_, stock) in enumerate(pilot) if stock > 0), None)
    if j is None:
        raise TotalNewtonFailure("No Cu appearance in the pilot")
    nodes = [start]
    for i, (b, _) in enumerate(pilot):
        a = nodes[-1]
        count = (POLICY["event_parts"] if i == j else POLICY["preceding_parts"] if i == j-1
                 else POLICY["following_parts"] if i > j else 1)
        nodes.extend(a + (b-a)*k/count for k in range(1, count))
        nodes.append(b)
    if len(nodes)-1 > POLICY["max_event_panels"] or any(b <= a for a,b in zip(nodes,nodes[1:])):
        raise TotalNewtonFailure("Invalid or excessive event mesh")
    return nodes


def summed_reports(frames):
    return {key: np.sum([v["report"][key] for v in frames], axis=0).tolist()
            for key in ("bulk_to_surface_mol", "surface_to_interior_mol")}


def event_interval(model, record, end, trials, *, on_trial=None, observer=control.observe):
    source = model.checkpoint()
    start = model.time_s
    before = copy.deepcopy(record)
    history = copy.deepcopy(model.pool.history)
    mapping = copy.deepcopy(model.pool.last_mapping)
    detail = dict(start_s=start,target_s=end,dt_s=end-start,trial=len(trials),
                  source_checkpoint=source,accepted=False,event="surface_Cu_appearance",
                  source_checkpoint_sha256=control.state_fingerprint_from_checkpoint(source))

    def reset():
        model.restore_checkpoint(source)
        model.pool.history = copy.deepcopy(history)
        model.pool.last_mapping = copy.deepcopy(mapping)
        if model.checkpoint()!=source or record!=before:
            raise RuntimeError("Event source/ledger restoration mismatch")

    def path(nodes, name):
        reset()
        frames = detail[name] = []
        for t in nodes[1:]:
            if not model.time_s < t <= end:
                raise ValueError("Nonpositive or extended event substep")
            report = model.step(t-model.time_s)
            if model.time_s != t:
                raise RuntimeError("Missed event node")
            frames.append(dict(checkpoint=model.checkpoint(),report=report,
                               nonlinear_iterations=copy.deepcopy(model.iteration_log),
                               rejected_chemical_trials=copy.deepcopy(model.rejected_chemical_trials)))
        if model.time_s != end:
            raise RuntimeError("Event endpoints differ")
        return frames

    def view(frames):
        observed=observer(model)
        if model.checkpoint()!=frames[-1]["checkpoint"]:
            raise RuntimeError("Observer changed event state")
        return observed

    try:
        n=POLICY["pilot_parts"]
        pilot=path([start+(end-start)*i/n for i in range(n)]+[end],"pilot")
        nodes=event_nodes(start,[(v["checkpoint"]["time_s"],copper(v["checkpoint"])) for v in pilot])
        fine_nodes=[start]
        for a,b in zip(nodes,nodes[1:]):
            fine_nodes.extend([a+(b-a)/2,b])
        coarse=path(nodes,"coarse")
        coarse_view=view(coarse)
        fine=path(fine_nodes,"fine")
        fine_view=view(fine)
        # Sum the two children of every panel. Paired halves are grouped
        # by physical time, not by the number of irregularly spaced nodes.
        mid=start+(end-start)/2
        split=fine_nodes.index(mid)
        scores,diag,weights=control.error_components(coarse_view,fine_view,summed_reports(coarse),
            (summed_reports(fine[:split]),summed_reports(fine[split:])),record,
            dt=end-start,start_time=start,horizon=model.config["end_time_s"])
        dominant=max(scores,key=scores.get)
        if not all(map(math.isfinite,scores.values())):
            raise RuntimeError("Nonfinite event scores")
        detail.update(scores=scores,dominant=dominant,error_ratio=scores[dominant],
                      diagnostic_only=diag,Fe_weights=weights,coarse_nodes_s=nodes,fine_nodes_s=fine_nodes)
        if scores[dominant]>1:
            raise TotalNewtonFailure("Embedded event comparison failed")
        detail["accepted"]=True
        if on_trial:on_trial(detail)
        return dict(frames=fine,dt_s=end-start,source_checkpoint=source,source_pool_history=history,
                    source_pool_mapping=mapping,trials=trials+[dict(accepted=True,trial=len(trials),
                    error_ratio=scores[dominant],dominant=dominant,dt_s=end-start)],
                    next_dt_s=min(model.config["dt_s"],2*(end-fine_nodes[-2])),event=True)
    except (TotalNewtonFailure,IcdrKernelError) as error:
        reset()
        if isinstance(error,IcdrKernelError) and error.status!=6:raise
        detail.update(numerical_failure=repr(error),complete_rejected_state_rollback_exact=True,
                      last_nonlinear_trial=getattr(model,"last_nonlinear_trial",None))
        if on_trial:on_trial(detail)
        raise StartupTimeFailure("Bounded Cu-event solve failed",trials+[dict(accepted=False,
            error_ratio=detail.get("error_ratio"),numerical_failure=repr(error))]) from error
    except BaseException:
        reset()
        raise


def controlled_interval(model,record,proposed_dt,*,on_trial=None,observer=control.observe,minimum_macro_dt=None):
    last={}
    def capture(t):
        last.clear()
        last.update(t)
        if on_trial:on_trial(t)
    try:
        return retry.controlled_interval(model,record,proposed_dt,on_trial=capture,observer=observer,
                                         minimum_macro_dt=minimum_macro_dt)
    except StartupTimeFailure as exc:
        if (minimum_macro_dt is not None or "right" not in last or last["accepted"]
                or len(exc.trials)>=POLICY["maximum_trials"] or copper(last["source_checkpoint"])!=0
                or copper(last["right"]["checkpoint"])<=0):
            raise
        return event_interval(model,record,last["target_s"],exc.trials,on_trial=on_trial,observer=observer)


def checkpoint_frame(model,record,pool,next_dt):
    payload=retry.checkpoint_frame(model,record,pool,next_dt)
    payload["time_controller"].update(mode=POLICY["name"],parameters=copy.deepcopy(POLICY))
    return payload


def restore_frame(model,payload,pool):
    ctrl=payload["time_controller"]
    if ctrl["mode"]!=POLICY["name"] or ctrl["parameters"]!=POLICY:
        raise ValueError("Different event controller")
    return retry.restore_frame(model,dict(payload,time_controller=dict(ctrl,mode=retry.POLICY["name"],
                               parameters=retry.POLICY)),pool)
