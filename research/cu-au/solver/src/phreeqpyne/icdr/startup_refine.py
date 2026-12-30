"""V18 adaptive path refinement after a completed embedded rejection.

Independent version. It keeps the frozen V16 physical step, all original
local error components/weights and complete rollback. Instead of recomputing
uniform 4/8/16/32-panel paths from the source, it refines only the panel
where the dominant state field changes most along the current path, reusing
the exact unchanged prefix frames and recomputing the affected suffix.
"""
import copy
import math
import numpy as np

from . import startup_control as control
from . import startup_event as event
from .fe_time import TotalNewtonFailure
from .linked import CHANNELS, STOICH, phase_amounts
from .native import IcdrKernelError
from .startup_control import StartupTimeFailure


POLICY = dict(event.POLICY, name="V18AdaptivePathRefinementV1",
              max_refinements=16, max_panels=32, consecutive_passes=2,
              trigger="completed embedded time error",
              refinement="split dominant-state panel and recompute suffix only")


def summed_reports(frames):
    return {key: np.sum([v["report"][key] for v in frames], axis=0).tolist()
            for key in ("bulk_to_surface_mol", "surface_to_interior_mol")}


def light_observe(cp):
    arrays = {}
    states = [(cp["bulk"], cp["bulk_capacity_kg"]),
              (cp["surface"], cp["surface_capacity_kg"]),
              *zip(cp["cells"], cp["capacity_kg"])]
    for index, (state, w) in enumerate(states):
        amounts = phase_amounts(state["raw"])
        for e in ("Cu", "Fe", "S", "Au"):
            aq = state["amounts"][CHANNELS.index(e)] * w
            solid = w * sum(n * STOICH[p].get(e, 0) for p, n in amounts.items())
            arrays.setdefault("aq_" + e, []).append(aq)
            arrays.setdefault("total_" + e, []).append(aq + solid)
            arrays.setdefault("solid_" + e, []).append(solid)
        for p in STOICH:
            arrays.setdefault("phase_" + p, []).append(w * amounts.get(p, 0.0))
        for key in ("pH", "pe"):
            arrays.setdefault(key, []).append(state["diagnostics"][key])
    return {k: np.asarray(v) for k, v in arrays.items()}


def observer_field(obs, field):
    if field in obs:
        return np.asarray(obs[field])
    if field.startswith("solid_"):
        e = field.split("_", 1)[1]
        if "total_"+e in obs and "aq_"+e in obs:
            return np.asarray(obs["total_"+e]) - np.asarray(obs["aq_"+e])
    return None


def localize(dominant, coarse, fine):
    for suffix in ("_local_max", "_L1"):
        if dominant.endswith(suffix):
            field = dominant[:-len(suffix)]
            a = observer_field(coarse, field)
            b = observer_field(fine, field)
            if a is not None and b is not None:
                ratio = np.abs(a-b) / (1e-20 + .005*abs(b))
                return field, int(np.argmax(ratio)), .005
    if dominant == "bulk_surface_pH":
        a, b = coarse["pH"][:2], fine["pH"][:2]
        return "pH", int(np.argmax(abs(a-b))), None
    if dominant == "bulk_surface_pe":
        a, b = coarse["pe"][:2], fine["pe"][:2]
        return "pe", int(np.argmax(abs(a-b))), None
    return None, None, None


def select_panel(source_checkpoint, nodes, frames, field, index):
    cps = [source_checkpoint] + [f["checkpoint"] for f in frames]
    if field is not None:
        vals = [float(light_observe(cp)[field][index]) for cp in cps]
        changes = [abs(vals[i+1]-vals[i]) for i in range(len(frames))]
        best = max(changes)
        if best > 0:
            return changes.index(best), vals, "dominant_field"
    # Fallback: largest normalized phase/aqueous change across any outer state.
    scores = []
    for i in range(len(frames)):
        a, b = light_observe(cps[i]), light_observe(cps[i+1])
        worst = 0.0
        for key in b:
            if key.startswith(("phase_", "aq_", "total_")):
                diff = abs(a[key]-b[key]) / (1e-20 + .005*abs(b[key]))
                worst = max(worst, float(np.max(diff)))
        scores.append(worst)
    best = max(scores)
    if best <= 0:
        return len(frames)-1, None, "last_panel_tie"
    return scores.index(best), None, "all_field_change"


def controlled_interval(model, record, proposed_dt, *, on_trial=None,
                        observer=control.observe, minimum_macro_dt=None):
    """Use the unchanged embedded/retry/event chain, then adaptively refine.

    The lower layers, their local estimator, retry budget and copper-event
    branch are untouched. Only the bounded uniform composite fallback is
    replaced by adaptive path refinement after a completed rejection.
    """
    last = {}

    def capture(trial):
        last.clear()
        last.update(trial)
        if on_trial:
            on_trial(trial)

    try:
        return event.controlled_interval(
            model, record, proposed_dt, on_trial=capture,
            observer=observer, minimum_macro_dt=minimum_macro_dt)
    except StartupTimeFailure as exc:
        if (minimum_macro_dt is not None or not last.get("scores")
                or not all(map(math.isfinite, last["scores"].values()))
                or max(last["scores"].values()) <= 1
                or last.get("error_ratio") != max(last["scores"].values())
                or last.get("accepted", True)
                or not last.get("complete_rejected_state_rollback_exact")
                or "right" not in last or "numerical_failure" in last
                or len(exc.trials) + 2 > POLICY["maximum_trials"]):
            raise
        trials = list(exc.trials)
    try:
        accepted = refine_after_rejection(
            model, record, last, on_trial=on_trial, observer=observer,
            first_trial=len(trials))
    except StartupTimeFailure as refinement:
        raise StartupTimeFailure(
            str(refinement), trials + list(refinement.trials)) from refinement
    accepted["trials"] = trials + accepted["trials"]
    return accepted


def refine_after_rejection(model, record, last, *, on_trial=None,
                           observer=control.observe, first_trial=0):
    if (not last.get("scores") or not all(map(math.isfinite, last["scores"].values()))
            or max(last["scores"].values()) <= 1
            or last.get("error_ratio") != max(last["scores"].values())
            or last.get("accepted", True) or not last.get("complete_rejected_state_rollback_exact")
            or "right" not in last or "numerical_failure" in last):
        raise ValueError("Adaptive refinement requires a completed embedded rejection")
    source = model.checkpoint()
    start, end = model.time_s, last["target_s"]
    if (source != last["source_checkpoint"] or start != last["start_s"] or not end > start
            or last["left"]["checkpoint"]["time_s"] != start+(end-start)/2
            or last["right"]["checkpoint"]["time_s"] != end):
        raise RuntimeError("Adaptive refinement requires the exact rejected interval source")
    before = copy.deepcopy(record)
    history = copy.deepcopy(model.pool.history)
    mapping = copy.deepcopy(model.pool.last_mapping)

    def reset():
        model.restore_checkpoint(source)
        model.pool.history = copy.deepcopy(history)
        model.pool.last_mapping = copy.deepcopy(mapping)
        if model.checkpoint() != source or record != before:
            raise RuntimeError("Incomplete adaptive refinement rollback")

    def view_here(cp):
        data = observer(model)
        if model.checkpoint() != cp:
            raise RuntimeError("Observer changed adaptive state")
        return data

    def step_frame(target):
        if not model.time_s < target <= end:
            raise TotalNewtonFailure("Invalid adaptive refinement node")
        report = model.step(target-model.time_s)
        if model.time_s != target:
            raise RuntimeError("Missed adaptive refinement node")
        return dict(checkpoint=model.checkpoint(), report=copy.deepcopy(report),
                    nonlinear_iterations=copy.deepcopy(model.iteration_log),
                    rejected_chemical_trials=copy.deepcopy(
                        getattr(model, "rejected_chemical_trials", [])))

    trials = []
    detail = None
    try:
        # The rejected two-half path is the baseline candidate; only its
        # accepted-prefix checkpoint states are reused, never its error state.
        frames = [copy.deepcopy(last["left"]), copy.deepcopy(last["right"])]
        nodes = [start, start+(end-start)/2, end]
        model.restore_checkpoint(last["right"]["checkpoint"])
        previous = view_here(last["right"]["checkpoint"])
        previous_whole = summed_reports(frames)
        reset()
        dominant = last["dominant"]
        field, index, _ = localize(
            dominant,
            light_observe(last["whole"]["checkpoint"]),
            light_observe(last["right"]["checkpoint"]))
        passed = 0
        for attempt in range(POLICY["max_refinements"]):
            detail = None
            if len(frames) >= POLICY["max_panels"]:
                break
            panel, values, selection = select_panel(
                source, nodes, frames, field, index)
            left, right = nodes[panel], nodes[panel+1]
            middle = left + (right-left)/2
            if not left < middle < right:
                raise TotalNewtonFailure("Unrepresentable adaptive subdivision")
            new_nodes = nodes[:panel+1] + [middle] + nodes[panel+1:]
            detail = dict(
                start_s=start, target_s=end, dt_s=end-start, trial=first_trial+len(trials),
                source_checkpoint=source,
                source_checkpoint_sha256=last["source_checkpoint_sha256"],
                event="adaptive_refinement", trigger=last["dominant"],
                panels=len(frames)+1, accepted=False,
                split_panel=panel, split_interval_s=[left, right],
                selection=selection, split_values=values,
                frames=[], path_nodes_s=new_nodes)
            reset()
            if panel:
                model.restore_checkpoint(frames[panel-1]["checkpoint"])
                if model.time_s != left:
                    raise RuntimeError("Prefix checkpoint time mismatch")
            new_suffix = []
            for t in new_nodes[panel+1:]:
                new_suffix.append(step_frame(t))
                detail["frames"] = frames[:panel] + new_suffix
            new_frames = frames[:panel] + new_suffix
            detail["frames"] = new_frames
            if model.time_s != end:
                raise RuntimeError("Adaptive path does not reach endpoint")
            current = view_here(new_frames[-1]["checkpoint"])
            mid = start+(end-start)/2
            split = new_nodes.index(mid)
            halves = (summed_reports(new_frames[:split]),
                      summed_reports(new_frames[split:]))
            scores, diagnostics, weights = control.error_components(
                previous, current, previous_whole, halves, record,
                dt=end-start, start_time=start, horizon=model.config["end_time_s"])
            if not all(map(math.isfinite, scores.values())):
                raise RuntimeError("Nonfinite adaptive refinement scores")
            dominant = max(scores, key=scores.get)
            error = scores[dominant]
            passed = passed+1 if error <= 1 else 0
            accept = passed >= POLICY["consecutive_passes"]
            suffix_calls = sum(f["report"].get("chemical_cell_calls", 0)
                               for f in new_suffix)
            suffix_chem = math.fsum(
                f["report"].get("work_times", {}).get("chemistry_s", 0.0)
                for f in new_suffix)
            detail.update(
                panels=len(new_frames), accepted=accept,
                scores=scores, dominant=dominant, error_ratio=error,
                consecutive_passes=passed, diagnostic_only=diagnostics,
                Fe_weights=weights, evaluated_frames=len(new_suffix),
                new_frames_chemical_cell_calls=suffix_calls,
                new_frames_chemistry_s=suffix_chem)
            if not accept:
                reset()
                detail["complete_rejected_state_rollback_exact"] = True
            if on_trial:
                on_trial(detail)
            trials.append({k: v for k, v in detail.items()
                           if k not in ("source_checkpoint", "frames", "path_nodes_s")})
            if accept:
                widths = [b-a for a, b in zip(new_nodes, new_nodes[1:])]
                return dict(frames=new_frames, dt_s=end-start,
                            source_checkpoint=source, trials=trials,
                            source_pool_history=history, source_pool_mapping=mapping,
                            event=True,
                            next_dt_s=min(model.config["dt_s"], 2*min(widths)))
            next_field, next_index, _ = localize(dominant, previous, current)
            frames, nodes = new_frames, new_nodes
            previous, previous_whole = current, summed_reports(frames)
            field, index = (next_field, next_index) if next_field is not None else (None, None)
        raise StartupTimeFailure("Adaptive refinement budget exhausted without two passes", trials)
    except (TotalNewtonFailure, IcdrKernelError) as exc:
        reset()
        if detail is None or (isinstance(exc, IcdrKernelError) and exc.status != 6):
            raise
        detail.update(numerical_failure=repr(exc),
                      complete_rejected_state_rollback_exact=True,
                      last_nonlinear_trial=getattr(model, "last_nonlinear_trial", None),
                      nonlinear_iterations=copy.deepcopy(model.iteration_log))
        if on_trial:
            on_trial(detail)
        trials.append({k: v for k, v in detail.items()
                       if k not in ("source_checkpoint", "frames", "path_nodes_s")})
        raise StartupTimeFailure("Adaptive refinement nonlinear failure", trials) from exc
    except BaseException:
        reset()
        raise


def checkpoint_frame(model, record, pool, next_dt):
    payload = control.checkpoint_frame(model, record, pool, next_dt)
    payload["time_controller"].update(mode=POLICY["name"], parameters=copy.deepcopy(POLICY))
    return payload


def restore_frame(model, payload, pool):
    ctrl = payload["time_controller"]
    if ctrl["mode"] != POLICY["name"] or ctrl["parameters"] != POLICY:
        raise ValueError("Different adaptive refinement policy")
    compatible = dict(payload, time_controller=dict(
        ctrl, mode=control.POLICY["name"], parameters=control.POLICY))
    return control.restore_frame(model, compatible, pool)
