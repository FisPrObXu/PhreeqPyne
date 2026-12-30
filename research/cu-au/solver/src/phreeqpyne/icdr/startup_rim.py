"""Experimental V15 composite integration on one rejected macro interval.

Leave the original time estimator, copper-event controller and V15 solver
intact. A completed time-estimator rejection may use at most 64 panels.
Two successive all-field comparisons must pass at identical endpoints.
"""
import copy
import hashlib
import math
from pathlib import Path

from . import startup_control as control, startup_event as event
from .fe_time import TotalNewtonFailure
from .native import IcdrKernelError
from .startup_control import StartupTimeFailure, commit_accepted


V4_SHA256 = "c260daa190618f7db4b0ee89d576ea1fd63961482c49d60929ce783f7e0ce92d"
V4_POLICY = dict(event.POLICY, name="V15RimFluxV4", rim_panels=[4, 8, 16, 32, 64],
              consecutive_passes=2, trigger="Fe_native_increment_independent",
              accepted_state="V3 or the finest of three independently integrated V15 paths")
POLICY = dict(V4_POLICY, name="V15CompositeV5", trigger="completed embedded time error")


def check_source(identity, directory):
    """Return the exact controller policy of the archived checkpoint."""
    archive = Path(directory)/"execution_sources/src/phreeqpyne/icdr/startup_rim.py"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    current = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest not in (V4_SHA256,current) or identity["rim_sha256"] != digest:
        raise ValueError("Different archived composite controller")
    policy = V4_POLICY if digest == V4_SHA256 else POLICY
    if identity["time_grid"] != policy["name"] or identity["time_control_parameters"] != policy:
        raise ValueError("Mismatched composite controller policy")
    return policy


def controlled_interval(model, record, proposed_dt, *, on_trial=None, observer=control.observe,
                        minimum_macro_dt=None):
    last = {}

    def capture(trial):
        last.clear()
        last.update(trial)
        if on_trial:
            on_trial(trial)

    try:
        return event.controlled_interval(model, record, proposed_dt, on_trial=capture,
                                         observer=observer, minimum_macro_dt=minimum_macro_dt)
    except StartupTimeFailure as exc:
        if (minimum_macro_dt is not None or not last.get("scores")
                or not all(map(math.isfinite,last["scores"].values()))
                or max(last["scores"].values()) <= 1 or last.get("error_ratio") != max(last["scores"].values())
                or last.get("accepted", True) or not last.get("complete_rejected_state_rollback_exact")
                or "right" not in last or "numerical_failure" in last
                or len(exc.trials) + 2 > POLICY["maximum_trials"]):
            raise
        trials = list(exc.trials)

    source = model.checkpoint()
    start, end = model.time_s, last["target_s"]
    if source != last["source_checkpoint"] or start != last["start_s"] or not end > start:
        raise RuntimeError("Composite integration requires the exact rejected interval source")
    before = copy.deepcopy(record)
    history = copy.deepcopy(model.pool.history)
    mapping = copy.deepcopy(model.pool.last_mapping)

    def reset():
        model.restore_checkpoint(source)
        model.pool.history = copy.deepcopy(history)
        model.pool.last_mapping = copy.deepcopy(mapping)
        if model.checkpoint() != source or record != before:
            raise RuntimeError("Incomplete composite rollback")

    def view(cp):
        data = observer(model)
        if model.checkpoint() != cp:
            raise RuntimeError("Observer changed composite state")
        return data

    passed = 0
    detail = None
    try:
        # The two-half path was fully computed and logged by V3. Use it
        # solely as an estimator reference, never as a numerical initial state.
        right = last["right"]["checkpoint"]
        if right["time_s"] != end:
            raise RuntimeError("Inconsistent composite comparison endpoint")
        model.restore_checkpoint(right)
        previous = view(right)
        whole = event.summed_reports([last["left"], last["right"]])
        for n in POLICY["rim_panels"]:
            if len(trials) >= POLICY["maximum_trials"]:
                break
            reset()
            frames = []
            detail = dict(start_s=start, target_s=end, dt_s=end-start, trial=len(trials),
                          source_checkpoint=source, source_checkpoint_sha256=last["source_checkpoint_sha256"],
                          event="composite", trigger=last["dominant"], panels=n, accepted=False, frames=frames)
            for i in range(1, n+1):
                t = start+(end-start)*i/n if i < n else end
                if not model.time_s < t <= end:
                    raise TotalNewtonFailure("Invalid physical composite node")
                report = model.step(t-model.time_s)
                if model.time_s != t:
                    raise RuntimeError("Missed physical composite node")
                frames.append(dict(checkpoint=model.checkpoint(), report=report,
                                   nonlinear_iterations=copy.deepcopy(model.iteration_log),
                                   rejected_chemical_trials=copy.deepcopy(model.rejected_chemical_trials)))
            current = view(frames[-1]["checkpoint"])
            scores, diagnostics, weights = control.error_components(
                previous, current, whole,
                (event.summed_reports(frames[:n//2]), event.summed_reports(frames[n//2:])),
                record, dt=end-start, start_time=start, horizon=model.config["end_time_s"])
            if not all(map(math.isfinite, scores.values())):
                raise RuntimeError("Nonfinite composite integration scores")
            dominant = max(scores, key=scores.get)
            passed = passed+1 if scores[dominant] <= 1 else 0
            accept = passed >= POLICY["consecutive_passes"]
            detail.update(accepted=accept, scores=scores, dominant=dominant, error_ratio=scores[dominant],
                          diagnostic_only=diagnostics, Fe_weights=weights, consecutive_passes=passed)
            if not accept:
                previous, whole = current, event.summed_reports(frames)
                reset()
                detail["complete_rejected_state_rollback_exact"] = True
            if on_trial:
                on_trial(detail)
            trials.append({k: v for k, v in detail.items() if k not in ("source_checkpoint", "frames")})
            if accept:
                return dict(frames=frames, dt_s=end-start, source_checkpoint=source, trials=trials,
                            source_pool_history=history, source_pool_mapping=mapping, event=True,
                            next_dt_s=min(model.config["dt_s"], 2*(end-start)/n))
        raise StartupTimeFailure("Composite budget exhausted without two passes", trials)
    except (TotalNewtonFailure, IcdrKernelError) as exc:
        reset()
        if detail is None or (isinstance(exc, IcdrKernelError) and exc.status != 6):
            raise
        detail.update(numerical_failure=repr(exc), complete_rejected_state_rollback_exact=True,
                      last_nonlinear_trial=getattr(model, "last_nonlinear_trial", None),
                      nonlinear_iterations=copy.deepcopy(model.iteration_log))
        if on_trial:
            on_trial(detail)
        trials.append({k: v for k, v in detail.items() if k not in ("source_checkpoint", "frames")})
        raise StartupTimeFailure("Composite nonlinear failure", trials) from exc
    except BaseException:
        reset()
        raise


def checkpoint_frame(model, record, pool, next_dt):
    payload = event.checkpoint_frame(model, record, pool, next_dt)
    payload["time_controller"].update(mode=POLICY["name"], parameters=copy.deepcopy(POLICY))
    return payload


def restore_frame(model, payload, pool, *, policy=POLICY):
    ctrl = payload["time_controller"]
    if policy not in (V4_POLICY, POLICY) or ctrl["mode"] != policy["name"] or ctrl["parameters"] != policy:
        raise ValueError("Different composite controller")
    return event.restore_frame(model, dict(payload, time_controller=dict(
        ctrl, mode=event.POLICY["name"], parameters=event.POLICY)), pool)
