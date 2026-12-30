"""V17 bounded sub-floor adaptive retry for unchanged V16 physical steps.

Independent time-step policy only. All local error weights, physical
equations, chemical database/precision, complete rollback and flux
bookkeeping remain those of startup_control/V16. The practical 20 us
floor is replaced by a smaller finite floor so error-driven proposals
below 20 us are actually tried instead of being clamped upward.
"""
import copy
import math

from . import startup_control as original
from .startup_control import StartupTimeFailure, commit_accepted


POLICY = dict(original.POLICY, name="V17SubfloorAdaptiveV1",
              practical_macro_floor_s=2.5e-7,
              accepted_state="two actual V16 physical half steps",
              retry="Use the original proposal down to a finite 0.25 us floor; no upward clamp.")


def controlled_interval(model, record, proposed_dt, *, on_trial=None,
                        observer=original.observe, minimum_macro_dt=None):
    dt = min(float(proposed_dt), model.config["dt_s"])
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("A positive finite macro proposal is required")
    floor = (min(dt, POLICY["practical_macro_floor_s"]) if minimum_macro_dt is None
             else minimum_macro_dt)
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("A positive finite macro floor is required")
    history = []

    def publish(trial):
        if on_trial:
            on_trial(dict(trial, trial=len(history)))

    for index in range(POLICY["maximum_trials"]):
        previous_dt = dt
        try:
            accepted = original.controlled_interval(
                model, record, dt, on_trial=publish, observer=observer,
                minimum_macro_dt=dt)
        except StartupTimeFailure as failure:
            if len(failure.trials) != 1:
                raise
            trial = dict(failure.trials[0], trial=index)
            history.append(trial)
            if dt <= floor:
                raise StartupTimeFailure(
                    "No acceptable proposal at finite sub-floor limit", history) from failure
            factor = (.5 if "numerical_failure" in trial
                      else max(.1, .8 / math.sqrt(trial["error_ratio"])))
            proposal = dt * factor
            dt = max(proposal, floor)
            if not math.isfinite(dt) or dt <= 0 or dt >= previous_dt:
                raise RuntimeError("Sub-floor retry did not strictly reduce dt")
            continue
        accepted["trials"] = history + [dict(accepted["trials"][0], trial=index)]
        return accepted
    raise StartupTimeFailure("Bounded sub-floor trial budget exhausted", history)


def checkpoint_frame(model, record, pool, next_dt):
    payload = original.checkpoint_frame(model, record, pool, next_dt)
    payload["time_controller"].update(mode=POLICY["name"], parameters=copy.deepcopy(POLICY))
    return payload


def restore_frame(model, payload, pool):
    ctrl = payload["time_controller"]
    if ctrl["mode"] != POLICY["name"] or ctrl["parameters"] != POLICY:
        raise ValueError("Different sub-floor adaptive policy")
    compatible = dict(payload, time_controller=dict(
        ctrl, mode=original.POLICY["name"], parameters=original.POLICY))
    return original.restore_frame(model, compatible, pool)
