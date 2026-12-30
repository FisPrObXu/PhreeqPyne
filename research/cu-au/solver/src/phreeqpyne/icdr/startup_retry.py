"""V15-only proposal controller. Reuse the frozen estimator and transactions."""
import copy
import math

from . import startup_control as original
from .startup_control import StartupTimeFailure, commit_accepted

POLICY = dict(original.POLICY, name="V15BoundedRetryV2",
              accepted_state="two actual V15 physical half steps",
              retry="Use the original proposal unless it skips the floor. Then halve, trying the floor once.")


def controlled_interval(model, record, proposed_dt, *, on_trial=None,
                        observer=original.observe, minimum_macro_dt=None):
    dt = min(float(proposed_dt), model.config["dt_s"])
    floor = (min(dt, POLICY["practical_macro_floor_s"]) if minimum_macro_dt is None
             else minimum_macro_dt)
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("A positive finite macro floor is required")
    history = []

    def publish(trial):
        if on_trial:
            on_trial(dict(trial, trial=len(history)))

    for index in range(POLICY["maximum_trials"]):
        try:
            # One exact whole/two-half comparison. V1 rolls back before it
            # signals rejection. All scores, nonlinear gates and observers
            # are evaluated by V1 on this same source.
            accepted = original.controlled_interval(
                model, record, dt, on_trial=publish, observer=observer, minimum_macro_dt=dt)
        except StartupTimeFailure as failure:
            if len(failure.trials) != 1:
                raise
            trial = dict(failure.trials[0], trial=index)
            history.append(trial)
            if dt <= floor:
                raise StartupTimeFailure("No acceptable proposal at practical floor", history) from failure
            factor = (.5 if "numerical_failure" in trial
                      else max(.1, .8 / math.sqrt(trial["error_ratio"])))
            proposal = dt * factor
            dt = proposal if proposal >= floor else max(.5 * dt, floor)
            continue
        accepted["trials"] = history + [dict(accepted["trials"][0], trial=index)]
        return accepted
    raise StartupTimeFailure("Bounded time trial budget exhausted", history)


def checkpoint_frame(model, record, pool, next_dt):
    payload = original.checkpoint_frame(model, record, pool, next_dt)
    payload["time_controller"].update(mode=POLICY["name"], parameters=copy.deepcopy(POLICY))
    return payload


def restore_frame(model, payload, pool):
    ctrl = payload["time_controller"]
    if ctrl["mode"] != POLICY["name"] or ctrl["parameters"] != POLICY:
        raise ValueError("Different bounded retry policy")
    # Only the frozen serialization checks are shared. No saved proposal,
    # chemical state, physical time, or flux is converted between solvers.
    compatible = dict(payload, time_controller=dict(ctrl, mode=original.POLICY["name"],
                                                    parameters=original.POLICY))
    return original.restore_frame(model, compatible, pool)
