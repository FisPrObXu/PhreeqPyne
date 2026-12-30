"""Daily or user-selected simulated-second checkpoints at accepted outer boundaries.

Start each process in a new, empty v7 case directory. Pass --resume-dir for
the preceding process. A planned interruption is opt-in for batch verification.
"""
import base64
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter, process_time

from . import cells as hot
from . import codec as codec
from . import chemistry as chemistry
from . import store as store
from .cells import require

LOGS = {
    "stage5": "source_log", "stage9": "morph_ledger",
    "rate_control_v3": "rate_control_log",
    "phase_kinetics_v1": "phase_kinetics_log",
}
DAY = 86400
INTERRUPTED = 75


def eligible(state):
    model, ctrl = state["model"], state["dt_ctrl"]
    return (state["step_index"] > 0 and ctrl["entries"] and ctrl["entries"][-1]["event"] == "accept"
            and ctrl["entries"][-1]["time_s"] == model.time_s
            and model._v3_precomputed is None and model._v3_warm_x is None)


def check_ledger(rows, step, rejected, t):
    steps, rejects = rows["step_log"], rows["rejection_rows"]
    require(step == len(steps) > 0 and steps[-1]["time_s"] == t and len(rejects) == rejected,
            "inconsistent time or row counts")
    require(all(r["step_index"] == i and r["accepted"] and r["step_conservation_v6_passed"]
                for i, r in enumerate(steps, 1)), "non-accepted or failed step")
    require(len(rows["step_conservation_rows"]) == 12 * step
            and all(r["checkpoint_rollback_equal"] is True for r in rejects),
            "incomplete audit or rollback")


def safe_days(records, allowed, t):
    expected = sorted(d for d in allowed | {0} if d * DAY <= t + 1e-4)
    require([r["day"] for r in records] == expected, "milestone coverage")
    for r in records:
        day = r["day"]
        require(r["file"] == f"ckpt_day{day:03d}.json" and abs(r["time_s"] - day * DAY) < 1e-4,
                "milestone identity")


def check_bytes(row, data):
    require(len(data) == row["bytes"] and sha256(data).hexdigest() == row["sha256"],
            "milestone integrity")


def verify_output(commit, step, rejected):
    tables = commit["tables"]
    require(tables["step_log.csv"]["rows"] == step
            and tables.get("rejections.csv", {"rows": 0})["rows"] == rejected
            and tables["step_conservation_v6.csv"]["rows"] == step * 12,
            "committed CSV and checkpoint counts disagree")
    for record in tables.values():
        require(record["bytes"] >= 0 and len(record["sha256"]) == 64, "invalid output cursor")


def split_logs(snapshot):
    # Preserve original dictionary order. Never detach entries from the live model.
    model = dict(snapshot)
    tables = {}
    for section, name in LOGS.items():
        if section not in model:
            continue
        model[section] = dict(model[section])
        tables[name] = model[section][name]
        model[section][name] = []
    return model, tables


class Rolling:
    def __init__(self, args, inputs):
        self.inputs = inputs
        self.import_v70 = args.import_v70
        self.case = Path.cwd().resolve()
        self.source = args.resume_dir.resolve() if args.resume_dir else None
        self.period = args.interval_s
        self.stop = args.interrupt_at
        self.end = args.hours * 3600
        require(self.period > 0 and (self.stop is None or 0 < self.stop < self.end),
                "invalid checkpoint cadence or stop")
        self.journal = store.AppendLog(self.case)
        self.previous = None
        self.last_time = self.day_count = 0
        self.first = True
        self.initial_rejected = self.initial_step = 0
        self.restore_seconds = 0.0
        self.started = perf_counter()

    def emit(self, action, **data):
        row = dict(action=action, pid=os.getpid(), cpu_s=process_time(),
                   elapsed_s=perf_counter() - self.started, **data)
        with (self.case / "rolling.jsonl").open("ab") as stream:
            stream.write(codec.encode(row) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    @contextmanager
    def watch(self):
        self.cells = hot.Cells()
        self.cells.expected_domains = self.inputs["shells"] + 1
        self.cache = chemistry.RollingBasis(self.cells)
        with self.cache.watch():
            yield

    def begin(self, runner, state):
        begin = perf_counter()
        model = state["model"]
        if self.source is None:
            self.cache.chem = model.chemistry
            self.emit("start", time_s=0, step=0, rejected=0)
            return state["step_index"], *(state[k] for k in hot.MAXIMA)

        image, rejected = store.newest(self.source)
        saved = image.state
        if self.import_v70:
            from .compat import check_archive
            check_archive(image, self.inputs)
        else:
            codec.match(saved["inputs"], self.inputs)
        t = saved["time_s"]
        require(0 < t < self.end and (self.stop is None or self.stop > t), "continuation window")
        require(saved["solver"] == runner.json_safe(model._v3_solver_cfg), "changed solver")
        ctrl = saved["controller"]
        require(ctrl["entries"][-1]["event"] == "accept" and ctrl["entries"][-1]["time_s"] == t,
                "unsafe controller")
        records = saved["milestones"]
        safe_days(records, state["checkpoint_days"], t)
        require(state["checkpoint_manifest"] == records[:1], "different day zero")
        day_index = 0

        def restore_day(item):
            nonlocal day_index
            row = records[day_index]
            data = base64.b64decode(item["content"], validate=True)
            require(item["file"] == row["file"], "out of order")
            check_bytes(row, data)
            path = state["ckpt_dir"] / row["file"]
            if day_index:
                with path.open("xb") as stream:
                    stream.write(data)
            check_bytes(row, path.read_bytes())
            day_index += 1

        rows = {key: state[key] for key in hot.ROWS}
        for table in rows.values():
            table.clear()
        rows.update({name: saved["model"][sec][name] for sec, name in LOGS.items() if sec in saved["model"]})
        self.journal.read(image, rows, restore_day)
        require(day_index == len(records), "incomplete stored days")
        check_ledger(rows, saved["step"], saved["rejected"], t)
        if not self.import_v70:
            verify_output(saved["output_commit"], saved["step"], saved["rejected"])
        state["checkpoint_manifest"][:] = records
        state["dt_ctrl"].clear()
        state["dt_ctrl"].update(ctrl)
        state["current_front"].clear()
        state["current_front"].update(saved["front"])
        codec.restore(model, saved)
        if self.inputs["rollback"] == "rm_cells_v1":
            require("previous_basis" in saved, "missing previous accepted chemical basis")
            require(saved["step"] <= 1 or saved["previous_basis"] is not None, "empty previous basis")
            from ..model import rm_chemistry as rm
            self.cache.restore_previous(saved["previous_basis"], saved["basis"], model.chemistry, rm)
        setup = self.cache.rebuild(model.chemistry, saved["basis"])
        self.cells.write(model.chemistry, saved["cells"])
        require(codec.digest(self.cache.capture()) == codec.digest(saved["basis"]), "basis re-export")
        require(model.time_s == t and codec.digest(runner.json_safe(model.checkpoint()))
                == codec.digest(saved["model"]), "physical roundtrip")
        require(codec.digest(runner.json_safe(model._v3_history)) == codec.digest(saved["history"]),
                "solver history")
        store.carry(image, self.case, restored=self.journal.blocks)
        self.previous, self.last_time, self.day_count = image.checksum, t, day_index
        self.initial_step, self.initial_rejected = saved["step"], saved["rejected"]
        self.restore_seconds = perf_counter() - begin
        self.emit("restore", generation=saved["generation"], time_s=t, step=saved["step"],
                  restore_s=self.restore_seconds,
                  rejected=saved["rejected"], checksum=image.checksum, invalid_slots=rejected,
                  source=str(image.path), setup=setup, milestones=[r["day"] for r in records])
        return saved["step"], *(saved["maxima"][k] for k in hot.MAXIMA)

    def boundary(self, runner, state):
        model = state["model"]
        t = float(model.time_s)
        if self.first:
            require(t == self.last_time, "prefix replay")
            self.emit("first_trial", time_s=t, dt_s=state["dt"])
            self.first = False
        stopping = self.stop is not None and t >= self.stop
        due = (math.floor(self.last_time / self.period) + 1) * self.period
        if not (stopping or t >= due) or not eligible(state):
            return
        start = perf_counter()
        step = state["step_index"]
        hot.require_accepted(state)
        rejected = len(state["rejection_rows"])
        check_ledger(state, step, rejected, t)
        records = state["checkpoint_manifest"]
        safe_days(records, state["checkpoint_days"], t)
        days = []
        for row in records[self.day_count:]:
            data = (state["ckpt_dir"] / row["file"]).read_bytes()
            check_bytes(row, data)
            days.append(dict(file=row["file"], content=base64.b64encode(data).decode("ascii")))
        current, logs = split_logs(model.checkpoint())
        tables = {key: state[key] for key in hot.ROWS}
        tables.update(logs)
        size = self.journal.extend(tables, days)
        output_commit = json.loads((self.case / "output_commit.json").read_bytes())
        verify_output(output_commit, step, rejected)
        gen = len(self.journal.blocks)
        payload = dict(generation=gen, previous=self.previous, inputs=self.inputs,
                       output_commit=output_commit,
                       step=step, rejected=rejected, time_s=t, milestones=records,
                       counts=self.journal.counts, model=runner.json_safe(current),
                       history=runner.json_safe(model._v3_history),
                       solver=runner.json_safe(model._v3_solver_cfg), controller=state["dt_ctrl"],
                       maxima={k: state[k] for k in hot.MAXIMA}, front=state["current_front"],
                       cells=self.cells.read(model.chemistry), basis=self.cache.capture())
        if self.inputs["rollback"] == "rm_cells_v1":
            payload["previous_basis"] = self.cache.previous_at(t)
            require(step <= 1 or payload["previous_basis"] is not None, "missing previous basis")
        path, digest = store.publish(self.case, payload, self.journal.blocks)
        self.emit("save", generation=gen, checksum=digest, previous=self.previous,
                  step=step, rejected=rejected, time_s=t, dt_s=state["dt"], bytes=path.stat().st_size,
                  delta_bytes=size, segment_bytes=self.journal.blocks[-1].size,
                  seconds=perf_counter() - start, milestones=[r["day"] for r in records])
        self.previous, self.last_time, self.day_count = digest, t, len(records)
        if stopping:
            self.emit("interrupt", checksum=digest, time_s=t)
            os._exit(INTERRUPTED)  # only the opt-in, isolated test worker itself
