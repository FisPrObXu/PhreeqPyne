"""Optional Stage 10 v6/v3 adapter. One isolated serial RM process per series.

Import after Stage 10 installs the 15-channel layout. No equilibrium results,
Jacobian, transport solution, or candidate chemistry are reused across commands.
"""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace

from .incremental_csv import TableJournal
from .history import History, HistoryFile


class _Record(dict):
    """Immutable JSON tree shared by snapshots, including nested containers."""

    def _deny(self, *args, **kwargs):
        raise TypeError("committed journal entry is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _deny

    def __deepcopy__(self, memo):
        return self


def _freeze(value):
    if isinstance(value, dict):
        return _Record((k, _freeze(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"unexpected journal value {type(value)}")


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def seal(history, convert):
    if isinstance(history, History):
        history.seal(convert)
        return
    # Seal only at snapshot boundaries. In particular Stage 10 adds N/Acetate
    # to the Stage 9 morph event after appending it to the ledger.
    for i in range(len(history)-1, -1, -1):
        if isinstance(history[i], _Record):
            break
        record = _freeze(convert(history[i]))
        record.encoded = _encode(record)
        history[i] = record


_LOGS = {
    "stage5": "source_log", "stage9": "morph_ledger",
    "rate_control_v3": "rate_control_log",
    "phase_kinetics_v1": "phase_kinetics_log",
}


def checkpoint_digest(checkpoint, convert):
    """Same bytes as the original sorted JSON SHA-256, reuse only sealed leaves."""
    h = sha256()

    def emit(mapping, parent=None):
        h.update(b"{")
        for i, key in enumerate(sorted(mapping)):
            if i:
                h.update(b", ")
            h.update(_encode(key))
            h.update(b": ")
            value = mapping[key]
            if parent is None and key in _LOGS:
                emit(value, key)
            elif _LOGS.get(parent) == key:
                h.update(b"[")
                records = value.encoded_parts() if isinstance(value, History) else value
                for j, record in enumerate(records):
                    if j:
                        h.update(b", ")
                    if isinstance(value, History):
                        h.update(record)
                    else:
                        h.update(record.encoded if isinstance(record, _Record) else _encode(convert(record)))
                h.update(b"]")
            else:
                h.update(_encode(convert(value)))
        h.update(b"}")

    emit(checkpoint)
    return h.hexdigest()


class _Outputs:
    """Collect one persist() call from the pinned v6 runner before appending."""

    def __init__(self, convert, commit_path=None):
        self.journal = TableJournal(convert, commit_path)
        self.batch = {}

    def __call__(self, path, rows):
        if path in self.batch:
            raise RuntimeError(f"duplicate or incomplete persist call at {path}")
        self.batch[path] = rows
        if path.name == "step_conservation_rejected_v6.csv":
            if not {"step_log.csv", "step_conservation_v6.csv", "face_fluxes.csv"} <= {
                    p.name for p in self.batch}:
                raise RuntimeError("incomplete v6 CSV batch")
            self.journal.commit(self.batch)
            self.batch.clear()


@contextmanager
def install(runner, bridge, stats, commit_path=None, *, spill_history=False):
    """Scope the adapter to one runner invocation and restore every binding."""
    from .model import rm_chemistry as rm
    from .model import batch as batch
    from phreeqpyne.particle import coupled_vessel as vessel_module
    from .phase_trials import make_trial_builder
    from phreeqpyne.icdr.performance import NativeBulkEngine

    outputs = _Outputs(runner.json_safe, commit_path)
    original_engine = rm.RmDomainEngine
    adapter = runner.s10sc3
    vessel = adapter.Stage10StepConsRateControlledVesselV6V3
    original_csv = runner.write_csv
    sd = runner.sd
    old_hash = sd.checkpoint_hash
    old_trial = batch.trial_phase_state
    if old_trial is not vessel_module.trial_phase_state:
        raise RuntimeError("unexpected trial implementation")
    trial = make_trial_builder(tuple(batch.SOLVER_PHASES), old_trial)
    stats.update(read_tables=0, duplicate_reads_avoided=0, history_hashes=0, hash_s=0.0)

    class Engine(NativeBulkEngine):
        def __init__(self, api, rm_id, domain):
            actual = original_engine(api, rm_id, domain)
            super().__init__(actual, api.dll_path, bridge)
            self.bridge.pp_detach.restype = None

        def run_string_all_instances(self, command):
            self.rows = None
            return self.actual.run_string_all_instances(command)

        def get_selected_output_array(self):
            if self.rows is None:
                stats["read_tables"] += 1
            else:
                stats["duplicate_reads_avoided"] += 1
            # A caller cannot mutate the per-command copy used by _read().
            return [row.copy() for row in super().get_selected_output_array()]

        def destroy_iphreeqc(self):
            self.rows = None
            return super().destroy_iphreeqc()

    class SealedHistory:
        """Seal accepted rows before either vessel copies its private history."""

        def _seal(self, name):
            records = getattr(self, name)
            if storage is not None and not isinstance(records, History):
                records = History(storage, records)
                setattr(self, name, records)
            seal(records, sd.to_jsonable)

        def snapshot(self):
            # The morph snapshot records only its length for suffix rollback.
            for name in self.snapshot_logs:
                self._seal(name)
            return super().snapshot()

        def checkpoint(self):
            for name in (*self.snapshot_logs, "morph_ledger"):
                self._seal(name)
            return super().checkpoint()

    class EfficientVessel(SealedHistory, vessel):
        snapshot_logs = ("rate_control_log", "phase_kinetics_log", "source_log")

    equilibrium = getattr(runner, "s10sc6", None)
    if equilibrium is not None:
        class EquilibriumVessel(SealedHistory, equilibrium.Stage10StepConsVesselV6):
            snapshot_logs = ("source_log",)

    errors = []

    def checked_hash(model):
        start = perf_counter()
        try:
            result = checkpoint_digest(model.checkpoint(), sd.to_jsonable)
            if stats["history_hashes"] < 2 and result != old_hash(model):
                raise ValueError("checkpoint digest changed")
            stats["history_hashes"] += 1
            return result
        except Exception as exc:
            # The frozen runner treats unavailable rollback hashes as optional.
            errors.append(str(exc))
            raise
        finally:
            stats["hash_s"] += perf_counter() - start

    storage = HistoryFile(commit_path.parent) if spill_history else None
    try:
        batch.trial_phase_state = vessel_module.trial_phase_state = trial
        rm.RmDomainEngine = Engine
        runner.s10sc3 = SimpleNamespace(Stage10StepConsRateControlledVesselV6V3=EfficientVessel)
        if equilibrium is not None:
            # Preserve the frozen audit constants. Leave the shared module untouched.
            runner.s10sc6 = SimpleNamespace(**dict(vars(equilibrium),
                                                   Stage10StepConsVesselV6=EquilibriumVessel))
        sd.checkpoint_hash = checked_hash
        runner.write_csv = outputs
        yield
        if errors or outputs.batch or not stats["history_hashes"] or not stats["read_tables"]:
            raise RuntimeError(f"incomplete optimized execution: {errors[:1]}")
        outputs.journal.close()
        outputs.journal.check()
        stats["phase_fragments"] = trial.cache_info()._asdict()
        stats.update(csv_s=outputs.journal.elapsed, csv_bytes=outputs.journal.bytes_written,
                     schema_rewrites=outputs.journal.schema_rewrites, commits=outputs.journal.commits)
    finally:
        if storage is not None:
            storage.close()
            stats["history_storage"] = dict(blocks=storage.blocks, written_bytes=storage.written,
                                             read_bytes=storage.read, rows_per_block=storage.chunk)
        outputs.journal.close()
        batch.trial_phase_state = vessel_module.trial_phase_state = old_trial
        runner.write_csv = original_csv
        sd.checkpoint_hash = old_hash
        runner.s10sc3 = adapter
        if equilibrium is not None:
            runner.s10sc6 = equilibrium
        rm.RmDomainEngine = original_engine
        outputs.journal.close()
