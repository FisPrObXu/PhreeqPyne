"""MS-MPI point-to-point runtime and worker service loop for stage-10 MPI mode.

Rank layout (TASK_LEDGER_CN.md C18):
  * rank 0 is a coordinator: it builds the model, runs the batched coupled
    solver and owns no PHREEQC engine;
  * ranks 1..N-1 are chemistry workers: each hosts independent PhreeqcRM
    modules per state domain, created in the MPI build with
    ``RM_Create(1, MPI_COMM_SELF)`` so every module runs on its own
    single-task communicator and no collective spans worker ranks.

Messages are pickled Python objects exchanged with MPI_Send/MPI_Recv over
MPI_BYTE on two tags (``TAG_CMD`` coordinator -> worker, ``TAG_RES``
worker -> coordinator), framed as an 8-byte little-endian int64 byte length
followed by the payload bytes.

The wire protocol is::

    {"cmd": "init", "database", "dll", "rm_dll", "mode", "extra_species"}
    {"cmd": "initialize", "solution", "hematite_per_reference_kg",
     "minerals", "gold_only", "domain", "excluded_phases",
     "solution_extras", "pH_charge_mode", "ps"}
    {"cmd": "react", "state"}
    {"cmd": "react_batch", "states": [...], "ps"}
    {"cmd": "reset_engine", "domain"}
    {"cmd": "close"}
    {"cmd": "shutdown"}

Every reply is ``{"ok": True, "result": ...}`` or
``{"ok": False, "error_type": ..., "error": ...}``; ``react_batch`` items
carry per-state results so one failed equilibrium map does not abort the
remaining states of the batch.
"""
from __future__ import annotations

import ctypes
import os
import pickle
import struct
import sys
from typing import Any

MPI_COMM_WORLD = 0x44000000
MPI_COMM_SELF = 0x44000001
MPI_BYTE = 0x4C00010D

TAG_CMD = 101
TAG_RES = 102
_HDR = struct.Struct("<q")
_STATUS_BYTES = 64


class MpiError(RuntimeError):
    """Non-zero return from an msmpi.dll call."""


class Mpi:
    """Thin ctypes wrapper around the msmpi.dll calls needed by stage-10."""

    def __init__(self) -> None:
        try:
            lib = ctypes.WinDLL("msmpi.dll")
        except OSError as exc:
            raise MpiError(f"msmpi.dll is not available: {exc}") from exc
        self.lib = lib
        c_int, c_void_p = ctypes.c_int, ctypes.c_void_p

        def bind(name, argtypes, restype):
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        self._initialized = bind("MPI_Initialized", [ctypes.POINTER(c_int)], c_int)
        self._init = bind("MPI_Init", [c_void_p, c_void_p], c_int)
        self._finalized = bind("MPI_Finalized", [ctypes.POINTER(c_int)], c_int)
        self._finalize = bind("MPI_Finalize", [], c_int)
        self._comm_rank = bind("MPI_Comm_rank", [c_int, ctypes.POINTER(c_int)], c_int)
        self._comm_size = bind("MPI_Comm_size", [c_int, ctypes.POINTER(c_int)], c_int)
        self._barrier = bind("MPI_Barrier", [c_int], c_int)
        self._send = bind("MPI_Send", [c_void_p, c_int, c_int, c_int, c_int, c_int], c_int)
        self._recv = bind(
            "MPI_Recv",
            [c_void_p, c_int, c_int, c_int, c_int, c_int, c_void_p],
            c_int)
        self._status = ctypes.create_string_buffer(_STATUS_BYTES)

        flag = c_int(0)
        self._check(self._initialized(ctypes.byref(flag)), "MPI_Initialized")
        if not flag.value:
            self._check(self._init(None, None), "MPI_Init")
        self.rank = self.comm_rank(MPI_COMM_WORLD)
        self.size = self.comm_size(MPI_COMM_WORLD)

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise MpiError(f"{what} failed with code {rc}")

    def comm_rank(self, comm: int = MPI_COMM_WORLD) -> int:
        out = ctypes.c_int(-1)
        self._check(self._comm_rank(int(comm), ctypes.byref(out)), "MPI_Comm_rank")
        return int(out.value)

    def comm_size(self, comm: int = MPI_COMM_WORLD) -> int:
        out = ctypes.c_int(-1)
        self._check(self._comm_size(int(comm), ctypes.byref(out)), "MPI_Comm_size")
        return int(out.value)

    def barrier(self) -> None:
        self._check(self._barrier(MPI_COMM_WORLD), "MPI_Barrier")

    def _send_buf(self, dest: int, tag: int, data: bytes) -> None:
        if not data:
            return
        buf = ctypes.create_string_buffer(data, len(data))
        rc = self._send(buf, len(data), MPI_BYTE, int(dest), int(tag), MPI_COMM_WORLD)
        self._check(rc, "MPI_Send")

    def _recv_buf(self, source: int, tag: int, n: int) -> bytes:
        buf = ctypes.create_string_buffer(max(int(n), 1))
        rc = self._recv(buf, int(n), MPI_BYTE, int(source), int(tag),
                        MPI_COMM_WORLD, ctypes.byref(self._status))
        self._check(rc, "MPI_Recv")
        return buf.raw[:int(n)]

    def send_bytes(self, dest: int, tag: int, payload: bytes) -> None:
        self._send_buf(dest, tag, _HDR.pack(len(payload)))
        self._send_buf(dest, tag, payload)

    def recv_bytes(self, source: int, tag: int) -> bytes:
        head = self._recv_buf(source, tag, _HDR.size)
        (n,) = _HDR.unpack(head)
        if n < 0:
            raise MpiError(f"negative message length {n} from rank {source}")
        return self._recv_buf(source, tag, n) if n else b""

    def send_obj(self, dest: int, tag: int, obj: Any) -> None:
        self.send_bytes(dest, tag, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

    def recv_obj(self, source: int, tag: int) -> Any:
        return pickle.loads(self.recv_bytes(source, tag))

    def finalized(self) -> bool:
        flag = ctypes.c_int(0)
        self._check(self._finalized(ctypes.byref(flag)), "MPI_Finalized")
        return bool(flag.value)

    def finalize(self) -> None:
        if not self.finalized():
            self._check(self._finalize(), "MPI_Finalize")


def _ok(result: Any = None) -> dict:
    return {"ok": True, "result": result}


def _err(exc: BaseException) -> dict:
    return {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}


def _apply_phase_selection(chem, ps: dict | None) -> None:
    if not ps:
        chem.suppressed_phases = ()
        chem.shell_scope = "all"
        chem.n_shells = None
        chem.phase_selection = None
        return
    chem.suppressed_phases = tuple(ps["suppressed_phases"])
    chem.shell_scope = str(ps["shell_scope"])
    chem.n_shells = None if ps.get("n_shells") is None else int(ps["n_shells"])
    chem.phase_selection = ps["phase_selection"]


def _handle(msg: dict, state: dict, mpi: Mpi) -> tuple[dict, bool]:
    """Execute one command; returns (reply, stop_loop)."""
    cmd = msg.get("cmd")
    if cmd == "shutdown":
        return _ok(), True
    if cmd == "init":
        if state.get("chem") is not None:
            state["chem"].close()
            state["chem"] = None
        from . import rm_chemistry as s10rm
        chem = s10rm.Stage10RmPhaseSelectiveChemistry(
            msg["database"], msg["dll"], rm_dll=msg["rm_dll"],
            extra_species=list(msg["extra_species"]), mode=str(msg["mode"]),
            engine_knobs=msg.get("engine_knobs"))
        if not chem._api.is_mpi_build:
            chem.close()
            raise s10rm.PhreeqcRmError(
                "MPI worker requires the MPI build of PhreeqcRM.dll "
                f"(DLL does not import msmpi.dll: {msg['rm_dll']}; both builds "
                "export RM_GetMpiTasks, so the MPI runtime import is the build marker)")
        state["chem"] = chem
        rm_id = chem._engines["shared"].rm_id
        return _ok({
            "rank": int(mpi.rank),
            "pid": os.getpid(),
            "chem_class": type(chem).__name__,
            "rm_tasks": int(chem._api._rm_get_mpi_tasks(rm_id)),
            "rm_myself": int(chem._api._rm_get_mpi_myself(rm_id)),
        }), False
    chem = state.get("chem")
    if chem is None:
        raise RuntimeError(f"command {cmd!r} received before init")
    if cmd == "initialize":
        chem.solution_extras = dict(msg.get("solution_extras") or {})
        chem.pH_charge_mode = bool(msg.get("pH_charge_mode", True))
        _apply_phase_selection(chem, msg.get("ps"))
        result = chem.initialize(
            msg["solution"], msg["hematite_per_reference_kg"], msg["minerals"],
            gold_only=bool(msg["gold_only"]), domain=str(msg["domain"]),
            excluded_phases=tuple(msg["excluded_phases"]))
        return _ok(result), False
    if cmd == "react":
        return _ok(chem.react(msg["state"])), False
    if cmd == "react_batch":
        _apply_phase_selection(chem, msg.get("ps"))
        items = []
        for st in msg["states"]:
            try:
                items.append({"ok": True, "state": chem.react(st)})
            except Exception as exc:  # per-state error, keep the batch
                items.append({"ok": False, "error_type": type(exc).__name__,
                              "error": str(exc)})
        return _ok(items), False
    if cmd == "reset_engine":
        chem.reset_engine(str(msg["domain"]))
        return _ok(), False
    if cmd == "close":
        chem.close()
        state["chem"] = None
        return _ok(), False
    raise RuntimeError(f"unknown stage-10 MPI command: {cmd!r}")


def worker_main(mpi: Mpi) -> int:
    """Service loop for non-zero ranks; returns the process exit code."""
    if int(mpi.rank) == 0:
        raise MpiError("worker_main must not run on rank 0")
    state: dict[str, Any] = {"chem": None}
    rc = 0
    while True:
        try:
            msg = mpi.recv_obj(0, TAG_CMD)
        except Exception:
            rc = 1
            break
        try:
            reply, stop = _handle(msg, state, mpi)
        except Exception as exc:
            reply, stop = _err(exc), False
        try:
            mpi.send_obj(0, TAG_RES, reply)
        except Exception:
            rc = 1
            break
        if stop:
            break
    chem = state.get("chem")
    if chem is not None:
        try:
            chem.close()
        except Exception:
            pass
    try:
        mpi.finalize()
    except Exception as exc:
        rc = rc or 1
        print(f"worker rank {mpi.rank} MPI finalize failed: {exc}",
              file=sys.stderr, flush=True)
    return rc


def shutdown_workers(mpi: Mpi) -> None:
    """Ask every worker rank to leave its loop, then wait for the acks."""
    workers = list(range(1, int(mpi.size)))
    for w in workers:
        try:
            mpi.send_obj(w, TAG_CMD, {"cmd": "shutdown"})
        except Exception:
            pass
    for w in workers:
        try:
            mpi.recv_obj(w, TAG_RES)
        except Exception:
            pass
