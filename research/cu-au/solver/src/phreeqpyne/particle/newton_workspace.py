"""Opt-in acceleration of finite differences and backtracking in one v3 process.

All transport still executes in the native library. The only work that may
overlap is chemistry for different already-loaded, independent RM domains.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, ExitStack
import ctypes
from hashlib import sha256
from struct import pack
from threading import local
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np


def _groups(domains, workers):
    """Assign a domain to just one slot, in stable input order."""
    slots = {}
    groups = [[] for _ in range(workers)]
    for i, domain in enumerate(domains):
        slot = slots.setdefault(domain, len(slots) % workers)
        groups[slot].append(i)
    return [g for g in groups if g]


def _buffer(rows, shape):
    data = np.ascontiguousarray(rows, dtype=np.float64)
    if data.shape != shape:
        raise ValueError(f"expected native transport array {shape}")
    if not data.flags.writeable or not data.flags.aligned:
        data = data.copy()
    # from_buffer owns a reference to the ndarray through the native call.
    return (ctypes.c_double * data.size).from_buffer(data)


@contextmanager
def array_io(kernel, evaluator):
    """Use contiguous float64 buffers only within the original _assemble."""
    previous = evaluator._assemble
    active = False
    zeros = {}

    def assemble(self, *args, **kwargs):
        nonlocal active
        active = True
        try:
            return previous(self, *args, **kwargs)
        finally:
            active = False

    def matrix(method):
        def load(k, rows):
            k._call(method, _buffer(rows, (k.n_shells, k.n_elements)))
        return load

    def clear(k):
        size = k.n_shells * k.n_elements
        if size not in zeros:
            zeros[size] = (ctypes.c_double * size)()
        k._call("icdr_set_source_mol", zeros[size])

    def totals(k):
        out = np.empty((k.n_shells, k.n_elements), dtype=np.float64)
        k._call("icdr_get_element_totals", (ctypes.c_double * out.size).from_buffer(out))
        return out

    def scoped(fn, fallback):
        def apply(k, *args, **kwargs):
            if active and not kwargs:
                return fn(k, *args)
            return fallback(k, *args, **kwargs)
        return apply

    with ExitStack() as scope:
        scope.enter_context(patch.object(evaluator, "_assemble", assemble))
        for name, fn in (
            ("set_totals", matrix("icdr_set_element_totals")),
            ("set_source_mol", matrix("icdr_set_source_mol")),
            ("clear_source_mol", clear),
            ("totals", totals),
        ):
            scope.enter_context(patch.object(kernel, name, scoped(fn, getattr(kernel, name))))
        yield


class _Commands:
    def __init__(self):
        self.digest = sha256()
        self.count = 0
        self.tls = local()

    def append(self, message):
        pending = getattr(self.tls, "pending", None)
        if pending is not None:
            pending.append(message)
            return
        data = message.encode("utf8")
        self.digest.update(pack("<Q", len(data)))
        self.digest.update(data)
        self.count += 1

    def dispatch(self, pool, groups, states, react):
        out = [None] * len(states)
        sequences = [[] for _ in states]

        def worker(indices):
            for i in indices:
                self.tls.pending = sequences[i]
                try:
                    out[i] = react(states[i])
                except Exception as exc:
                    # Original equilibrate_items applies the zero-seed fallback
                    # and replays later items in that domain, in order.
                    out[i] = exc
                finally:
                    del self.tls.pending

        tasks = []
        try:
            for group in groups:
                tasks.append(pool.submit(worker, group))
        finally:
            # No fallback/rollback can race outstanding work.
            wait(tasks)
        for task in tasks:
            task.result()
        for sequence in sequences:
            for msg in sequence:
                self.append(msg)
        return out


@contextmanager
def install(record, *, reference, workers):
    from .model import batch as batch
    from .model import rm_chemistry as rm

    from phreeqpyne.icdr.native import SphericalDiffusion
    from . import iteration_workspace as v3

    engine, chem = rm.RmDomainEngine, rm.Stage10RmChemistry
    evaluator = batch._BatchEvaluator
    default_batch = chem.react_batch
    send = engine.run_string
    jac = evaluator.jacobian
    full = evaluator.build_full_totals

    stream = _Commands()
    stats = dict(workers=workers, parallel_batches=0, parallel_items=0, jacobians=[],
                 full_templates=0, build_calls=0)
    serial_tables = v3._Table
    local_tables = local()

    class Tables:
        def __init__(self, count):
            self.count = count

        def read(self, domain):
            if not hasattr(local_tables, "buffers"):
                local_tables.buffers = {}
            tables = local_tables.buffers
            if self.count not in tables:
                tables[self.count] = serial_tables(self.count)
            return tables[self.count].read(domain)

    def command(self, text):
        stream.append(text)
        return send(self, text)

    def parallel(self, states):
        states = list(states)
        domains = [s.domain for s in states]
        unique = set(domains)
        if (self.mode != "persistent" or self.threads != 1 or self._api.is_mpi_build
                or len(unique) < 2 or not unique.issubset(self._loaded)
                or not unique.issubset(self._engines)):
            return default_batch(self, states)
        if len({self._engines[d].rm_id for d in unique}) != len(unique):
            raise RuntimeError("RM domain engine alias")
        stats["parallel_batches"] += 1
        stats["parallel_items"] += len(states)
        return stream.dispatch(pool, _groups(domains, workers), states, self.react)

    def build(self, j, active):
        # Nonactive profiles are fixed by _transport_nonactive for the
        # evaluator lifetime. A new result is required for every perturbation.
        templates = getattr(self, "_v4_nonactive", None)
        if templates is None:
            self._v4_nonactive = templates = {}
        if j not in templates:
            templates[j] = full(self, j, np.zeros_like(active))
            stats["full_templates"] += 1
        stats["build_calls"] += 1
        result = templates[j].copy()
        result[:, batch.ACTIVE] = active
        return result

    def timed(self, *args, **kwargs):
        begin, cpu = perf_counter(), process_time()
        try:
            return jac(self, *args, **kwargs)
        finally:
            stats["jacobians"].append(dict(t=float(self.model.time_s), dt=float(self.dt),
                                           wall_s=perf_counter()-begin, cpu_s=process_time()-cpu))


    with ExitStack() as scope:
        scope.enter_context(patch.object(engine, "run_string", command))
        scope.enter_context(patch.object(evaluator, "jacobian", timed))

        if not reference:
            scope.enter_context(array_io(SphericalDiffusion, evaluator))
            scope.enter_context(patch.object(evaluator, "build_full_totals", build))
            if workers > 1:
                pool = scope.enter_context(ThreadPoolExecutor(max_workers=workers,
                                                             thread_name_prefix="icdr-domain"))
                scope.enter_context(patch.object(v3, "_Table", Tables))
                scope.enter_context(patch.object(chem, "react_batch", parallel))
        yield
    if workers > 1 and not stats["parallel_batches"]:
        raise RuntimeError("domain scheduler not exercised")
    stats.update(command_count=stream.count, ordered_sha256=stream.digest.hexdigest())
    record["newton"] = stats
