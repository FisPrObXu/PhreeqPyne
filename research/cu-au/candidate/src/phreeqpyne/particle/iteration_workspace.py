"""Per-process accelerators for the pinned, single-threaded Stage B v2 adapter.

No memoization of equilibria, transport fields, step acceptance or rollback.
Scope candidate-only overrides to the equilibrium batch (including Jacobians).
"""
from __future__ import annotations

import copy
import ctypes
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from phreeqpyne.icdr import linked

_SCALARS = frozenset((float, int, bool, str, type(None), np.float64))


def copy_diagnostics(values):
    # np.float64 includes the solver charge residual. It is immutable but
    # triggers a recursive copy of the entire dictionary in the v1 builder.
    if (type(values) is dict and all(type(x) in _SCALARS for x in values.values())
            and all(type(k) is str for k in values)):
        return values.copy()
    return copy.deepcopy(values)


def copy_trial(state):
    if (type(state) is linked.ChemicalState and type(state.amounts) is list
            and type(state.raw) is str and type(state.domain) is str
            and set(vars(state)) == {"raw", "amounts", "diagnostics", "domain"}
            and all(type(x) in _SCALARS for x in state.amounts)
            and type(state.diagnostics) is dict
            and all(type(x) in _SCALARS for x in state.diagnostics.values())
            and all(type(k) is str for k in state.diagnostics)):
        return linked.ChemicalState(state.raw, state.amounts.copy(),
                                    state.diagnostics.copy(), state.domain)
    return copy.deepcopy(state)


class _Table:
    """Reuse buffers only. Check every byte of headings and read fresh values."""

    def __init__(self, count):
        self.header = ctypes.create_string_buffer(32768)
        self.values = (ctypes.c_double * count)()
        self.labels = None

    def read(self, engine):
        n = engine.bridge.pp_table(engine.context, self.header, len(self.header),
                                   self.values, len(self.values))
        if n == -2:
            return engine.actual.get_selected_output_array()
        if n < 0:
            raise RuntimeError(f"Native selected-output bridge failed: {n}")
        labels = self.header[:n]
        if labels != self.labels:
            names = [s.decode("utf8") for s in labels.split(b"\0")[:-1]]
            if len(names) != len(self.values):
                raise ValueError("invalid selected output layout")
            self.names = names
            self.labels = labels
        return [self.names.copy(), self.values[:]]


@contextmanager
def install(runner, record, *, check=False):
    from .model import batch as batch
    from .model import rm_chemistry as rm
    from .model import phase_selection as selection
    from phreeqpyne.icdr.performance import NativeBulkEngine
    from . import phase_trials

    before = batch.equilibrate_items
    original_table = NativeBulkEngine.get_selected_output_array
    original_split = linked.split_phase_blocks
    original_defs = rm._phase_definitions
    tables = {}
    active = False
    errors = []
    counts = dict(batches=0, tables=0, selected=0, copies=0, checks=0, definitions=0)

    def same(a, b, name):
        if a != b:
            errors.append(name)
            raise RuntimeError(f"workspace mismatch: {name}")
        counts["checks"] += 1

    def read_table(engine):
        if not active or engine.rows is not None:
            return original_table(engine)
        count = engine.actual.column_count
        if count not in tables:
            tables[count] = _Table(count)
        rows = tables[count].read(engine)
        if check:
            same(rows, original_table(engine), "selected output")
        counts["tables"] += 1
        engine.rows = rows
        return rows

    def clone(diag):
        result = copy_diagnostics(diag)
        if check:
            same(result, copy.deepcopy(diag), "diagnostics")
        counts["copies"] += 1
        return result

    class TrialCopies:
        def __getattr__(self, name):
            return getattr(copy, name)

        def deepcopy(self, value, *args, **kwargs):
            if not active or type(value) is not linked.ChemicalState or args or kwargs:
                return copy.deepcopy(value, *args, **kwargs)
            state = copy_trial(value)
            counts["selected"] += 1
            if check:
                same(state, copy.deepcopy(value), "inaccessible stock")
            return state

    # The selector, react_accessible and its recursive call inspect exactly
    # the same phase strings. Keep only one batch, never expose shared dicts.
    split_cache = {}

    def split(raw):
        if not active:
            return original_split(raw)
        if raw not in split_cache:
            split_cache[raw] = original_split(raw)
        fluid, header, blocks, footer = split_cache[raw]
        return fluid, header, blocks.copy(), footer

    @lru_cache(maxsize=256)
    def block_definition(block):
        # Reuse the original validator for SI, equality and allowed phases.
        return tuple(original_defs("EQUILIBRIUM_PHASES_RAW 1\n" + block + "  -eltList\n"))

    def definitions(raw):
        # A masked input is a fresh RAW string, absent from v2's prepared
        # trial table. Use only exact blocks already parsed by the selector.
        parts = split_cache.get(raw)
        if parts is not None:
            fluid, header, blocks, footer = parts
            if (blocks and "-component" not in header and "  -eltList" not in header
                    and header.startswith("EQUILIBRIUM_PHASES_RAW")
                    and footer.startswith("  -eltList")
                    and fluid + header + "".join(blocks.values()) + footer == raw):
                result = [item for block in blocks.values() for item in block_definition(block)]
                if check:
                    same(result, original_defs(raw), "phase definitions")
                counts["definitions"] += 1
                return result
        return original_defs(raw)

    def items(*args, **kwargs):
        nonlocal active
        if active:
            raise RuntimeError("nested equilibrium workspace")
        active = True
        counts["batches"] += 1
        try:
            return before(*args, **kwargs)
        finally:
            split_cache.clear()
            active = False

    with ExitStack() as scope:
        for target, name, replacement in (
            (phase_trials, "deepcopy", clone),
            (linked, "copy", TrialCopies()),
            (selection, "split_phase_blocks", split),
            (linked, "split_phase_blocks", split),
            (rm, "_phase_definitions", definitions),
            (NativeBulkEngine, "get_selected_output_array", read_table),
            (batch, "equilibrate_items", items),
        ):
            scope.enter_context(patch.object(target, name, replacement))
        yield
    if errors or not counts["tables"] or not counts["batches"]:
        raise RuntimeError(f"incomplete workspace: {errors[:1]}, {counts}")
    counts["blocks"] = block_definition.cache_info()._asdict()
    record["workspace"] = counts
