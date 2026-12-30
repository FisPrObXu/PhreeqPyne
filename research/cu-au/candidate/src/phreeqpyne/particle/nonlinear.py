"""Exact, opt-in Stage B candidate evaluation in one isolated serial process.

Transient states expose only the phase inventory to the pinned v3 evaluator.
The complete DUMP is retained, and expanded before a solution can be cached
or committed. No chemistry result or input guesses survive across solves.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import lru_cache
from time import perf_counter
from types import MethodType
from unittest.mock import patch

import numpy as np

from phreeqpyne.icdr.linked import ChemicalState, phase_amounts, scale_raw_extensive, split_phase_blocks


def _number(raw, field):
    key = "\n  -" + field + " "
    start = raw.index(key) + len(key)
    return float(raw[start:raw.index("\n", start)])


def phase_view(raw, phases):
    """Extract DUMP moles in file order. Unknown formats take the full path."""
    blocks = raw.split("\n  -component ")
    if len(blocks) != len(phases) + 1:
        return None
    names, values = [], []
    for part in blocks[1:]:
        name = part[:part.find("\n")].strip()
        key = "\n      -moles "
        pos = part.find(key)
        if pos < 0 or part.find(key, pos + 1) >= 0:
            return None
        start = pos + len(key)
        value = part[start:part.find("\n", start)].strip()
        if not value or " " in value or "\t" in value:
            return None
        names.append(name)
        values.append(f"  -component {name}\n      -moles {value}\n")
    if set(names) != set(phases):
        return None
    return tuple(names), "EQUILIBRIUM_PHASES_RAW 1\n" + "".join(values) + "  -eltList\n"


class _Candidate(ChemicalState):
    """Local phase projection, never supplied to PHREEQC or a checkpoint."""

    def __init__(self, dump, view, amounts, diagnostics, scale, inactive=()):
        self.names, raw = view
        super().__init__(raw, amounts, diagnostics)
        self.dump = dump
        self.scale = scale
        self.adjusted = None
        self.inactive = inactive
        self.merged = None

    def put_back(self, phases, vector, aqueous):
        # Called once for the inaccessible Hem stock in _finish_equilibrate.
        if self.adjusted is not None or vector.shape != (len(phases),):
            raise ValueError("unexpected phase restoration")
        if not np.all(np.isfinite(vector)) or np.any(vector < 0):
            raise ValueError("Invalid phase iterate")
        if self.inactive:
            # react_accessible already inserted the original inactive blocks.
            self.merged = self.raw
            self.names = tuple(phase_amounts(self.raw))
            if set(self.names) != set(phases):
                raise ValueError("incomplete phase merge")
        self.adjusted = vector.copy()
        self.amounts = np.asarray(aqueous).tolist()
        self.raw = "".join(f"-component {p}\n-moles {vector[phases.index(p)]:.17g}\n"
                           for p in self.names)
        return self

    def expand(self, trial):
        full = scale_raw_extensive(self.dump, 1.0 / self.scale)
        if self.inactive:
            fluid, header, active, _ = split_phase_blocks(full)
            _, _, merged, footer = split_phase_blocks(self.merged or self.raw)
            full = fluid + header + "".join(
                block if name in self.inactive else active[name] for name, block in merged.items()
            ) + footer
        state = ChemicalState(full, self.amounts.copy(), self.diagnostics.copy(), self.domain)
        if self.adjusted is not None:
            state = trial(state, self.adjusted, self.amounts)
        if list(phase_amounts(state.raw).items()) != list(phase_amounts(self.raw).items()):
            raise RuntimeError("expanded candidate phase inventory differs")
        return state


@contextmanager
def accelerate(runner, record, *, check=False):
    """Install *inside* v1.install(). Keep diagnostic checks and fallback order."""
    from .model import chemistry as chem
    from .model import batch as batch
    from .model import rm_chemistry as rm
    from .model import solver as solver
    from . import coupled_vessel, phase_trials

    phases = tuple(batch.SOLVER_PHASES)
    channels = chem.STAGE10_CHANNELS
    totals = tuple((channels.index(e), f"total_{e}_mol_per_reference_kg")
                   for e in (*chem.STAGE10_ELEMENTS, "H", "O"))
    scale = chem.CHEMISTRY_EXTENSIVE_SCALE
    original_read = rm.Stage10RmChemistry._read
    original_install = solver.install_v3_solver
    original_trial = batch.trial_phase_state
    original_items = batch.equilibrate_items
    original_tp = rm._raw_temperature_pressure
    cached_split = lru_cache(maxsize=32)(phase_trials.split_phase_blocks)
    cached_tp = lru_cache(maxsize=32)(original_tp)
    counters = dict(read=0, projected=0, expanded=0, checked=0, full=0,
                    expand_s=0., compiled=0)
    original_definitions = rm._phase_definitions
    prepared = {}

    @lru_cache(maxsize=32)
    def layout(raw):
        return tuple((name, si, phases.index(name))
                     for name, si, _ in original_definitions(raw))

    def definitions(raw):
        entry = prepared.pop(raw, None)
        if entry is None:
            return original_definitions(raw)
        fields, vector = entry
        counters["compiled"] += 1
        result = [(name, si, float(vector[i])) for name, si, i in fields]
        if check and result != original_definitions(raw):
            errors.append("phase definitions differ")
            raise RuntimeError(errors[-1])
        return result
    active = False
    errors = []

    def read(self):
        if not active or self.mode != "persistent" or self.threads != 1:
            return original_read(self)
        data = self.engine.get_selected_output_array()
        if len(data) < 2:
            return original_read(self)
        diagnostics = dict(zip(map(str, data[0]), map(float, data[-1])))
        if not all(key in diagnostics for _, key in totals):
            return original_read(self)
        if check:
            reference = original_read(self)
            raw = reference.raw
        else:
            self.engine.run_string("DUMP\n -solution 1\n -equilibrium_phases 1\nEND\n")
            raw = self.lib.GetDumpString(self.engine.id_).decode()
        # As in Stage10Chemistry._read, all twelve totals use the unrounded
        # selected-output doubles. Charge and water use the original DUMP.
        amounts = [0.] * len(channels)
        for index, key in totals:
            amounts[index] = diagnostics[key]
        cb = _number(raw, "cb")
        amounts[chem._IDX_CHARGE_POS] = max(cb, 0.)
        amounts[chem._IDX_CHARGE_NEG] = max(-cb, 0.)
        amounts[chem._IDX_WATER] = _number(raw, "mass_water")
        if check and (amounts != reference.amounts or diagnostics != reference.diagnostics):
            errors.append("selected output differs from the full parser")
            raise RuntimeError(errors[-1])
        counters["read"] += 1
        selector = getattr(self, "_ps_inactive", None)
        inactive = tuple(selector(self.engine.domain)) if selector else ()
        view = phase_view(raw, set(phases).difference(inactive))
        if view is not None:
            counters["projected"] += 1
            return _Candidate(raw, view, amounts, diagnostics, scale, inactive)
        counters["full"] += 1
        return ChemicalState(raw, amounts, diagnostics)

    def trial(base, vector, aqueous):
        if isinstance(base, _Candidate):
            return base.put_back(phases, vector, aqueous)
        result = original_trial(base, vector, aqueous)
        if active and type(base) is ChemicalState and len(prepared) < 32:
            # Match the exact trial text. Suppression changes the text, so
            # those inputs still use the standard parser.
            prepared[result.raw] = layout(base.raw), vector.copy()
        return result

    def items(*args, **kwargs):
        nonlocal active
        if active:
            raise RuntimeError("concurrent or nested candidate evaluation")
        active = True
        try:
            results = original_items(*args, **kwargs)
            if check:
                for state, _, _ in results:
                    if isinstance(state, _Candidate):
                        state.expand(original_trial)
                        counters["checked"] += 1
            return results
        except Exception as exc:
            if check and "expanded candidate" in str(exc):
                errors.append(str(exc))
            raise
        finally:
            prepared.clear()
            active = False

    def install(model, **kwargs):
        original_install(model, **kwargs)
        original_solve = model._solve

        def solve(self, dt):
            ev, n = original_solve(dt)
            start = perf_counter()
            for states in ev["eq_states"]:
                for i, state in enumerate(states):
                    if isinstance(state, _Candidate):
                        try:
                            states[i] = state.expand(original_trial)
                        except Exception as exc:
                            errors.append(str(exc))
                            raise
                        counters["expanded"] += 1
            counters["expand_s"] += perf_counter() - start
            return ev, n

        model._solve = MethodType(solve, model)

    def temperature(raw):
        # The cached input ends at the assembly marker, as in the parser.
        return list(cached_tp(raw.partition("EQUILIBRIUM_PHASES_RAW")[0]))

    with ExitStack() as scope:
        scope.enter_context(patch.object(phase_trials, "split_phase_blocks", cached_split))
        scope.enter_context(patch.object(rm, "_raw_temperature_pressure", temperature))
        scope.enter_context(patch.object(rm, "_phase_definitions", definitions))
        scope.enter_context(patch.object(coupled_vessel, "trial_phase_state", trial))
        scope.enter_context(patch.object(batch, "trial_phase_state", trial))
        scope.enter_context(patch.object(batch, "equilibrate_items", items))
        scope.enter_context(patch.object(rm.Stage10RmChemistry, "_read", read))
        scope.enter_context(patch.object(solver, "install_v3_solver", install))
        yield
    if errors or not counters["read"] or (counters["projected"] and not counters["expanded"]):
        raise RuntimeError(f"candidate optimization not verified: {errors[:1]}, {counters}")
    counters["layouts"] = cached_split.cache_info()._asdict()
    counters["temperatures"] = cached_tp.cache_info()._asdict()
    record["candidate"] = counters
