"""Bounded local initialization for the persistent PhreeqcRM domains."""
import base64
from collections import deque
from contextlib import contextmanager
import ctypes
from unittest.mock import patch

from . import order as direct
from . import basis
from .cells import BASE, sha, require

# One pair of actual evaluations (entry, most recent) per distinct workspace.
# No simulation state outside the domain and no transport or Newton iterations.
HISTORY = 5


def prior_transitions(saved, key):
    """Try the recorded starts of earlier local workspaces after a redox switch.

    Repeated S switches can otherwise hide the Cu or N transition. Each pair
    starts from two complete recorded cell inputs, neither is a continuation
    state. The last primary must still be selected by PHREEQC itself.
    """
    local = saved[key]
    seen = set()
    for other, records in saved.items():
        if other == key:
            continue
        for entry in records:
            for side in ("first", "last"):
                for earlier in local[:-1]:
                    pair = entry[side], earlier[side]
                    ids = tuple(id(x) for x in pair)
                    if ids not in seen:
                        seen.add(ids)
                        yield pair



def compatible_series(saved, key, target):
    """Newest first, one domain per reset. Different primary masters cannot be swapped."""
    for other, records in saved.items():
        if other == key:
            continue
        seeds = []
        for entry in reversed(records):
            try:
                direct.swaps(entry["signature"], target)
            except ValueError:
                continue
            seeds.append(entry["first"])
        if len(seeds) >= 2:
            yield seeds


def earlier_inputs(saved, previous, key, decode):
    """Pair evicted inputs with local commands from two consecutive acceptances.

    At most 2*HISTORY per domain as seeds times 4*HISTORY local
    commands. Identical input cells and commands are tried only once.
    The order is independent of the insertion order of saved mappings.
    """
    def samples(domains):
        for name in sorted(domains):
            for record in domains[name]:
                for slot in ("first", "last"):
                    yield name, decode(record[slot])

    seen, local, seeds = set(), {}, []
    for domains in (saved, previous):
        for name, sample in samples(domains):
            if sample in seen:
                continue
            seen.add(sample)
            if name == key:
                local[sample] = None
            if domains is previous:
                seeds.append(sample)
    for seed in seeds:
        for driver in local:
            yield seed, driver


class RollingBasis(basis.Basis):
    def __init__(self, cells):
        super().__init__(cells)
        self.recent = {}
        self.initial = {}
        self.previous = None
        self.accepted = None
        self.accepted_s = None
        self.reset_count = {}

    def previous_at(self, time_s):
        return self.previous if self.accepted_s == time_s else self.accepted

    def remember(self, time_s, basis):
        """One preceding accepted basis, never a rejected pre-solve."""
        if self.accepted_s is not None:
            require(time_s > self.accepted_s, "non-increasing accepted basis time")
            self.previous = self.accepted
        self.accepted, self.accepted_s = basis, time_s

    def restore_previous(self, state, saved, chem, rm):
        if state is not None:
            require(isinstance(state, dict) and state.keys() == saved.keys(), "previous domain set")
            require(all(isinstance(v, list) and 0 < len(v) <= HISTORY for v in state.values()),
                    "previous anchor count")
            for records in state.values():
                for record in records:
                    require(isinstance(record, dict) and set(record) == {"first", "last", "signature"}
                            and isinstance(record["signature"], str) and record["signature"],
                            "invalid previous anchor")
                    for side in ("first", "last"):
                        item = record[side]
                        require(isinstance(item, dict) and set(item) == {"parameters", "solution"}
                                and isinstance(item["solution"], str)
                                and 0 < len(base64.b64decode(item["solution"], validate=True)) <= len(self.buffer),
                                "invalid previous cell")
                        params = item["parameters"]
                        require(isinstance(params, dict) and set(params) == {"phases", "amounts", "props"}
                                and all(isinstance(values, list) for values in params.values()),
                                "invalid previous inputs")
                        basis.build(params, chem, rm)
        self.previous = state

    @contextmanager
    def watch(self):
        from ..model import rm_chemistry as rm
        original = rm.RmDomainEngine.run_string
        original_reset = rm.Stage10RmChemistry.reset_engine

        def command(engine, text):
            chem, key = self.chem, engine.domain
            if chem is None:
                self.initial.setdefault(key, []).append(text)
            # A failed feasible trial can reset a known domain, followed by a
            # successful first full replay (not yet in _loaded). The old bank
            # belongs to the destroyed handle. Record the actual replay input
            # at its existing END boundary, not an invented post-solve anchor.
            if (chem is not None and key not in chem._loaded and key in self.recent
                    and "SOLUTION_MODIFY 1" in text and "RUN_CELLS" in text):
                require(text.count("SOLUTION_MODIFY 1") == 1,
                        "unexpected native replay shape")
                prefix, tail = text.split("SOLUTION_MODIFY 1", 1)
                require(prefix.rstrip().endswith("END") and "SOLUTION_RAW" in prefix,
                        "replay prefix is not complete native RAW input")
                lines = tail.splitlines()
                start = lines.index(" -totals")
                end = lines.index("RUN_CELLS")
                props = [line.split() for line in lines[:start] if line.strip()]
                require([row[0] for row in props] ==
                        ["-total_h", "-total_o", "-cb", "-mass_water"],
                        "unexpected replay properties")
                totals = [line.split() for line in lines[start+1:end]]
                require([row[0] for row in totals] == list(rm.STAGE10_ELEMENTS),
                        "unexpected replay components")
                tp = rm._raw_temperature_pressure(prefix)
                require([key for key, value in tp] == ["-temp", "-pressure"],
                        "missing replay temperature or pressure")
                parameters = dict(phases=rm._phase_definitions(prefix),
                                  props=[value for key, value in tp]
                                        + [float(row[1]) for row in props],
                                  amounts=[float(row[1]) for row in totals])
                canonical = basis.build(parameters, chem, rm)
                require(basis.parse(canonical, chem, rm) == parameters,
                        "noncanonical replay anchor")
                # Execute the original two simulations in the same order,
                # separated only at their already-existing END boundary.
                original(engine, prefix)
                n = self.cells.save(engine.rm_id, self.buffer, len(self.buffer))
                require(n > 0, "missing pre-equilibrium replay cell")
                sample = (self.buffer[:n], canonical)
                result = original(engine, "SOLUTION_MODIFY 1" + tail)
                signature = self.signature(engine)
                bank = self.recent[key]
                bank.append([engine.rm_id, signature, sample, sample])
                return result
            if (chem is None or key not in chem._loaded
                    or "SOLUTION_MODIFY 1" not in text or "RUN_CELLS" not in text):
                return original(engine, text)
            n = self.cells.save(engine.rm_id, self.buffer, len(self.buffer))
            require(n > 0, "missing pre-equilibrium state")
            sample = (self.buffer[:n], text)
            result = original(engine, text)
            signature = self.signature(engine)
            bank = self.recent.setdefault(key, deque(maxlen=HISTORY))
            if not bank or bank[-1][:2] != [engine.rm_id, signature]:
                bank.append([engine.rm_id, signature, sample, sample])
            else:
                bank[-1][-1] = sample
            return result

        def reset(chemistry, domain):
            if chemistry is self.chem:
                self.reset_count[domain] = self.reset_count.get(domain, 0) + 1
            return original_reset(chemistry, domain)

        with patch.object(rm.RmDomainEngine, "run_string", command), \
                patch.object(rm.Stage10RmChemistry, "reset_engine", reset):
            yield

    def capture(self):
        from ..model import rm_chemistry as rm
        def encode(sample):
            raw, text = sample
            return dict(solution=base64.b64encode(raw).decode("ascii"),
                        parameters=basis.parse(text, self.chem, rm))
        out = {}
        for k in sorted(self.chem._loaded):
            bank = self.recent[k]
            e = self.chem._engines[k]
            require(bank[-1][:2] == [e.rm_id, self.signature(e)], "stale basis")
            out[k] = [dict(signature=sig, first=encode(first), last=encode(last))
                      for _, sig, first, last in bank]
        return out

    def rebuild(self, chem, saved, *, rollback=False):
        from ..model import rm_chemistry as rm
        def decode(item):
            raw = base64.b64decode(item["solution"], validate=True)
            return raw, basis.build(item["parameters"], chem, rm)

        path = BASE / "rm_basis_order.dll"
        sha(path, direct.ORDER)
        dll = ctypes.CDLL(str(path))
        align = dll.pyneral_secondary_swap
        align.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
        align.restype = ctypes.c_int
        require(set(saved) == chem._loaded and len(saved) == self.cells.expected_domains, "changed domain set")
        events = {}
        for key, items in saved.items():
            engine = chem._engines[key]
            require(0 < len(items) <= HISTORY, "anchor count")
            bank = deque(([engine.rm_id, item["signature"], decode(item["first"]), decode(item["last"])]
                          for item in items), maxlen=HISTORY)
            _, target, first, last = bank[-1]
            self.recent[key] = bank

            def pristine():
                nonlocal engine, count
                chem.reset_engine(key)
                engine = chem._engines[key]
                for text in self.initial[key]:
                    engine._api.rm_run_string(engine.rm_id, text, workers=1, initial=0, utility=0)
                    count += 1
                chem._loaded.add(key)
                for item in bank:
                    item[0] = engine.rm_id

            def candidates():
                nonlocal engine, count
                if rollback:
                    # The accepted workspace can still have its correct primary
                    # after a rejection that changed only a neighbouring shell.
                    yield []
                yield [(first, True)]
                yield [(first, False)]
                # Preserve the observed direction of redox basis transitions.
                # Trying unrelated pairs out of order can select a different N basis.
                if len(bank) > 1:
                    yield [(row[2], True) for row in bank]
                    yield [(sample, True) for row in bank for sample in row[2:]]
                yield [(last, True)]
                if len(bank) > 1:
                    for offset in range(2, len(bank)+1):
                        recent = list(bank)[-offset:]
                        yield [(row[3], True) for row in recent[:-1]] + [(first, True)]
                        yield [(row[2], True) for row in recent]
                # A trial can switch a Cu or N primary irreversibly in the current
                # workspace. Recreate just this domain, then replay bounded local
                # anchors on the pristine engine. Never edit master slot zero.
                require(key in self.initial, "missing pristine domain input")
                for group in ([(first, True)], [(row[2], True) for row in bank],
                              [(sample, True) for row in bank for sample in row[2:]]):
                    pristine()
                    yield group
                # Only a workspace seed. Another domain in this same snapshot
                # may have reached the same primary from the opposite side.
                # Its aqueous solution never becomes a physical state: the
                # caller reloads and verifies every original domain cell.
                for other, records in saved.items():
                    if other == key:
                        continue
                    for record in reversed(records):
                        try:
                            direct.swaps(record["signature"], target)
                        except ValueError as exc:
                            if str(exc) != "changed primary":
                                continue
                            # A different S primary can coexist with the target Cu
                            # primary. Follow that anchor by the target's own input.
                            yield [(decode(record["first"]), True), (first, True)]
                            yield [(decode(record["last"]), True), (last, True)]
                            continue
                        for kind in ("first", "last"):
                            sample = decode(record[kind])
                            yield [(sample, True)]
                            yield [(sample, True), (first, True)]
                for pair in prior_transitions(saved, key):
                    yield [(decode(sample), True) for sample in pair]
                # A fast sequence of S basis changes can evict the input that
                # originally selected Cu or N. Try only real recorded inputs of
                # the preceding accepted state, followed by a local input.
                if self.previous:
                    order = [key] + [other for other in self.previous if other != key]
                    for other in order:
                        for record in self.previous[other]:
                            for label in ("first", "last"):
                                seed = decode(record[label])
                                yield [(seed, True), (bank[0][2], True)]
                                yield [(seed, True), (last, True)]

                # Last resort for coupled primary changes. In a fresh local
                # workspace, try real input pairs from one compatible domain.
                # The second command sets the local analytical totals while
                # retaining PHREEQC's preceding initial guesses. The physical
                # cell is always restored from the snapshot by the caller.
                for series in compatible_series(saved, key, target):
                    pristine()
                    for seed in series:
                        yield [(decode(seed), True), (first, False)]

                # Build the same primary via the recorded first input of a
                # different domain with that topology. Only the PHREEQC workspace
                # is being initialized, never the accepted cell contents.
                for driver, rows in saved.items():
                    if driver == key:
                        continue
                    try:
                        direct.swaps(rows[-1]["signature"], target)
                    except ValueError:
                        continue
                    trigger = decode(rows[-1]["first"])
                    for series in compatible_series(saved, driver, target):
                        pristine()
                        for seed in series:
                            yield [(decode(seed), True), (trigger, False)]

                # Aqueous bulk and a mineral-bearing shell need not have the
                # same phase topology. Only use a *recorded* seed and a local
                # analytical input, never an edited oxidation state. The final
                # topology and master slots must still pass direct.swaps.
                # Keep this fallback after all previously supported paths.
                for source, anchors in saved.items():
                    if source == key:
                        continue
                    pristine()
                    for side in ("first", "last"):
                        seed = decode(anchors[-1][side])
                        for row in bank:
                            yield [(seed, True), (row[2], False)]

                # Only an otherwise fatal rollback or restart reaches this
                # path. A domain may have lost its Cu transition to repeated
                # S transitions since the preceding accepted state. Try the
                # remaining distinct inputs in their recorded order, retaining
                # PHREEQC's working guesses between the two commands.
                if self.previous is not None:
                    # Use another domain's path only with byte-identical
                    # initialization and exactly the same requested signature.
                    paths = [key] + [k for k in sorted(saved) if k != key
                                     and saved[k][-1]["signature"] == target
                                     and self.initial.get(k) == self.initial[key]]
                    for path_key in paths:
                        pristine()
                        for seed, driver in earlier_inputs(saved, self.previous, path_key, decode):
                            yield [(seed, True), (driver, False)]

            count = 0
            for group in candidates():
                for (raw, text), load in group:
                    if load:
                        require(self.cells.load(engine.rm_id, raw, len(raw)) == 0, "bad anchor")
                    engine._api.rm_run_string(engine.rm_id, text, workers=1, initial=0, utility=0)
                    count += 1
                sig = self.signature(engine)
                try:
                    plan = direct.swaps(sig, target)
                    break
                except ValueError:
                    # This is only a candidate. A trial can remove a mineral or
                    # change species membership. Never align an incompatible
                    # topology: rebuild and check another candidate instead.
                    continue
            else:
                raise ValueError(f"unrecovered primary {key}: {sig} vs {target}")
            for change in plan:
                require(align(engine.rm_id, *change) == 0, "secondary order mismatch")
            require(self.signature(engine) == target, "basis mismatch " + key)
            events[key] = dict(local_equilibrations=count, swaps=plan)
        self.chem = chem
        return events
