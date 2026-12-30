"""Opt-in serial PhreeqcRM rollback. Physical state is restored by the vessel first."""
from copy import deepcopy

from . import codec
from .cells import require


class AcceptedChemistry:
    """Keep only the most recent accepted point, across speculative pre-solves."""

    def __init__(self, rolling):
        self.rolling = rolling
        self.time = None
        self.count = self.local_calls = 0

    def capture(self, model):
        if model.time_s == self.time:
            return  # pre-solve cache belongs to a candidate at unchanged t
        self.time = model.time_s
        cache, cells = self.rolling.cache, self.rolling.cells
        chem = model.chemistry
        self.history = deepcopy(model._v3_history)
        self.domains = dict(chem._domains)
        self.cells = cells.read(chem)
        self.recent = deepcopy(cache.recent)
        self.basis = cache.capture() if self.time else None
        cache.remember(self.time, self.basis)
        self.signatures = {k: cache.signature(chem._engines[k]) for k in self.cells}
        self.reset_count = dict(getattr(cache, "reset_count", {}))

    def restore(self, model, *, presolve):
        cache, cells = self.rolling.cache, self.rolling.cells
        chem = model.chemistry
        require(model.time_s == self.time and cache.chem is chem, "wrong rollback boundary")
        model._v3_history = deepcopy(self.history)
        model._v3_warm_x = model._v3_precomputed = None
        calls = 0
        if self.basis is not None:
            require(set(self.cells) == chem._loaded, "changed domain set during rejection")
            # A failed trial can leave different primary masters even for identical totals.
            rebuilt = any(cache.signature(chem._engines[k]) != sig for k, sig in self.signatures.items())
            if not rebuilt:
                resets = getattr(cache, "reset_count", {})
                rebuilt = any(resets.get(k, 0) != self.reset_count.get(k, 0) for k in self.cells)
            if rebuilt:
                actions = cache.rebuild(chem, self.basis, rollback=True)
                calls = sum(item["local_equilibrations"] for item in actions.values())
            else:
                cache.recent = deepcopy(self.recent)
            require(codec.digest(cache.capture()) == codec.digest(self.basis), "failed basis rollback")
        else:
            # Before step 1 there are no accepted RUN_CELLS anchors. Rebuild only the
            # pristine domain initializations. No new source term or change of physical time.
            cache.recent.clear()
            for key in set(chem._engines) - self.cells.keys():
                chem._engines.pop(key).destroy_iphreeqc()
                chem._ext_domains.discard(key)
                chem._loaded.discard(key)
            for key in self.cells:
                chem.reset_engine(key)
                engine = chem._engines[key]
                for text in cache.initial[key]:
                    engine._api.rm_run_string(engine.rm_id, text, workers=1, initial=0, utility=0)
                    calls += 1
                chem._loaded.add(key)
        chem._domains = dict(self.domains)
        cells.write(chem, self.cells)
        require(all(cache.signature(chem._engines[k]) == s for k, s in self.signatures.items()),
                "changed basis after rollback")
        if self.basis is not None and rebuilt:
            # A pristine rebuild can allocate new RM handles. Remember them
            # only after verifying the original basis, anchors and cells.
            # Subsequent rejections at the same t reuse this accepted snapshot.
            self.recent = deepcopy(cache.recent)
            self.reset_count = dict(getattr(cache, "reset_count", {}))
        self.count += 1
        self.local_calls += calls
        self.rolling.emit("rollback", time_s=self.time, presolve=presolve, cells=len(self.cells),
                          cells_sha256=codec.digest(self.cells), basis_sha256=codec.digest(self.signatures),
                          local_commands=calls)
