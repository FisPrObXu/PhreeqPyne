"""Build trial RAW inputs without copying previous chemistry guesses.

Cache literal fragments only. No chemical amount, aqueous state, or reaction
result can be returned by the cache. The phase order is supplied by the caller.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import re

import numpy as np

from phreeqpyne.icdr.linked import ChemicalState, split_phase_blocks


_FIELD = re.compile(r"(?m)^(\s*-(moles|initial_moles|delta)\s+)([^\s\n]+)")


def make_trial_builder(phases, reference):
    indices = {name: i for i, name in enumerate(phases)}

    @lru_cache(maxsize=256)
    def literals(block):
        """Only the two mole slots vary. Delta is always reset to zero."""
        matches = list(_FIELD.finditer(block))
        if len(matches) != 3 or {m[2] for m in matches} != {"moles", "initial_moles", "delta"}:
            raise ValueError("incomplete or duplicate phase fields")
        parts, offset = [""], 0
        for match in matches:
            parts[-1] += block[offset:match.start(3)]
            if match[2] == "delta":
                parts[-1] += "0"
            else:
                parts.append("")
            offset = match.end(3)
        parts[-1] += block[offset:]
        return tuple(parts)

    def trial(base, phase_guess, aqueous):
        if (type(base) is not ChemicalState or getattr(phase_guess, "shape", None) != (len(indices),)
                or set(vars(base)) != {"domain", "diagnostics", "raw", "amounts"}):
            return reference(base, phase_guess, aqueous)
        if not np.all(np.isfinite(phase_guess)) or np.any(phase_guess < 0):
            raise ValueError("Invalid phase iterate")
        fluid, header, blocks, footer = split_phase_blocks(base.raw)
        if blocks.keys() != indices.keys():
            raise ValueError("Phase accessibility differs")
        out = [fluid, header]
        for name, block in blocks.items():
            amount = format(phase_guess[indices[name]], ".17g")
            out.append(amount.join(literals(block)))
        out.append(footer)
        diag = base.diagnostics
        if type(diag) is dict and all(type(v) in (str, float, int, bool, type(None)) for v in diag.values()):
            diag = diag.copy()
        else:
            diag = deepcopy(diag)
        return ChemicalState("".join(out), np.asarray(aqueous).tolist(), diag, base.domain)

    trial.cache_info = literals.cache_info
    return trial
