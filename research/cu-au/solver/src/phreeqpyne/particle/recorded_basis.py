"""Optional, explicitly registered recovery of the M1 m8 B phosphorus transition.

Only after a normal rebuild fails, reinitialize a PHREEQC workspace with the
unaltered sequence of local inputs from the verified trajectory. Physical
inventories and original chemistry cells are always restored by the v7 caller.
"""
from __future__ import annotations

import base64
import json

from .checkpoint import basis, chemistry, codec, order
from .checkpoint.cells import require
from .runtime import sha, verify_runtime

ANCHORS = "1e5eb13087036e03e0c9aaed58da02f617d7fb2cb530e4101b6fd1595c082904"


def verified_inputs(path):
    sha(path, ANCHORS)
    data = json.loads(path.read_bytes())
    require(data["runtime"] == verify_runtime() and data["domain"] == "B_single_100um_main_class0_shell6"
            and data["indices"] == list(range(314,330)) and len(data["records"]) == 16,
            "unregistered transition")
    return data


def recovery_class(data, emit):
    class PhosphorusRecovery(chemistry.RollingBasis):
        def rebuild(self, chem, saved, *, rollback=False):
            from .model import rm_chemistry as rm
            key = data["domain"]
            try:
                return super().rebuild(chem, saved, rollback=rollback)
            except ValueError as failure:
                if not str(failure).startswith("unrecovered primary "+key+": "):
                    raise
                prior = str(failure)
            target = saved[key][-1]["signature"]
            # Only a matching topology and primary can reuse this transition.
            order.swaps(data["target"],target)
            require(self.initial[key] == data["initial"], "changed domain initialization")
            chem.reset_engine(key)
            engine = chem._engines[key]

            def apply(text):
                engine._api.rm_run_string(engine.rm_id, text, workers=1, initial=0, utility=0)

            for text in self.initial[key]:
                apply(text)
            chem._loaded.add(key)
            for record in data["records"]:
                raw = base64.b64decode(record["solution"],validate=True)
                require(self.cells.load(engine.rm_id,raw,len(raw)) == 0, "transition cell load")
                apply(basis.build(record["parameters"],chem,rm))
            selected = self.signature(engine)
            plan = order.swaps(selected,target)
            # The ordinary rollback path checks this signature again, applies
            # only secondary permutations and re-registers the new RM handle.
            actions = super().rebuild(chem,saved,rollback=True)
            require(self.signature(chem._engines[key]) == target and
                    codec.digest(self.capture()) == codec.digest(saved), "changed basis after transition")
            n = len(data["initial"]) + len(data["records"])
            actions[key]["local_equilibrations"] += n
            emit(dict(domain=key,rollback=rollback,accepted_s=self.accepted_s,commands=n,
                      source=ANCHORS,failed_attempt=prior,selected=selected,swaps=plan,target=target,
                      basis_sha256=codec.digest(saved)))
            return actions

    return PhosphorusRecovery
