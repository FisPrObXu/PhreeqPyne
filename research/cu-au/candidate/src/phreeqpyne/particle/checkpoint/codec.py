"""Canonical ledger encoding and state restoration."""
from hashlib import sha256
import json
import os
import numpy as np

def encode(value):
    # Preserve insertion order, including nested ledger rows. It affects the frozen file hashes.
    return json.dumps(value, ensure_ascii=False, sort_keys=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(encode(value)).hexdigest()


def match(saved, current):
    delta = [k for k in saved.keys() | current.keys()
             if k not in saved or k not in current or digest(saved[k]) != digest(current[k])]
    if delta:
        raise ValueError("prefix mismatch: " + ", ".join(sorted(delta)))


def restore(model, saved):
    model.restore_checkpoint(saved["model"])
    model._v3_history = [dict(h, x=[np.asarray(a, dtype=float) for a in h["x"]])
                         for h in saved["history"]]
    model._v3_precomputed = model._v3_warm_x = None



def publish(path, payload):
    """Only a fully written, flushed file can replace the previous commit."""
    pending = path.with_suffix(".pending")
    data = encode({"v": 1, "sha256": digest(payload), "payload": payload})
    with pending.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)


def load_commit(path):
    if path.suffix != ".json":
        raise ValueError("not a published checkpoint")
    data = json.loads(path.read_bytes())
    if data["v"] != 1 or digest(data["payload"]) != data["sha256"]:
        raise ValueError("checkpoint integrity")
    payload = data["payload"]
    if type(payload["step"]) is not int or payload["step"] <= 0:
        raise ValueError("invalid boundary")
    return payload
