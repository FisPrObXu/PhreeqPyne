"""Committed CSV byte ranges for readers. Speculative tails are never visible."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path

from .checkpoint.store import replace_pending


def publish(path, tables, generation):
    entries = {p.name: {"rows": cursor.count, "bytes": cursor.size,
                         "sha256": cursor.digest.hexdigest()} for p, cursor in tables.items()}
    data = {"generation": generation, "tables": entries}
    pending = path.with_suffix(".pending")
    with pending.open("xb") as out:
        out.write(json.dumps(data, sort_keys=True, allow_nan=False).encode("ascii"))
        out.flush()
        os.fsync(out.fileno())
    replace_pending(pending, path)


def read_committed(index: Path, folder: Path, name: str) -> bytes:
    """Read a single stable snapshot, even if another commit occurs during the read."""
    if Path(name).name != name:
        raise ValueError("expected a table basename")
    info = json.loads(index.read_bytes())["tables"][name]
    n = info["bytes"]
    if type(n) is not int or n < 0:
        raise ValueError("invalid committed byte offset")
    with (folder / name).open("rb") as source:
        data = source.read(n)
    if len(data) != n or sha256(data).hexdigest() != info["sha256"]:
        raise ValueError(f"missing or corrupted committed table: {name}")
    return data
