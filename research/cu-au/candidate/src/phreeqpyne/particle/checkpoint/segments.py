"""Immutable delta blocks and a small, atomic two-slot checkpoint index."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re

from .store import require, replace_pending

FORMAT = "pyneral.segmented.v1"


@dataclass(frozen=True)
class Segment:
    root: Path
    digest: str
    size: int

    def __post_init__(self):
        require(isinstance(self.digest, str) and re.fullmatch("[0-9a-f]{64}", self.digest)
                and type(self.size) is int and self.size > 0, "bad segment identity")

    @property
    def path(self):
        return self.root / "segments" / (self.digest + ".z")

    def read(self):
        path = self.path
        require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
                f"missing checkpoint component {path.name}")
        data = path.read_bytes()
        require(len(data) == self.size and sha256(data).hexdigest() == self.digest,
                f"corrupt checkpoint component {path.name}")
        return data

    def descriptor(self):
        return {"sha256": self.digest, "bytes": self.size}


def commit(root: Path, block: bytes) -> Segment:
    """A slot never names a block until the complete compressed data is durable."""
    segment = Segment(root, sha256(block).hexdigest(), len(block))
    path = segment.path
    path.parent.mkdir(exist_ok=True)
    require(not path.parent.is_symlink(), "invalid segments folder")
    if path.exists():
        segment.read()
        return segment
    pending = path.with_suffix(".pending")
    with pending.open("xb") as handle:
        if handle.write(block) != len(block):
            raise OSError("short journal segment")
        handle.flush()
        os.fsync(handle.fileno())
    replace_pending(pending, path)
    return segment


def restore(root: Path, entries):
    require(type(entries) is list and entries, "empty segment index")
    result = []
    for info in entries:
        require(type(info) is dict and set(info) == {"bytes", "sha256"}, "invalid segment")
        block = Segment(root, info["sha256"], info["bytes"])
        block.read()
        result.append(block)
    return result
