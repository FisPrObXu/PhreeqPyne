"""Two self-contained generations. Only verified, committed files are eligible.

One trusted local producer per fresh directory. SHA-256 detects corruption, it
does not authenticate foreign checkpoints. Never deserialize executable objects.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
from time import sleep
import zlib

from . import codec as codec

MAGIC = b"PYNR7\0\r\n"
SIZE = struct.Struct("<Q")
DIGEST_BYTES = 32


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(raw):
    return zlib.compress(raw, 1)


def unpack(block):
    return zlib.decompress(block)


def slot(root, generation):
    return root / f"roll.{generation % 2}.bin"


def pieces(state, blocks):
    yield MAGIC
    for block in (pack(codec.encode(state)), *blocks):
        yield SIZE.pack(len(block))
        yield block


def replace_pending(src, dst):
    # A transient sharing violation can occur on Windows while a reader closes.
    for attempt in range(6):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.025 * 2**attempt)


def publish(root, state, blocks):
    """Replace only the older slot. A failed write cannot invalidate the latest."""
    gen = state["generation"]
    require(type(gen) is int and gen > 0 and gen == len(blocks), "generation")
    from . import segments
    if isinstance(blocks[-1], segments.Segment):
        require(all(isinstance(b, segments.Segment) and b.root == root for b in blocks),
                "mixed or foreign segment references")
        state = dict(state, journal_format=segments.FORMAT,
                     segments=[b.descriptor() for b in blocks])
        blocks = []
    target = slot(root, gen)
    pending = target.with_suffix(".pending")
    h = sha256()
    with pending.open("xb") as stream:
        for raw in pieces(state, blocks):
            if stream.write(raw) != len(raw):
                raise OSError("short checkpoint write")
            h.update(raw)
        if stream.write(h.digest()) != DIGEST_BYTES:
            raise OSError("short checksum write")
        stream.flush()
        os.fsync(stream.fileno())
    replace_pending(pending, target)
    return target, h.hexdigest()


@dataclass
class Image:
    state: dict
    blocks: list
    checksum: str
    path: Path


def load_image(path):
    data = path.read_bytes()
    view = memoryview(data)[:-DIGEST_BYTES]
    digest = sha256(view).digest()
    require(len(view) > len(MAGIC) and digest == data[-DIGEST_BYTES:], "checksum")
    require(view[:len(MAGIC)] == MAGIC, "format")
    pos = len(MAGIC)
    blocks = []
    while pos < len(view):
        require(pos + SIZE.size <= len(view), "block header")
        length, = SIZE.unpack_from(view, pos)
        pos += SIZE.size
        require(0 < length <= len(view) - pos, "block length")
        blocks.append(bytes(view[pos:pos + length]))
        pos += length
    require(blocks, "empty checkpoint")
    state = json.loads(unpack(blocks.pop(0)))
    require(isinstance(state, dict), "metadata")
    if "journal_format" in state:
        from . import segments
        require(state["journal_format"] == segments.FORMAT and not blocks, "mixed journal format")
        blocks = segments.restore(path.parent, state.get("segments"))
    require(blocks, "empty checkpoint")
    gen = state.get("generation")
    require(type(gen) is int and gen == len(blocks) and path == slot(path.parent, gen),
            "generation count or slot")
    return Image(state, blocks, digest.hex(), path)


def newest(root):
    """Skip missing, torn or damaged slots. Never silently change run identity."""
    images, rejected = [], {}
    for n in (0, 1):
        path = slot(root, n)
        if not path.exists():
            continue
        require(path.is_file() and not path.is_symlink(), "invalid slot")
        try:
            images.append(load_image(path))
        except (ValueError, zlib.error) as exc:
            rejected[path.name] = str(exc)
    require(images, f"no intact checkpoint in {root} ({rejected})")
    images.sort(key=lambda image: image.state["generation"])
    if len(images) == 2:
        a, b = images
        require(b.state["generation"] == a.state["generation"] + 1
                and b.state["previous"] == a.checksum
                and a.state["time_s"] < b.state["time_s"], "unrelated generations")
    return images[-1], rejected


def carry(image, destination, *, restored=None):
    """Preserve the accepted recovery point locally before this segment advances."""
    path = slot(destination, image.state["generation"])
    require(not path.exists(), "existing local generation")
    pending = path.with_suffix(".pending")
    data = image.path.read_bytes()
    require(sha256(memoryview(data)[:-DIGEST_BYTES]).hexdigest() == image.checksum
            and data[-DIGEST_BYTES:].hex() == image.checksum, "changed during handoff")
    from . import segments
    if "journal_format" in image.state and restored is not None:
        require([s.descriptor() for s in restored if s.root == destination] ==
                [s.descriptor() for s in image.blocks], "different restored segments")
    elif "journal_format" in image.state:
        for block in image.blocks:
            segments.commit(destination, block.read())
    with pending.open("xb") as out:
        if out.write(data) != len(data):
            raise OSError("short checkpoint copy")
        out.flush()
        os.fsync(out.fileno())
    replace_pending(pending, path)


class AppendLog:
    """Cache already compressed append-only rows, preserving JSON key order."""

    def __init__(self, root=None):
        self.root = root
        self.blocks = []
        self.counts = {}

    def extend(self, tables, days):
        if self.blocks:
            require(self.counts.keys() == tables.keys(), "table schema")
        rows = {}
        for key, table in tables.items():
            old = self.counts.get(key, 0)
            require(len(table) >= old, "shortened " + key)
            rows[key] = table[old:]
        raw = codec.encode(dict(rows=rows, days=days))
        block = pack(raw)
        if self.root is not None:
            from .segments import commit
            block = commit(self.root, block)
        self.blocks.append(block)
        self.counts = {k: len(v) for k, v in tables.items()}
        return len(raw)

    def read(self, image, tables, day_sink):
        require(not self.blocks and not any(tables.values()), "nonempty destination")
        from .segments import Segment, commit
        for block in image.blocks:
            raw = block.read() if isinstance(block, Segment) else block
            part = json.loads(unpack(raw))
            require(part["rows"].keys() == tables.keys(), "table set")
            for key, rows in part["rows"].items():
                require(type(rows) is list, "row type")
                tables[key].extend(rows)
                if hasattr(tables[key], "seal"):
                    tables[key].seal()
            for row in part["days"]:
                day_sink(row)
            self.blocks.append(commit(self.root, raw) if self.root is not None else raw)
        self.counts = {k: len(v) for k, v in tables.items()}
        require(self.counts == image.state["counts"], "table length")
