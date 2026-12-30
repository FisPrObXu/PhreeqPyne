"""Private, append-only storage for sealed worker histories, never used for restart."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import operator
from tempfile import TemporaryFile
import zlib


@dataclass(frozen=True, slots=True)
class _Block:
    start: int
    offset: int
    ordered_size: int
    ordered_digest: bytes
    canonical_size: int
    canonical_digest: bytes


class HistoryFile:
    """One owner per worker. Immutable slices can be shared by rollback snapshots."""
    def __init__(self, folder, chunk=64):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("invalid history block length")
        self.chunk = chunk
        self.stream = TemporaryFile(mode="w+b", dir=folder)
        self.written = self.read = self.blocks = 0

    def close(self):
        self.stream.close()

    def put(self, start, rows):
        if len(rows) != self.chunk:
            raise ValueError("incomplete history block")
        # Rolling segments preserve insertion order. Legacy rollback hashes instead
        # use sorted keys and default separators. Neither representation can replace
        # the other without a full parse of every record on every trial.
        ordered = zlib.compress(json.dumps(rows, ensure_ascii=False, separators=(",", ":"),
                                           allow_nan=False).encode("utf8"), 1)
        canonical = b", ".join(row.encoded for row in rows)
        offset = self.stream.seek(0, 2)
        for data in (ordered, canonical):
            if self.stream.write(data) != len(data):
                raise OSError("short write in private history")
            self.written += len(data)
        self.blocks += 1
        return _Block(start, offset, len(ordered), sha256(ordered).digest(),
                      len(canonical), sha256(canonical).digest())

    def data(self, block, *, canonical=False):
        if canonical:
            offset = block.offset + block.ordered_size
            size, expected = block.canonical_size, block.canonical_digest
        else:
            offset = block.offset
            size, expected = block.ordered_size, block.ordered_digest
        self.stream.seek(offset)
        raw = self.stream.read(size)
        self.read += len(raw)
        if len(raw) != size or sha256(raw).digest() != expected:
            raise ValueError("damaged private history")
        return raw


class History(list):
    """List contract used by model snapshots: append, read and rollback a suffix.

    Each block occupies the original number of slots, all referencing a single
    descriptor. The physical tail remains ordinary rows until the next seal.
    Snapshots never depend on a mutable file position or overwrite old blocks.
    """
    def __init__(self, storage, rows=()):
        super().__init__(rows)
        self._storage = storage
        self._sealed = 0

    def __deepcopy__(self, memo):
        result = type(self)(self._storage)
        memo[id(self)] = result
        result._sealed = self._sealed
        # Only descriptors and already frozen entries may be shared.
        result.extend(list.__getitem__(self, slice(0, self._sealed)))
        result.extend(deepcopy(list.__getitem__(self, slice(self._sealed, None)), memo))
        return result

    def seal(self, convert=lambda x: x):
        # AppendLog.read supplies JSON-native values without a model converter.
        from .efficiency import seal
        chunk = self._storage.chunk
        if self._sealed < len(self):
            tail = list.__getitem__(self, slice(self._sealed, None))
            seal(tail, convert)
            list.__setitem__(self, slice(self._sealed, None), tail)
        while len(self)-self._sealed >= chunk:
            at = self._sealed
            span = slice(at, at+chunk)
            block = self._storage.put(at, list.__getitem__(self, span))
            list.__setitem__(self, span, [block]*chunk)
            self._sealed += chunk

    def _block(self, at):
        item = list.__getitem__(self, at)
        if not isinstance(item, _Block) or item.start != at:
            raise ValueError("private history index mismatch")
        return item

    def _load(self, at):
        from .efficiency import seal
        rows = json.loads(zlib.decompress(self._storage.data(self._block(at))))
        if len(rows) != self._storage.chunk:
            raise ValueError("private history row count")
        seal(rows, lambda x: x)
        return rows

    def encoded_parts(self):
        for i in range(0, self._sealed, self._storage.chunk):
            yield self._storage.data(self._block(i), canonical=True)
        for i in range(self._sealed, len(self)):
            yield list.__getitem__(self, i).encoded

    def _range(self, start, stop):
        chunk = self._storage.chunk
        for at in range(start//chunk*chunk, min(stop, self._sealed), chunk):
            yield from self._load(at)[max(0, start-at):stop-at]
        for i in range(max(start, self._sealed), stop):
            yield list.__getitem__(self, i)

    def __iter__(self):
        return self._range(0, len(self))

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, stride = key.indices(len(self))
            if stride != 1:
                return list(self)[key]
            return list(self._range(start, stop)) if start < stop else []
        i = operator.index(key)
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError(key)
        if i >= self._sealed:
            return list.__getitem__(self, i)
        chunk = self._storage.chunk
        return self._load(i//chunk*chunk)[i % chunk]

    def __delitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("only history suffix rollback is supported")
        first, stop, step = key.indices(len(self))
        if step != 1 or stop != len(self):
            raise TypeError("only history suffix rollback is supported")
        if first < self._sealed:
            at = first//self._storage.chunk*self._storage.chunk
            if first > at:
                list.__setitem__(self, slice(at, first), self._load(at)[:first-at])
            self._sealed = at
        list.__delitem__(self, key)

    def _deny(self, *args, **kwargs):
        raise TypeError("sealed history supports append and suffix rollback only")

    __setitem__ = clear = insert = pop = remove = reverse = sort = __imul__ = _deny
