"""Append-only trajectory tables with a small in-memory tail and a private spill file."""
from __future__ import annotations

import json
from tempfile import TemporaryFile
import zlib


class Rows:
    """Mutable through the current persist call. Sealed rows become read-only JSON.

    The spill file is local to the job, is never consumed for recovery, and closes
    with the worker. The last committed entry retains its identity for TableJournal.
    """
    def __init__(self, folder, chunk=128):
        self._stream = TemporaryFile(mode="w+b", dir=folder)
        self._chunk = chunk
        self._index = []
        self._buffer = []
        self._count = 0
        self._tail = None

    def __len__(self):
        return self._count + len(self._buffer)

    def append(self, row):
        self._buffer.append(row)

    def extend(self, rows):
        self._buffer.extend(rows)

    def clear(self):
        if self._count:
            raise ValueError("cannot replace committed rows")
        self._buffer.clear()

    def seal(self):
        if len(self._buffer) < self._chunk:
            return
        self._stream.seek(0, 2)
        raw = json.dumps(self._buffer, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf8")
        block = zlib.compress(raw, 1)
        start = self._stream.tell()
        if self._stream.write(block) != len(block):
            raise OSError("short write to private row cache")
        self._index.append((self._count, len(self._buffer), start, len(block)))
        self._count += len(self._buffer)
        self._tail = self._buffer[-1]
        self._buffer.clear()

    def _range(self, start, stop):
        if start < self._count:
            for first, size, offset, nbytes in self._index:
                if first >= stop:
                    break
                if first + size > start:
                    self._stream.seek(offset)
                    rows = json.loads(zlib.decompress(self._stream.read(nbytes)))
                    yield from rows[max(0, start - first):stop - first]
        if stop > self._count:
            yield from self._buffer[max(0, start - self._count):stop - self._count]

    def __iter__(self):
        return self._range(0, len(self))

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step != 1:
                return list(self)[key]
            return list(self._range(start, stop))
        if key < 0:
            key += len(self)
        if not 0 <= key < len(self):
            raise IndexError(key)
        if key >= self._count:
            return self._buffer[key - self._count]
        if key + 1 == self._count:
            return self._tail
        return next(self._range(key, key + 1))

    def close(self):
        self._stream.close()
