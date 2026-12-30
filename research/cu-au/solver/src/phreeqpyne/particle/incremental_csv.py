"""Single-writer persistence for Stage 10 append-only audit tables.

The solver owns the lists. Until a new batch arrives, previously committed
records must not be edited. A schema extension reserializes just that table.
This is an in-process write transaction, not a durable restart checkpoint.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import os
from contextlib import ExitStack
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from time import perf_counter


@dataclass
class _Cursor:
    source: list
    count: int
    fields: tuple[str, ...]
    size: int
    tail: object
    digest: object


def _encode(rows, fields, header, convert):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    if header and fields:
        writer.writeheader()
    for row in rows:
        writer.writerow({k: convert(row.get(k)) for k in fields})
    return buf.getvalue().encode("utf-8")


def _store(stream, data):
    if stream.write(data) != len(data):
        raise OSError("short CSV write")
    stream.flush()


class TableJournal:
    """Commit one complete batch. Roll back the entire batch on a write failure."""

    def __init__(self, convert, commit_path=None):
        self.convert = convert
        self.commit_path = commit_path
        self._tables = {}
        self._files = {}
        self._closed = False
        self.bytes_written = self.schema_rewrites = self.commits = 0
        self.elapsed = 0.0
        self._failed = False

    def commit(self, batch: dict[Path, list]) -> None:
        if self._failed or self._closed:
            raise RuntimeError("unrecoverable journal, stop this run")
        started = perf_counter()
        updates = {}
        undo = []
        try:
            for path, rows in batch.items():
                old = self._tables.get(path)
                count = old.count if old else 0
                if old and (rows is not old.source or len(rows) < count
                            or (count and rows[count-1] is not old.tail)):
                    raise ValueError(f"non-append change at {path}")
                if old and len(rows) == count:
                    continue
                keys = dict.fromkeys(old.fields if old else ())
                for row in rows[count:]:
                    keys.update(dict.fromkeys(row))
                if self.commit_path and path.name == "rejections.csv":
                    keys["presolve_attempt"] = None
                fields = tuple(keys)
                rewrite = bool(count and fields != old.fields)
                if rewrite and self.commit_path:
                    raise ValueError(f"cannot change a committed CSV schema: {path}")
                data = _encode(rows if rewrite else rows[count:], fields,
                               rewrite or count == 0, self.convert)
                if not old:
                    self._files[path] = path.open("x+b")
                f = self._files[path]
                if old and f.seek(0, 2) != old.size:
                    raise OSError(f"external modification of {path}")
                backup = None
                if rewrite:
                    f.seek(0)
                    backup = f.read()
                    f.seek(0)
                undo.append((path, old, backup))
                _store(f, data)
                if rewrite:
                    f.truncate()
                digest = old.digest.copy() if old and not rewrite else sha256()
                digest.update(data)
                if self.commit_path:
                    os.fsync(f.fileno())
                updates[path] = _Cursor(rows, len(rows), fields, f.tell(),
                                        rows[-1] if rows else None, digest)
                self.bytes_written += len(data)
                self.schema_rewrites += int(rewrite)
            if self.commit_path:
                from .output_commit import publish
                publish(self.commit_path, self._tables | updates, self.commits + 1)
        except BaseException:
            self._failed = True
            for path, old, backup in reversed(undo):
                if old is None:
                    self._files.pop(path).close()
                    path.unlink()
                else:
                    f = self._files[path]
                    if backup is not None:
                        f.seek(0)
                        _store(f, backup)
                    f.truncate(old.size)
                    f.seek(old.size)
            self._failed = False
            raise
        self._tables.update(updates)
        for cursor in updates.values():
            if hasattr(cursor.source, "seal"):
                cursor.source.seal()
        self.commits += 1
        self.elapsed += perf_counter() - started

    def close(self):
        self._closed = True
        with ExitStack() as stack:
            for f in self._files.values():
                stack.callback(f.close)
            self._files.clear()

    def check(self):
        """Detect truncated or missing output before publishing a successful run."""
        if self._failed or not self.commits:
            raise RuntimeError("no valid commit")
        for path, cursor in self._tables.items():
            if len(cursor.source) != cursor.count or path.stat().st_size != cursor.size:
                raise RuntimeError(f"uncommitted or incomplete output: {path}")
