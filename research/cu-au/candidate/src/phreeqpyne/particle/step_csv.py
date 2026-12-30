"""Opt-in append writer for a new, single-owner accepted-step stream.

Use a fresh w+b/x+b file or BytesIO, with Stage 10's json_safe conversion
already applied. A record is one accepted step. Rejections have their own log.
Does not resume an existing file or replace a solver checkpoint.
"""
from __future__ import annotations

import csv
import io
from typing import BinaryIO, Mapping, Sequence


class AcceptedStepCsv:
    def __init__(self, stream: BinaryIO, fields: Sequence[str]):
        fields = tuple(fields)
        if (not {"step_index", "accepted"}.issubset(fields)
                or len(set(fields)) != len(fields) or not all(fields)):
            raise ValueError("invalid step CSV schema")
        if stream.seek(0, io.SEEK_END) != 0:
            raise ValueError("refusing to append to a previous run")
        self._stream = stream
        self._fields = fields
        self._offset = 0
        self._steps = 0

    @property
    def steps(self) -> int:
        return self._steps

    def append(self, row: Mapping[str, object]) -> None:
        """Append exactly once in order, rolling back a partial write on error."""
        index = row["step_index"]
        if ((row["accepted"] is not True and row["accepted"] != "True")
                or not (type(index) is int or isinstance(index, str))
                or str(index) != str(self._steps + 1)):
            raise ValueError("expected next accepted step")
        if row.keys() != set(self._fields):
            raise ValueError("step CSV schema changed")
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=self._fields)
        if not self._steps:
            writer.writeheader()
        writer.writerow(row)
        data = buf.getvalue().encode("utf-8")
        stream = self._stream
        if stream.seek(0, io.SEEK_END) != self._offset:
            raise OSError("step stream size changed")
        try:
            if stream.write(data) != len(data):
                raise OSError("short step write")
            stream.flush()
        except BaseException:
            stream.seek(self._offset)
            stream.truncate()
            stream.flush()
            raise
        self._offset += len(data)
        self._steps += 1
