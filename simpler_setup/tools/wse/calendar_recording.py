# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read large WSE calendar recordings without materializing every polling iteration."""

import json


class _JsonStream:
    """Read top-level JSON fields and individual array elements using the standard decoder."""

    def __init__(self, file):
        self.file = file
        self.buffer = ""
        self.pos = 0
        self.decoder = json.JSONDecoder()

    def _more(self):
        chunk = self.file.read(128 * 1024)
        if not chunk:
            return False
        self.buffer = self.buffer[self.pos :] + chunk
        self.pos = 0
        return True

    def peek(self):
        while True:
            while self.pos < len(self.buffer):
                char = self.buffer[self.pos]
                if char not in " \t\r\n":
                    return char
                self.pos += 1
            if not self._more():
                return ""

    def take(self, char):
        if self.peek() != char:
            raise ValueError(f"expected {char!r} in chip swimlane records")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except json.JSONDecodeError:
                if self._more():
                    continue
                raise
            # A scalar ending on an input boundary can continue in the next chunk.
            if type(value) in (int, float) and end == len(self.buffer) and self._more():
                continue
            self.pos = end
            return value

    def items(self, end):
        if self.peek() != end:
            yield
            while self.peek() == ",":
                self.take(",")
                yield
        self.take(end)


_WAIT_PHASES = {"READ_ROW", "CHECK_PREDECESSORS", "WAIT_PREDECESSORS", "WAIT_GROUP_START"}


def _repeat_key(section, row):
    if section == "pe_records" and row["kind"] in _WAIT_PHASES:
        return row["task_id"], row.get("block_idx"), row["core_id"], row["pe_id"], row["kind"]
    if section == "calendar_sync" and row["operation"] == "load":
        return (
            row["task_id"],
            row.get("block_idx"),
            row["core_id"],
            row["pe_id"],
            row["role"],
            row["offset"],
            row["bytes"],
            row["value"],
            row["target"],
        )
    return None


def _fold(section, row, retained, groups):
    key = _repeat_key(section, row)
    if key is None:
        retained.append(row)
        return
    first = groups.get(key)
    if first is None:
        groups[key] = row
        retained.append(row)
        return
    if row["monotonic_ns"] < first.get("last_ns", first["monotonic_ns"]):
        raise ValueError("calendar observations on one PE are out of order")
    first["observations"] = first.get("observations", 1) + 1
    first["last_ns"] = row["monotonic_ns"]
    if "duration_ns" in row:
        first["total_duration_ns"] = first.get("total_duration_ns", first["duration_ns"]) + row["duration_ns"]
        first["last_end_ns"] = row["monotonic_ns"] + row["duration_ns"]


def read_recording(path):
    if path.stat().st_size < 256 * 1024**2:
        return json.loads(path.read_bytes())
    capture = {}
    totals = {}
    with path.open() as file:
        stream = _JsonStream(file)
        stream.take("{")
        for _ in stream.items("}"):
            field = stream.value()
            stream.take(":")
            if field in ("tasks", "dma_records"):
                stream.take("[")
                capture[field] = [stream.value() for _ in stream.items("]")]
                continue
            if field not in ("pe_records", "calendar_sync"):
                capture[field] = stream.value()
                continue
            stream.take("[")
            retained, groups = [], {}
            count = 0
            for _ in stream.items("]"):
                _fold(field, stream.value(), retained, groups)
                count += 1
            capture[field] = retained
            totals[field] = {"recorded": count, "display_groups": len(retained)}
        if stream.peek():
            raise ValueError("unexpected data following the chip swimlane recording")
    capture["metadata"]["calendar_observations"] = totals
    return capture
