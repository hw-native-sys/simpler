# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Project optional AI Core frequency samples onto the existing Chip timeline."""

import bisect


def rows(raw):
    """Ignore malformed optional samples without invalidating the task capture."""
    series = raw.get("soc_frequency")
    rows = series.get("aicore_mhz") if isinstance(series, dict) else None
    if not isinstance(rows, list):
        return []
    previous = 0
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or type(row[0]) is not int
            or type(row[1]) is not int
            or not previous < row[0] < 2**64
            or not 0 < row[1] < 2**32
        ):
            return []
        previous = row[0]
    # A shared Host timeline can start before this Chip's run. Clip on the device clock first.
    collection = (raw.get("metadata") or {}).get("collection")
    end = collection.get("execution_end") if isinstance(collection, dict) else None
    if not isinstance(end, dict):
        return rows
    start, stop = end.get("start_cycle"), end.get("end_cycle")
    lo = bisect.bisect_left(rows, [start]) if type(start) is int else 0
    hi = bisect.bisect_left(rows, [stop]) if type(stop) is int and 0 < stop < 2**64 else len(rows)
    return rows[lo:hi] if lo or hi < len(rows) else rows


def device_origin(task_origin, rows):
    if task_origin is not None:
        return task_origin
    return rows[0][0] if rows else 0


def times(rows, to_us, *, first_cycle=0):
    # In a causal composite, an earlier cycle would land on the Host side
    # of the seam even when its converted timestamp is nonnegative.
    return [(ts, mhz) for cycle, mhz in rows if cycle >= first_cycle and 0 <= (ts := to_us(cycle)) < 2**63 / 1000]


def append_track(events, points, pid):
    if not points:
        return
    # L2+ and recorded workers can have a tid without explicit thread ordering.
    tid = order = 0
    for event in events:
        if event["pid"] == pid and "tid" in event:
            tid = max(tid, event["tid"])
            if event["ph"] == "M" and event["name"] == "thread_sort_index":
                order = max(order, event["args"]["sort_index"])
    track = {"pid": pid, "tid": tid + 1}
    events.append(
        {
            **track,
            "ph": "M",
            "cat": "__metadata",
            "name": "thread_sort_index",
            "args": {"sort_index": order + 1},
        }
    )
    events.extend(
        {**track, "ph": "C", "cat": "frequency", "name": "AI Core", "ts": ts, "args": {"MHz": mhz}}
        for ts, mhz in points
    )
