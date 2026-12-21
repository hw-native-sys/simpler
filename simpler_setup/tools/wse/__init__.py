# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE capture, swimlane conversion and memory reports."""

PTO_MEMORY_INSTRUCTIONS = frozenset(
    {"TLOAD", "TSTORE", "TSTORE_FP", "MGATHER", "MGATHER_CAS", "MGATHER_EXCH", "MSCATTER", "MSCATTER_POPC"}
    | {
        f"{op}_{suffix}"
        for op in ("MGATHER", "MSCATTER")
        for suffix in ("MASK", "ADD", "AND", "DEC", "INC", "MAX", "MIN", "OR", "XOR")
    }
)


def traffic_bytes(access):
    """Count repeated Tile lanes or measured transfers. Legacy Tile-only ranges have no traffic count."""
    if access.get("footprint_source") == "semantic":
        return access["logical_bytes"]
    return access["measured_bytes"] if "measured_bytes" in access else access["bytes"]


def selected_tasks(record, field="selected_tasks"):
    """Return the requested task IDs, or an empty set for a whole-workload capture."""
    if field not in record:
        return frozenset()
    tasks = record[field]
    if not isinstance(tasks, list) or not tasks or any(type(t) is not int or not 0 <= t < 2**32 for t in tasks):
        raise ValueError(f"{field} must contain unsigned 32-bit task IDs")
    if sorted(set(tasks)) != tasks:
        raise ValueError(f"{field} must be sorted and unique")
    return frozenset(tasks)


def event_tasks(record):
    """Task coverage of the exported events within the original capture selection."""
    acquired = selected_tasks(record)
    projected = selected_tasks(record, "projected_tasks")
    if acquired and not projected <= acquired:
        raise ValueError("projected tasks are outside the acquisition scope")
    return projected or acquired
