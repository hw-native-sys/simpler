# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE capture, swimlane conversion and memory reports."""

PTO_MEMORY_INSTRUCTIONS = frozenset({"TLOAD", "TSTORE", "TSTORE_FP", "MGATHER", "MSCATTER"})


def selected_tasks(record):
    """Return the requested task IDs, or an empty set for a whole-workload capture."""
    if "selected_tasks" not in record:
        return frozenset()
    tasks = record["selected_tasks"]
    if not isinstance(tasks, list) or not tasks or any(type(t) is not int or not 0 <= t < 2**32 for t in tasks):
        raise ValueError("selected_tasks must contain unsigned 32-bit task IDs")
    if sorted(set(tasks)) != tasks:
        raise ValueError("selected_tasks must be sorted and unique")
    return frozenset(tasks)
