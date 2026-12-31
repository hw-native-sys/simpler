# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Process layout shared by the Chrome and native Chip Swimlane exporters."""

MULTI_RANK_LAYOUT = "containment_spliced_multi_rank"
RANK_PID_STRIDE = 100
WORKER_PID = 4


def rank_pid_base(rank):
    """The Host block occupies the first stride, followed by one stride per Rank."""
    return (rank + 1) * RANK_PID_STRIDE


def worker_windows_ns(metadata):
    """Map Worker View PIDs to half-open device windows relative to the merged trace origin."""
    if not metadata or metadata.get("layout") != MULTI_RANK_LAYOUT:
        return {}
    windows = {}
    for item in metadata["ranks"]:
        placement = item["placement"]
        start = placement["place_lo_ns"] - metadata["global_origin_ns"]
        windows[rank_pid_base(item["rank"]) + WORKER_PID] = (start, start + placement["device_extent_ns"])
    return windows
