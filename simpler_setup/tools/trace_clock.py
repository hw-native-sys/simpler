# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Transform trace coordinates while preserving durations and absolute clocks."""

from typing import Any

TIMESTAMP_FIELDS = frozenset(
    {
        "queue_wait_start_us",
        "first_prepare_us",
        "first_preparation_us",
        "first_publish_us",
        "first_publish_end_us",
        "prepared_end_us",
        "external_ready_us",
        "dependencies_ready_us",
        "first_start_us",
        "last_end_us",
        "graph_finish_start_us",
        "graph_finish_end_us",
        "initialization_start_us",
        "initialization_end_us",
        "task_preparation_start_us",
        "task_preparation_end_us",
        "submit_first_us",
        "submit_last_us",
        "full_state_ts_us",
        "launch_timestamp_us",
    }
)


def shift_timestamp_details(value: Any, offset: float) -> Any:
    if isinstance(value, dict):
        return {
            k: (
                v - offset
                if k in TIMESTAMP_FIELDS and isinstance(v, (int, float))
                else shift_timestamp_details(v, offset)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [shift_timestamp_details(v, offset) for v in value]
    return value
