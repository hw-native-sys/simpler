# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Calendar's nested execution functions on the shared Scalar interval renderer."""

from simpler_setup.tools.hbg import scalar_profile as scalar

from .scheduler_view import worker_lane


def analyze_streams(streams, metadata, task_rows, *, sequence):
    return scalar.analyze_streams(streams, metadata, task_rows, sequence=sequence, nested_kernels=True)


def trace_events(profiles, **kwargs):
    visible_profiles = [
        {
            **profile,
            "rows": [row for row in profile["rows"] if row["kind"] not in ("scalar_kernel", "scalar_task_skip")],
        }
        for profile in profiles
    ]
    names = {
        row["kind"]: row["kind"].removeprefix("scalar_").removeprefix("percounter_")
        for profile in visible_profiles
        for row in profile["rows"]
    }
    for function in (
        "percounter_signal_calendar_barrier",
        "percounter_wait_calendar_barrier",
        "percounter_advance_calendar_barrier",
        "percounter_calendar_wait_wave_defer",
        "percounter_calendar_execute_lane",
        "percounter_load_calendar_binding",
    ):
        names[f"scalar_{function}"] = function
    names["scalar_percounter_publish_completion"] = "percounter_calendar_execute_lane / publish_completion"
    names["scalar_run_percounter_lane"] = "run_calendar_lane: setup"
    return scalar.trace_events(visible_profiles, function_names=names, worker_lane=worker_lane, **kwargs)
