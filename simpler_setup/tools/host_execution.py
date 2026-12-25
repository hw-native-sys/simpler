# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Place lightweight chip execution envelopes using saved Host brackets."""

import math
from collections import defaultdict
from typing import Any

from . import containment
from .strace_timing import _PIPELINE_IDENTITY_FIELDS, _parsed_attrs

CHIP_CLOCK_FIELDS = {"dev_id", "dev_start_cycle", "dev_end_cycle", "dev_cnt_hz"}


def chip_execution_events(spans, invocations, *, origin_ns) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Preserve same-chip counter spacing within the common Host placement bounds."""
    selected = defaultdict(dict)
    for span in spans:
        key = span.pid, span.inv
        if key not in invocations or span.name not in {
            containment.RUN_SPAN,
            containment.RUNNER_SPAN,
            containment.DEVICE_WALL_SPAN,
            containment.AICPU_LAUNCH_SPAN,
        }:
            continue
        if span.name in selected[key]:
            raise ValueError("duplicate invocation timing marker")
        selected[key][span.name] = span
    by_device = defaultdict(list)
    for key in sorted(invocations):
        group = selected[key]
        if len(group) != 4:
            raise ValueError("selected invocation lacks lightweight chip timing")
        root = group[containment.RUN_SPAN]
        runner = group[containment.RUNNER_SPAN]
        wall = group[containment.DEVICE_WALL_SPAN]
        identity = _parsed_attrs(root)
        attrs = _parsed_attrs(wall)
        if not wall.is_device or not all(type(identity.get(k)) is int for k in _PIPELINE_IDENTITY_FIELDS):
            raise ValueError("chip envelope lacks native identity or device clock")
        if not all(type(attrs.get(k)) is int for k in CHIP_CLOCK_FIELDS):
            raise ValueError("chip envelope lacks absolute cycle boundaries")
        first, last, frequency = attrs["dev_start_cycle"], attrs["dev_end_cycle"], attrs["dev_cnt_hz"]
        if frequency <= 0 or last <= first or wall.dur <= 0:
            raise ValueError("chip cycle interval is invalid")
        duration = containment._cycles_to_ns(last - first, frequency)
        if abs(duration - wall.dur) > math.ceil(containment._cycles_to_ns(1, frequency)):
            raise ValueError("chip duration contradicts cycle interval")
        if root.is_device or runner.is_device:
            raise ValueError("chip envelopes require Host-clock enclosing spans")
        host = containment.host_windows(group.values())[0]
        placement = containment.place(host)
        by_device[attrs["dev_id"]].append(
            dict(
                identity=dict(
                    os_pid=root.pid, host_invocation=root.inv, **{k: identity[k] for k in _PIPELINE_IDENTITY_FIELDS}
                ),
                start_cycle=first,
                end_cycle=last,
                frequency=frequency,
                device_id=attrs["dev_id"],
                duration_ns=wall.dur,
                placement=placement,
            )
        )
    if not by_device:
        raise ValueError("no selected chip invocations")
    events, devices = [], []
    for _, rows in sorted(by_device.items()):
        intervals, placement = _place_device(rows, origin_ns)
        events.extend(intervals)
        devices.append(placement)
    return events, {"devices": devices}


def _place_device(rows, origin_ns):
    """A chip has one counter domain. Other chips can have unrelated epochs and frequencies."""
    if len({r["frequency"] for r in rows}) != 1:
        raise ValueError("inconsistent counter frequency on one chip")
    rows.sort(key=lambda r: r["start_cycle"])
    anchor = rows[0]["start_cycle"]
    frequency = rows[0]["frequency"]
    for row in rows:
        row["relative_ns"] = containment._cycles_to_ns(row["start_cycle"] - anchor, frequency)
    lower = math.ceil(max(r["placement"].place_lo_ns - r["relative_ns"] for r in rows))
    upper = math.floor(min(r["placement"].place_hi_ns - r["relative_ns"] for r in rows))
    if upper < lower:
        raise ValueError("chip intervals have no common Host clock placement")
    events = []
    instances = []
    previous = None
    for row in rows:
        gap = (
            None
            if previous is None
            else containment._cycles_to_ns(row["start_cycle"] - previous["end_cycle"], frequency)
        )
        item = dict(
            row["identity"],
            device_id=row["device_id"],
            start_cycle=row["start_cycle"],
            end_cycle=row["end_cycle"],
            counter_frequency_hz=frequency,
            device_wall_ns=row["duration_ns"],
            previous_device_gap_ns=gap,
            placement_uncertainty_ns=upper - lower,
        )
        instances.append(item)
        events.append(
            dict(
                ph="X",
                pid=row["identity"]["os_pid"],
                tid=0,
                cat="host_device_execution",
                name="chip.run.runner_run.device_wall",
                ts=(lower + row["relative_ns"] - origin_ns) / 1000,
                dur=row["duration_ns"] / 1000,
                args=dict(
                    item,
                    time_kind="measured chip duration with bounded Host placement",
                    placement_method="common span containment; earliest feasible placement",
                ),
            )
        )
        previous = row
    return events, dict(
        device_id=rows[0]["device_id"],
        counter_frequency_hz=frequency,
        host_anchor_min_ns=lower,
        host_anchor_max_ns=upper,
        placement_uncertainty_ns=upper - lower,
        instances=instances,
    )
