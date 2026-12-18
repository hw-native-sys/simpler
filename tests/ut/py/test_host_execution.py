# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lightweight device envelopes retain measured chip spacing and placement bounds."""

import pytest

from simpler_setup.tools.host_execution import chip_execution_events
from simpler_setup.tools.host_views import organize_host_trace
from simpler_setup.tools.strace_timing import Span


def span(pid, inv, name, start, duration, attrs=""):
    return Span(pid=pid, tid=pid, inv=inv, hid="0", depth=0, name=name, ts=start, dur=duration, attrs=attrs)


def capture():
    result = []
    for inv, launch, start_cycle in [(7, 1000000, 10000), (8, 5000000, 14000)]:
        result += [
            span(
                30,
                inv,
                "chip.run",
                launch - 100000,
                3400000,
                f"run_id={inv} dispatch_id={inv} ctx=0x42 slot_id=0 generation={inv}",
            ),
            span(30, inv, "chip.run.runner_run", launch - 10000, 3210000),
            span(30, inv, "chip.run.runner_run.aicpu_launch", launch, 0),
            span(
                30,
                inv,
                "chip.run.runner_run.device_wall",
                0,
                3000000,
                f"clk=dev dev_id=0 dev_start_cycle={start_cycle} dev_end_cycle={start_cycle + 3000} dev_cnt_hz=1000000",
            ),
        ]
    return result


def test_measured_durations_and_gap_share_one_bounded_device_mapping():
    events, metadata = chip_execution_events(capture(), {(30, 7), (30, 8)}, origin_ns=1000000)
    assert [(e["ts"], e["dur"]) for e in events] == [(0, 3000), (4000, 3000)]
    [metadata] = metadata["devices"]
    assert metadata["placement_uncertainty_ns"] == 200000
    assert metadata["instances"][1]["previous_device_gap_ns"] == 1000000
    assert events[0]["args"]["run_id"] == 7
    assert all(e["args"]["os_pid"] == 30 and "os_tid" not in e["args"] for e in events)


def test_inconsistent_device_clock_cannot_be_attached():
    spans = capture()
    spans[-1].attrs = (
        spans[-1].attrs.replace("14000", "28000").replace("17000", "34000").replace("hz=1000000", "hz=2000000")
    )
    with pytest.raises(ValueError, match="one chip"):
        chip_execution_events(spans, {(30, 7), (30, 8)}, origin_ns=1000000)


def test_chip_observation_is_under_parent_process_separate_from_os_threads():
    events, metadata = chip_execution_events(capture(), {(30, 7), (30, 8)}, origin_ns=1000000)
    trace = organize_host_trace(
        dict(traceEvents=events, metadata=dict(timeline_origin_ns=1000000, chip_execution=metadata))
    )
    rows = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    assert {e["pid"] for e in rows} == {30}
    assert all(e["args"]["track_kind"] == "device observation" for e in rows)
    assert all(e["name"].endswith("Chip Execution") for e in rows)
    assert trace["metadata"]["host_views"]["processes"][0]["physical_threads"] == []


def test_chip_counter_intervals_must_fit_a_common_host_mapping():
    spans = capture()
    for s in spans:
        if s.inv == 8 and s.name == "chip.run.runner_run.device_wall":
            s.attrs = s.attrs.replace("14000", "13000").replace("17000", "16000")
    with pytest.raises(ValueError, match="common Host"):
        chip_execution_events(spans, {(30, 7), (30, 8)}, origin_ns=1000000)


@pytest.mark.parametrize("attrs,duration,start", [("clk=dev", 0, 1000000), ("", 1, 1000000), ("", 0, 0)])
def test_launch_evidence_must_be_a_host_instant_inside_its_runner(attrs, duration, start):
    spans = capture()
    launch = next(s for s in spans if s.inv == 7 and s.name.endswith("aicpu_launch"))
    launch.attrs, launch.dur, launch.ts = attrs, duration, start
    with pytest.raises(ValueError, match="launch marker"):
        chip_execution_events(spans, {(30, 7), (30, 8)}, origin_ns=1000000)
