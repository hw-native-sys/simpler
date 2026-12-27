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
    assert all(e["name"].endswith("AICPU RunWall") for e in rows)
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


def clock_samples(pid=30, device=0, offset=-8_950_000):
    # Each sample brackets the reading by 3 us before rounding.
    records = []
    for i in range(4):
        stamp = (9300, 9400, 18100, 18200)[i]
        before = stamp * 1000 + offset - 3000
        records.append(
            span(
                pid,
                0,
                "chip.clock_sample",
                before,
                0,
                f"dev_id={device} phase={i // 2} sample={i % 2} before_ns={before} "
                f"after_ns={before + 6000} device_us={stamp}",
            )
        )
    return records


def core(pid, inv, first, last):
    return span(
        pid,
        inv,
        "chip.run.runner_run.aicore_wall",
        0,
        (last - first) * 1000,
        f"clk=dev aicore_start_cycle={first} aicore_end_cycle={last} aicore_cnt_hz=1000000",
    )


def test_four_clock_brackets_calibrate_both_streams_without_changing_measured_gaps():
    records = [
        *capture(),
        core(30, 7, 10100, 12900),
        core(30, 8, 14200, 16900),
        *clock_samples(),
        *clock_samples(pid=31, offset=0),
        *clock_samples(device=1, offset=0),
    ]
    events, info = chip_execution_events(records, {(30, 7), (30, 8)}, origin_ns=1_000_000)
    [device] = info["devices"]
    assert device["calibration_status"] == "calibrated"
    assert device["clock_sample_count"] == 4
    assert device["placement_error_bound_ns"] == 4000
    assert device["host_anchor_ns"] == 1_050_000
    assert [(e["ts"], e["dur"]) for e in events] == [(50, 3000), (150, 2800), (4050, 3000), (4250, 2700)]
    assert device["instances"][1]["previous_aicore_gap_ns"] == 1_300_000
    assert device["instances"][1]["previous_device_gap_ns"] == 1_000_000


@pytest.mark.parametrize(
    "bad,status", [("lost", "incomplete"), ("repeat", "incomplete"), ("invalid", "invalid"), ("skew", "inconsistent")]
)
def test_clock_capture_must_be_complete_and_agree_with_host_bounds(bad, status):
    samples = clock_samples()
    if bad == "lost":
        samples.pop()
    elif bad == "repeat":
        samples[3] = samples[2]
    elif bad == "invalid":
        samples[1].attrs = samples[1].attrs.replace("before_ns=", "missing=")
    else:
        samples[2].attrs = samples[2].attrs.replace("device_us=18100", "device_us=17100")
    events, info = chip_execution_events(capture() + samples, {(30, 7), (30, 8)}, origin_ns=1_000_000)
    [device] = info["devices"]
    assert device["calibration_status"] == status
    assert device["placement_error_bound_ns"] == 200_000
    assert [e["ts"] for e in events] == [0, 4000]


def test_matching_stream_observation_tightens_the_clock_bound_without_guessing_an_event():
    records = [*capture(), core(30, 7, 10100, 12900), *clock_samples()]
    for role, ts in ((0, 3_948_000), (1, 4_090_000)):
        key = f"f=0x1 e=0x2{role} slot=0 gen=7 disp=7 role={role}"
        records.append(span(30, 7, "chip.run.proof.record", 1_000_000, 0, key))
        records.append(span(30, 0, "chip.run.proof.consume", ts, 0, key + " rc=0 c=1 owner=1"))
        records.append(span(30, 0, "chip.run.proof.consume", ts - 100000, 0, key + " rc=0 c=1 owner=0"))
    _, info = chip_execution_events(records, {(30, 7)}, origin_ns=0)
    assert info["devices"][0]["host_anchor_max_ns"] == 1_048_000
    records[-2].attrs = records[-2].attrs.replace("e=0x21", "e=0x22")
    _, info = chip_execution_events(records, {(30, 7)}, origin_ns=0)
    assert info["devices"][0]["host_anchor_max_ns"] == 1_054_000
