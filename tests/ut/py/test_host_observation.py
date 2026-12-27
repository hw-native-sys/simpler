# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check host observations, per-stream boundaries and uncertain/missing evidence."""

from dataclasses import replace

import pytest

from simpler_setup.tools.host_execution import _event_observation, _observations
from simpler_setup.tools.host_trace import build_host_trace, match_dispatches
from simpler_setup.tools.strace_timing import Span


def _span(name, ts, attrs="", *, inv=0, dur=0, pid=20, tid=21):
    return Span(pid, tid, inv, "0", 1, name, ts, dur, attrs)


def test_group_members_with_equal_dispatch_ids_require_one_to_one_evidence():
    common = "run_id=2 dispatch_id=5 task_slot=7 group_index="
    dispatch = [_span("node.dispatch", 1, common + str(n), pid=10) for n in range(2)]
    reads = [_span("chip.read_request", 3, common + str(n), pid=20 + n) for n in range(2)]
    source = [*dispatch, *reads]
    assert match_dispatches(source) == {(20, 2, 5): dispatch[0], (21, 2, 5): dispatch[1]}
    for duplicate in (replace(dispatch[0], pid=11), replace(reads[0], pid=22), reads[0]):
        assert match_dispatches([*source, duplicate]) == {(21, 2, 5): dispatch[1]}
    assert not match_dispatches([*dispatch, replace(reads[0], attrs="run_id=2 task_slot=7 group_index=0")])


def _markers():
    proof = "chip.run.proof."
    key = "slot=1 gen=3 disp=5"
    events = [
        _span("chip.run", 1000, inv=8, dur=500),
        _span("chip.run.runner_run", 1010, "ht=Host_Call hp=8", inv=8, dur=315),
        _span("chip.run.claim_release", 1330, inv=8, dur=5),
        _span(proof + "observe_begin", 1350, key + " aicpu=0x1 aicore=0x2"),
        _span(proof + "stream_wait", 1400, "role=AICPU s=0x1 rc=0"),
        _span(proof + "stream_wait", 1420, "role=AICore s=0x2 rc=0"),
        _span(proof + "observe_return", 1430, key + " rc=0"),
    ]
    for role, ts in [(0, 1300), (1, 1280)]:
        tag = f"{key} role={role} f=0x4 e=0xa{role}"
        events.append(_span(proof + "record", 1030, tag, inv=8))
        events.append(_span(proof + "consume", ts, tag + " c=1 rc=0 owner=1"))
        events.append(_span(proof + "consume", ts + 10, tag + " c=1 rc=0 owner=0"))
    return events


def _observed(spans):
    marks = _observations(spans)
    return _event_observation(marks[20, 5, 1, 3], 8)


def test_clock_bound_requires_owner_on_both_streams():
    spans = _markers()
    observed = _observed(spans)
    assert observed
    assert [s.ts for s in observed] == [1300, 1280]
    consume = next(s for s in spans if s.name.endswith(".consume"))
    assert not _observed([*spans, replace(consume, ts=1290)])
    consume.attrs = consume.attrs.replace("gen=3", "gen=4")
    assert not _observed(spans)


def _member(index):
    chip = 20 + index
    read = f"run_id=2 dispatch_id=5 task_slot=7 group_index={index}"
    task = f"{read} worker_id={10 + index}"
    root = "run_id=2 dispatch_id=5 slot_id=1 generation=3"
    native = [
        *_markers(),
        _span("chip.read_request", 960, read, inv=2, dur=20),
        _span("chip.run.runner_run.aicpu_launch", 1020, inv=8),
        _span(
            "chip.run.runner_run.device_wall",
            0,
            f"clk=dev dev_id={index} dev_cnt_hz=1000000000 dev_start_cycle=100 dev_end_cycle=240",
            inv=8,
            dur=140,
        ),
    ]
    next(s for s in native if s.name == "chip.run").attrs = f"{root} ctx=0x10 ht=Host_Call hi=8"
    return [
        _span("node.dispatch", 900 + index * 10, f"{task} slot_id=1 generation=3", pid=10, tid=11, inv=2, dur=5),
        _span("node.complete", 1600 + index * 100, task, pid=10, tid=11, inv=2, dur=20),
        *(replace(s, pid=chip, tid=chip) for s in native),
    ]


@pytest.mark.parametrize("native_pid", [None, 20, 21])
def test_export_assigns_each_group_member_its_own_scheduler_receipt(native_pid):
    trace = build_host_trace([*_member(0), *_member(1)], run_ids=[2], native_pid=native_pid)
    expected = {20, 21} if native_pid is None else {native_pid}
    assert not any(e.get("cat") == "host_feedback" for e in trace["traceEvents"])
    rows = trace["metadata"]["host_async"]["runs"]
    assert {r["os_pid"] for r in rows} == expected
    for row in rows:
        index = row["os_pid"] - 20
        assert (
            row["completion_pid"],
            row["completion_tid"],
            row["task_slot"],
            row["group_index"],
            row["worker_id"],
        ) == (10, 11, 7, index, 10 + index)
        assert row["end_ns"] == 1600 + index * 100
