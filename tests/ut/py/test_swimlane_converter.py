#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import re
import sys
from pathlib import Path

import pytest
from _capture_builder import Capture, sched_record

# This module tests the common converter, but many fixtures need a real id in one
# layout or the other. Minted through each runtime's own test-side helper so the
# layout stays declared once per runtime.
from _task_ids import hbg_sub_task as _hbg_sub_task  # noqa: I001
from _task_ids import tmr_task as _tmr

from simpler_setup.tools import containment
from simpler_setup.tools import swimlane_converter as sc
from simpler_setup.tools._runtime_dispatch import CALENDAR_MODEL, HBG_RUNTIME, TMR_RUNTIME
from simpler_setup.tools.chip_host_context import attach_host_orch
from simpler_setup.tools.host_trace import build_host_trace
from simpler_setup.tools.strace_timing import parse_spans
from simpler_setup.tools.trace_views import split_trace_views

# Every capture names the runtime whose TaskId layout its ids follow — the collector
# writes it unconditionally, and the decoder refuses a document without it. These
# fixtures carry tmr ids (a ring index above the low word), so they say so.


def _trace(*args, **kwargs):
    """generate_chrome_trace_json with a runtime named, as every real caller has one.

    The trace states the TaskId layout its labels follow, so the converter requires the
    name rather than guessing.

    **Leaving the name out asserts that this test's expectations do not depend on it.**
    That holds for every caller that currently omits it: flipping the default below to
    HBG_RUNTIME leaves the whole file green, because those tests assert lane layout,
    clock placement and rank merging rather than anything a runtime decides. A test
    whose fixture carries runtime-specific data -- a task id in one layout, or a phase
    only one runtime emits (hbg: graph_prepare, resolve_standalone, and its AICore
    scheduler's bootstrap / state_probe / idle; tmr: release,
    dummy_task, predicated_skip) -- must name its runtime explicitly instead, so
    the document it builds is one a real run could produce.

    Call sc.generate_chrome_trace_json directly to exercise a missing name.
    """
    kwargs.setdefault("runtime_name", TMR_RUNTIME)
    return sc.generate_chrome_trace_json(*args, **kwargs)


def _write_capture_with_placement(
    raw, document, *, runner_start_ns=1_000, runner_dur_ns=5_000, wall_ns=2_000, sched=(700, 100)
):
    """Write a Program capture and place it inside its synthetic Host window.

    The `sched` span is what joins the two artifacts: the capture records the
    same window in absolute cycles, so the pair fixes the offset between the two
    device timelines from their common phase window.
    """
    prefix = "[mono_ns=1000][T0x1][TIMING] emit_host_span: "
    head = "[STRACE] v=1 pid=42 tid=42 inv=1 hid=abc"
    lines = [
        f"{prefix}{head} depth=1 name=chip.run.runner_run ts={runner_start_ns} dur={runner_dur_ns} ",
        f"{prefix}{head} depth=2 name=chip.run.runner_run.device_wall ts=0 dur={wall_ns} clk=dev",
        f"{prefix}{head} depth=3 name=chip.run.runner_run.device_wall.sched ts={sched[0]} dur={sched[1]} clk=dev",
    ]
    (window,) = containment.host_windows(parse_spans(lines))
    document["metadata"]["collection"]["host_invocation"] = {"pid": window.pid, "inv": window.inv}
    raw.write_text(json.dumps(document))
    return containment.place(window, containment.capture_windows(document))


def _task_row(
    task_id,
    core_id,
    core_type="aiv",
    *,
    func_id=0,
    dispatch=10.0,
    start=11.0,
    end=20.0,
    receive=10.5,
    execution_sequence=1,
):
    return {
        "task_id": task_id,
        "func_id": func_id,
        "core_id": core_id,
        "core_type": core_type,
        "start_time_us": start,
        "end_time_us": end,
        "duration_us": end - start,
        "dispatch_time_us": dispatch,
        "finish_time_us": end + 1.0,
        "receive_time_us": receive,
        "local_setup_us": start - receive,
        "execution_sequence": execution_sequence,
    }


@pytest.mark.parametrize("level", [1, 2, 3, 4])
@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("hz", [50_000_000, 1_000_000_000])
def test_frequency_uses_worker_time_axis(tmp_path, level, recorded, hz):
    capture = Capture(runtime=TMR_RUNTIME, level=level, clock_freq_hz=hz)
    origin = 2**46
    step = hz // 1000
    add_task = capture.aicore_task if level == 1 else capture.task
    add_task(task_id=1, start=origin + step, end=origin + 4 * step)
    if recorded:
        capture.metadata(collection={"recorded_window": True})
    raw = capture.build()
    baseline = sc._decode_perf_data(raw)
    raw["soc_frequency"] = {
        "period_ns": 1_000_000,
        "aicore_mhz": [[origin + step, 1650], [origin + 3 * step, 1850]],
    }
    data = sc._decode_perf_data(raw)
    assert {key: value for key, value in data.items() if key != "soc_frequency"} == baseline

    def render(decoded):
        return _trace(
            decoded["tasks"],
            tmp_path / "trace.json",
            runtime_name=TMR_RUNTIME,
            chip_swimlane_level=level,
            timeline_metadata=decoded.get("timeline_metadata"),
            soc_frequency=decoded.get("soc_frequency"),
        )["traceEvents"]

    original = render(baseline)
    events = render(data)
    assert events[: len(original)] == original
    counters = [e for e in events if e["ph"] == "C"]
    worker_pid = counters[0]["pid"]
    workers = [e for e in original if e["ph"] == "X" and e["pid"] == worker_pid]
    assert len(workers) == 1 and workers[0]["dur"] == pytest.approx(3000)
    zero = workers[0]["ts"]
    assert [(e["name"], e["args"]["MHz"]) for e in counters] == [
        ("AI Core", 1650),
        ("AI Core", 1850),
    ]
    assert [e["ts"] for e in counters] == pytest.approx([zero, zero + 2000])
    assert all(e["ts"] >= 0 for e in counters)
    ranks = {
        e["tid"]: e["args"]["sort_index"] for e in events if e["pid"] == worker_pid and e["name"] == "thread_sort_index"
    }
    assert all(e["pid"] == worker_pid and e["tid"] != workers[0]["tid"] for e in counters)
    assert ranks.get(workers[0]["tid"], 0) < ranks[counters[0]["tid"]]


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("start", [70, 100])
def test_frequency_in_gap_does_not_shift_tasks(tmp_path, recorded, start):
    capture = Capture(runtime=TMR_RUNTIME, level=1, clock_freq_hz=1_000_000)
    capture.aicore_task(task_id=1, start=110, end=210)
    capture.metadata(collection={"recorded_window": recorded, "execution_end": {"sequence": 2, "start_cycle": start}})
    raw = capture.build()
    baseline = sc._decode_perf_data(raw)
    rows = [[80, 800], [100, 1650]]
    raw["soc_frequency"] = {"aicore_mhz": rows}
    assert sc._decode_perf_data(raw) == baseline
    rows.extend([[110, 1780], [120, 1850]])
    data = sc._decode_perf_data(raw)
    assert data == {**baseline, "soc_frequency": [(0, 1780), (10, 1850)]}
    assert len(rows) == 4
    events = _trace(
        data["tasks"],
        tmp_path / "trace.json",
        runtime_name=TMR_RUNTIME,
        chip_swimlane_level=1,
        timeline_metadata=data.get("timeline_metadata"),
        soc_frequency=data["soc_frequency"],
    )["traceEvents"]
    assert [(e["ts"], e["dur"]) for e in events if e["ph"] == "X"] == [(0, 100)]


@pytest.mark.parametrize("recorded", [False, True])
def test_frequency_clips_to_half_open_execution_window(recorded):
    capture = Capture(runtime=TMR_RUNTIME, level=1, clock_freq_hz=1_000_000)
    capture.aicore_task(task_id=1, start=100, end=190)
    end = {"sequence": 1, "start_cycle": 100, "end_cycle": 200}
    capture.metadata(collection={"recorded_window": recorded, "execution_end": end})
    raw = capture.build()
    baseline = sc._decode_perf_data(raw)
    rows = [[99, 800], [100, 1650], [199, 1800], [200, 800], [210, 900]]
    raw["soc_frequency"] = {"aicore_mhz": rows}
    assert sc._decode_perf_data(raw) == {**baseline, "soc_frequency": [(0, 1650), (99, 1800)]}
    raw["soc_frequency"]["aicore_mhz"] = [rows[0], *rows[3:]]
    assert sc._decode_perf_data(raw) == baseline


def test_frequency_only_window_clips_to_execution_start():
    capture = Capture(runtime=TMR_RUNTIME, level=1, clock_freq_hz=1_000_000)
    capture.metadata(collection={"recorded_window": True, "execution_end": {"sequence": 2, "start_cycle": 100}})
    raw = capture.build()
    raw["soc_frequency"] = {"aicore_mhz": [[20, 800], [100, 1650], [110, 1800]]}
    data = sc._decode_perf_data(raw)
    assert data["timeline_metadata"]["device_origin_cycles"] == 100
    assert data["soc_frequency"] == [(0, 1650), (10, 1800)]


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("rows", [None, [[0, 1650]], [[1, -1]], [[2, 1650], [1, 800]], [[123]], [[2**64, 1650]]])
def test_bad_frequency_does_not_block_tasks(rows, recorded):
    capture = Capture(runtime=TMR_RUNTIME, level=1, clock_freq_hz=1_000_000)
    capture.aicore_task(task_id=1, start=100, end=200)
    if recorded:
        capture.metadata(collection={"recorded_window": True})
    raw = capture.build()
    baseline = sc._decode_perf_data(raw)
    raw["soc_frequency"] = None
    assert sc._decode_perf_data(raw) == baseline
    raw["soc_frequency"] = {"aicore_mhz": rows}
    assert sc._decode_perf_data(raw) == baseline


def test_recorded_window_keeps_zero_device_origin_with_later_frequency(tmp_path):
    capture = Capture(runtime=TMR_RUNTIME, level=2, clock_freq_hz=1_000_000)
    capture.task(task_id=1, start=50, end=80)
    capture.metadata(collection={"recorded_window": True})
    raw = capture.build()
    raw["scheduler_tasks"]["records"][0][2] = 0
    raw["soc_frequency"] = {"aicore_mhz": [[30, 1850]]}
    data = sc._decode_perf_data(raw)
    assert data["timeline_metadata"]["device_origin_cycles"] == 0
    trace = _trace(
        data["tasks"],
        tmp_path / "trace.json",
        runtime_name=TMR_RUNTIME,
        chip_swimlane_level=2,
        timeline_metadata=data["timeline_metadata"],
        soc_frequency=data["soc_frequency"],
    )
    events = trace["traceEvents"]
    assert sorted(e["ts"] for e in events if e["ph"] == "X") == [0, 50]
    assert [e["ts"] for e in events if e["ph"] == "C"] == [30]


@pytest.mark.parametrize("scheduler", [False, True])
def test_recorded_frequency_without_aicore_tasks(tmp_path, scheduler):
    capture = Capture(runtime=TMR_RUNTIME, level=2, clock_freq_hz=1_000_000)
    capture.metadata(collection={"recorded_window": True})
    if scheduler:
        capture.scheduler_task(reg_task_id=1, dispatch=100, finish=200)
    raw = capture.build()
    raw["soc_frequency"] = {"aicore_mhz": [[110, 800], [130, 1650]]}
    data = sc._decode_perf_data(raw)
    events = _trace(
        data["tasks"],
        tmp_path / "trace.json",
        timeline_metadata=data["timeline_metadata"],
        soc_frequency=data["soc_frequency"],
    )["traceEvents"]
    assert data["timeline_metadata"]["device_origin_cycles"] == (100 if scheduler else 110)
    counters = [e for e in events if e["ph"] == "C"]
    assert [(e["name"], e["args"]["MHz"], e["ts"]) for e in counters] == [
        ("AI Core", 800, 10 if scheduler else 0),
        ("AI Core", 1650, 30 if scheduler else 20),
    ]
    intervals = [e for e in events if e["ph"] == "X"]
    assert [e["name"] for e in intervals] == (["scheduler_tasks"] if scheduler else [])
    assert all(e["pid"] != counters[0]["pid"] for e in intervals)


@pytest.mark.parametrize("host_only", [False, True])
def test_recorded_empty_device_has_no_frequency_lane(tmp_path, host_only):
    capture = Capture(runtime=TMR_RUNTIME, level=2)
    capture.metadata(collection={"recorded_window": True})
    if host_only:
        capture.host_upload(phase="image", start_ns=100, end_ns=200)
    data = sc._decode_perf_data(capture.build())
    output = tmp_path / "trace.json"
    assert sc._convert_recorded_window(data, tmp_path / "input.json", output) == 0
    trace = json.loads(output.read_text())
    assert trace["traceEvents"] == []
    if host_only:
        host = json.loads((tmp_path / trace["metadata"]["host_preparation_file"]).read_text())
        assert all(e["ph"] in ("M", "X") for e in host["traceEvents"])


def test_frequency_ignores_absent_and_empty_series():
    raw = Capture(runtime=TMR_RUNTIME, level=1).build()
    raw["soc_frequency"] = {"aicore_mhz": []}
    assert "soc_frequency" not in sc._decode_perf_data(raw)
    raw["soc_frequency"] = {"aicore_mhz": [[1000, 1850]]}
    assert sc._decode_perf_data(raw)["soc_frequency"] == [(0, 1850)]


@pytest.mark.parametrize("recorded_window", [False, True])
@pytest.mark.parametrize(
    "runtime,scheduler_model",
    [(HBG_RUNTIME, None), (HBG_RUNTIME, CALENDAR_MODEL), (TMR_RUNTIME, None)],
)
def test_l1_worker_order_counts_idle_cores(tmp_path, runtime, scheduler_model, recorded_window):
    core_types = ["aic"] * 32 + ["aiv"] * 64
    workers = (2, 10, 31, 32, 42, 95)
    if runtime == HBG_RUNTIME and scheduler_model is None:
        core_types = ["aiv", "aic", "aiv"] * 32
        workers = (7, 31, 94, 0, 15, 95)
    capture = Capture(runtime=runtime, scheduler_model=scheduler_model, level=1, core_types=core_types)
    for worker in reversed(workers):
        capture.aicore_task(task_id=worker, core_id=worker, start=10, end=20)
    if recorded_window:
        capture.metadata(collection={"recorded_window": True})
    data = sc._decode_perf_data(capture.build())
    trace = _trace(
        data["tasks"],
        tmp_path / "trace.json",
        runtime_name=runtime,
        scheduler_model=scheduler_model,
        chip_swimlane_level=1,
        timeline_metadata=data.get("timeline_metadata"),
    )
    names = {e["tid"]: e["args"]["name"] for e in trace["traceEvents"] if e["name"] == "thread_name"}
    order = sorted(
        (e["args"]["sort_index"], e["tid"]) for e in trace["traceEvents"] if e["name"] == "thread_sort_index"
    )
    assert [(rank, names[tid]) for rank, tid in order] == [
        (2, "AIC2"),
        (10, "AIC10"),
        (31, "AIC31"),
        (32, "AIV0"),
        (42, "AIV10"),
        (95, "AIV63"),
    ]
    task_key = "task_id" if recorded_window else "taskId"
    drawn = {e["tid"]: e["args"][task_key] for e in trace["traceEvents"] if e["ph"] == "X"}
    assert tuple(drawn[tid] for _, tid in order) == workers


@pytest.mark.parametrize("scheduler_model", [None, CALENDAR_MODEL])
def test_l2_worker_flows_through_unmeasured_dependency_only_tasks(tmp_path, scheduler_model):
    # The second run has no timing for producer 16. Task 28 is a creator with no kernel row.
    rows = [_task_row(16, 0), _task_row(26, 1), _task_row(26, 1, execution_sequence=2)]
    for sequence in (1, 2):
        rows.append(_task_row(29, 2, dispatch=30, receive=31, start=32, end=40, execution_sequence=sequence))
    trace = _trace(
        rows,
        tmp_path / "controls.json",
        runtime_name=HBG_RUNTIME,
        scheduler_model=scheduler_model,
        chip_swimlane_level=2,
        deps_edges={16: [25, 29], 25: [27], 26: [27], 27: [29], 28: [29]},
        deps_kernel_map={25: [-1, -1, -1], 27: [-1, -1, -1]},
    )
    workers = {e["id"]: e["args"] for e in trace["traceEvents"] if e["ph"] == "X" and e["pid"] == 4}
    starts = {e["id"]: workers[e["bind_id"]] for e in trace["traceEvents"] if e["ph"] == "s" and e["pid"] == 4}
    pairs = []
    for event in trace["traceEvents"]:
        if event["ph"] == "f" and event["pid"] == 4:
            source, target = starts[event["id"]], workers[event["bind_id"]]
            assert source["execution_sequence"] == target["execution_sequence"]
            pairs.append((target["execution_sequence"], source["taskId"], target["taskId"]))
    assert sorted(pairs) == [(1, 16, 29), (1, 26, 29), (2, 26, 29)]
    hints = [args for args in workers.values() if args["taskId"] == 29]
    assert [args["kernel-fanin-via-control"] for args in hints] == ["t27 ← t16, t26", "t27 ← t26"]
    assert all(args["fanin-hint"] == "3: [t16, t27, t28]" for args in hints)


@pytest.mark.parametrize("dropped,expected", [(0, [(16, 27), (27, 29)]), (1, [(16, 29)])])
def test_calendar_control_completion_flow(tmp_path, dropped, expected):
    coordinates = dict(execution_sequence=1, block_index=0, block_count=1, worker_id=1, cluster_index=0, cluster_lane=1)
    issue = dict(**coordinates, kind="completion_issue", time_us=23, cycles=23, contribution=1, task_id=27)
    timing = [
        dict(**coordinates, task_id=29, kind=kind, time_us=ts, cycles=ts)
        for kind, ts in (("row_begin", 22), ("inputs_ready", 28), ("ready", 29))
    ]
    trace = _trace(
        [_task_row(16, 0), _task_row(29, 1, dispatch=30, receive=31, start=32, end=40)],
        tmp_path / "control.json",
        runtime_name=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        chip_swimlane_level=2,
        calendar_task_events={
            "records": [issue, *timing],
            "dropped": dropped,
            "unmatched_deferred_updates": 0,
            "folded_task_ids": [],
            "inline_completed_task_ids": [],
        },
        deps_edges={16: [27], 27: [29], 28: [29]},
        deps_kernel_map={27: [-1, -1, -1]},
        deps_block_map={27: 1},
        sources_by_consumer={29: {27: {"explicit"}, 28: {"creator"}}},
    )
    events = [e for e in trace["traceEvents"] if e["pid"] == 4]
    bars = {e["id"]: e["args"]["taskId"] for e in events if e["ph"] == "X"}
    for marker in (e for e in events if e["ph"] == "i"):
        assert marker["name"] == "t27-Control completion"
        assert (marker["ts"], marker["args"]["evidence"]) == (23, "completion_issue")
        bars[marker["id"]] = marker["args"]["task_id"]
    starts = {e["id"]: bars[e["bind_id"]] for e in events if e["ph"] == "s"}
    assert sorted((starts[e["id"]], bars[e["bind_id"]]) for e in events if e["ph"] == "f") == expected
    consumer = next(e for e in events if e["ph"] == "X" and e["args"]["taskId"] == 29)
    assert consumer["args"]["fanin-sources"] == "t27 (explicit), t28 (creator)"
    spans = [e["args"] for e in trace["traceEvents"] if e["ph"] == "X" and e["cat"] == "calendar_task_timing"]
    wait, finalize = spans
    assert wait["kind"] == "input_wait"
    assert wait["fanin-sources"] == consumer["args"]["fanin-sources"]
    assert wait.get("kernel-fanin-via-control") == consumer["args"].get("kernel-fanin-via-control")
    assert finalize["kind"] == "finalize_ready"
    assert "fanin-sources" not in finalize


def _count_dependency_flow_starts(trace_path, *, pid, tid=None):
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    return sum(
        1
        for e in events
        if e.get("cat") == "flow"
        and e.get("name") in ("dependency", "hb_violation")
        and e.get("ph") == "s"
        and e.get("pid") == pid
        and (tid is None or e.get("tid") == tid)
    )


def _first_worker_dependency_flow(trace_path):
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    flow_id = next(
        e["id"]
        for e in events
        if e.get("cat") == "flow"
        and e.get("name") in ("dependency", "hb_violation")
        and e.get("ph") == "s"
        and e.get("pid") == 4
    )
    return [e for e in events if e.get("cat") == "flow" and e.get("id") == flow_id and e.get("pid") == 4]


def _first_scheduler_dependency_flow(trace_path):
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    flow_id = next(
        e["id"]
        for e in events
        if e.get("cat") == "flow"
        and e.get("name") in ("dependency", "hb_violation")
        and e.get("ph") == "s"
        and e.get("pid") == 3
    )
    return [e for e in events if e.get("cat") == "flow" and e.get("id") == flow_id and e.get("pid") == 3]


def _worker_flow_finish_tids(trace_path):
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    return {
        e["tid"]
        for e in events
        if e.get("cat") == "flow"
        and e.get("name") in ("dependency", "hb_violation")
        and e.get("ph") == "f"
        and e.get("pid") == 4
    }


def _has_spmd_block_level_track(trace_path):
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    return any(
        e.get("ph") == "M" and e.get("name") == "thread_name" and e.get("args", {}).get("name") == "SPMD (block-level)"
        for e in events
    )


def _core_tid(core_id):
    return 10000 + core_id * 10


def _generate_trace(tasks, deps_edges, deps_block_map, tmp_path):
    out = tmp_path / "trace.json"
    _trace(
        tasks,
        str(out),
        deps_edges=deps_edges,
        deps_block_map=deps_block_map,
    )
    return out


def _write_l3_host_log(root, rank, *, host_shift_ns, sched_window_ns):
    """The Host log that brackets one Rank's device work.

    Containment reads the outer window out of this, so a Rank capture without
    one cannot be placed. The `sched` window differs per Rank, which is what
    lets the two artifacts be paired without either naming the other.
    """
    pid = 1000 + rank
    prefix = f"[mono_ns={host_shift_ns + 1_000}][T0x1][TIMING] emit_host_span: "
    lines = [
        f"{prefix}[STRACE] v=1 pid={pid} tid={pid} inv=1 hid=abc depth=0 "
        f"name=chip.run ts={host_shift_ns + 1_000} dur=8000 ",
        f"{prefix}[STRACE] v=1 pid={pid} tid={pid} inv=1 hid=abc depth=1 "
        f"name=chip.run.runner_run ts={host_shift_ns + 1_000} dur=8000 ",
        f"{prefix}[STRACE] v=1 pid={pid} tid={pid} inv=1 hid=abc depth=2 "
        f"name=chip.run.runner_run.device_wall ts=0 dur=2000 clk=dev",
        f"{prefix}[STRACE] v=1 pid={pid} tid={pid} inv=1 hid=abc depth=3 "
        f"name=chip.run.runner_run.device_wall.sched ts=700 dur={sched_window_ns} clk=dev",
    ]
    (root / f"host.{pid}.log").write_text("\n".join(lines) + "\n")


def _write_l3_rank(
    root,
    rank,
    *,
    host_shift_ns,
    task_id,
    clock_domain="same-boot",
    dispatch="d0",
    sched_record_ns=None,
    successor_task_id=None,
):
    """One Rank's capture, its Host log and its sibling name map.

    ``successor_task_id`` adds a second task behind the first, for a case that
    needs an edge between two tasks of the same run. Omitted by default, so a
    case that is not about dependencies keeps the single-task capture.
    """
    rank_dir = root / f"rank{rank}" / dispatch
    rank_dir.mkdir(parents=True)
    device_base = 100 + rank * 100_000
    # One scheduler phase per Rank, each a different length, so the Host log's
    # `sched` window identifies which Rank it brackets. A caller that wants two
    # Ranks to be indistinguishable passes the same length for both.
    if sched_record_ns is None:
        sched_record_ns = 50 + rank * 100
    _write_l3_host_log(root, rank, host_shift_ns=host_shift_ns, sched_window_ns=sched_record_ns + 50)
    capture = (
        Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=1_000_000_000)
        # Host orchestration records below are produced by host_build_graph alone,
        # so this capture names that runtime: a tmr document carrying them could
        # not come off a real run.
        .metadata(core_to_thread=[0], orchestrator_clock_domain="host_monotonic_ns", collection={})
        .host_orchestrated(origin_ns=host_shift_ns + 1_500, clock_domain_id=clock_domain)
        .task(
            task_id=task_id,
            reg_task_id=1,
            start=device_base + 1_000,
            end=device_base + 1_100,
            dispatch=device_base + 900,
            finish=device_base + 1_200,
        )
        .sched_phase(
            phase="dispatch",
            start=device_base + 800,
            end=device_base + 800 + sched_record_ns,
        )
        .host_orch_phase(
            task_id=task_id,
            start_ns=host_shift_ns + 1_500,
            end_ns=host_shift_ns + 1_800,
        )
    )
    if successor_task_id is not None:
        # Behind the first task and still inside the Host log's device window,
        # so adding it changes which spans exist, not where the Rank is placed.
        capture = capture.task(
            task_id=successor_task_id,
            reg_task_id=2,
            start=device_base + 1_300,
            end=device_base + 1_400,
            dispatch=device_base + 1_250,
            finish=device_base + 1_450,
        )
    (rank_dir / "chip_swimlane_records.json").write_text(json.dumps(capture.build()))
    (rank_dir / "name_map.json").write_text(json.dumps({"callable_id_to_name": {"0": f"kernel_r{rank}"}}))
    return rank_dir


def _write_hbg_l3_rank(root, rank, *, host_shift_ns, task_id, clock_domain="same-boot", dispatch="d0"):
    """The same Rank, but scheduled by an AICore rather than the AICPU."""
    rank_dir = root / f"rank{rank}" / dispatch
    rank_dir.mkdir(parents=True)
    device_base = 100 + rank * 100_000
    sched_record_ns = 50 + rank * 100
    _write_l3_host_log(root, rank, host_shift_ns=host_shift_ns, sched_window_ns=sched_record_ns + 50)
    records = (
        Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=1_000_000_000)
        .metadata(core_to_thread=[0], orchestrator_clock_domain="host_monotonic_ns")
        .host_orchestrated(origin_ns=host_shift_ns + 1_500, clock_domain_id=clock_domain)
        .task(
            task_id=task_id,
            reg_task_id=1,
            start=device_base + 1_000,
            end=device_base + 1_100,
            dispatch=device_base + 900,
            finish=device_base + 1_200,
        )
        .aicore_sched_phase(
            phase="dispatch",
            start=device_base + 800,
            end=device_base + 800 + sched_record_ns,
            scheduler_id=rank,
            task_id=task_id,
        )
        .host_orch_phase(
            task_id=task_id,
            start_ns=host_shift_ns + 1_500,
            end_ns=host_shift_ns + 1_800,
        )
        .build()
    )
    records["metadata"]["collection"]["host_invocation"] = {"pid": 1000 + rank, "inv": 1}
    records_path = rank_dir / "chip_swimlane_records.json"
    records_path.write_text(json.dumps(records))
    (rank_dir / "name_map.json").write_text(json.dumps({"callable_id_to_name": {"0": f"kernel_r{rank}"}}))
    capture_dir = rank_dir

    pid = 1000 + rank
    compact_log = capture_dir / f"host_clock_alignment.{pid}.log"
    (root / f"host.{pid}.log").rename(compact_log)
    return capture_dir


def _write_dispatch_identity(capture_dir, *, run_id, task_slot, group_index, group_size, endpoint_dispatch_id=None):
    rank = int(capture_dir.parent.name.removeprefix("rank"))
    capture_index = int(capture_dir.name.removeprefix("d"))
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "task_slot": task_slot,
        "group_index": group_index,
        "group_size": group_size,
        "chip_rank": rank,
        "local_capture_index": capture_index,
        "endpoint_dispatch_id": capture_index + 1 if endpoint_dispatch_id is None else endpoint_dispatch_id,
        "pipeline_slot": 0,
        "pipeline_generation": 1,
        "callable_digest": "ab" * 32,
    }
    (capture_dir / "dispatch_identity.json").write_text(json.dumps(payload))


def test_graph_color_cli_modes():
    parser = sc._build_parser()
    assert parser.parse_args(["capture.json"]).graph_color_by == "graph"
    for mode in ("graph", "instance"):
        assert parser.parse_args(["capture.json", "--graph-color-by", mode]).graph_color_by == mode


@pytest.mark.parametrize("same_callable", [True, False])
def test_two_rank_graph_colors_scope_definition_and_invocation(tmp_path, same_callable):
    root = tmp_path / "dfx_outputs"
    for rank in (0, 1):
        path = _write_hbg_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=_hbg_sub_task(0, 0))
        records = path / "chip_swimlane_records.json"
        metadata = json.loads(records.read_text())["metadata"]
        start = 1100 + rank * 100_000
        raw = (
            Capture(runtime=HBG_RUNTIME, level=1, scheduler_model=CALENDAR_MODEL)
            .metadata(**metadata)
            .aicore_task(task_id=_hbg_sub_task(0, 0), start=start, end=start + 100)
            .build()
        )
        content = 10 if same_callable else 10 + rank
        raw["graph_instances"] = [[0, f"callable/{content}/id/7", 0]]
        raw["graph_kernel_ids"] = [[[-1, 7 + rank, -1]]]
        (path / "name_map.json").write_text(json.dumps({"callable_id_to_name": {str(7 + rank): f"kernel_r{rank}"}}))
        records.write_text(json.dumps(raw))
    output = tmp_path / "graphs.json"
    args = sc._build_parser().parse_args(
        [
            str(root),
            "--dispatch",
            "d0",
            "--rank-pid",
            "0=1000",
            "--rank-pid",
            "1=1001",
            "--graph-color-by",
            "instance",
            "-o",
            str(output),
        ]
    )
    sc._generate_l3_trace(args, root)
    events = json.loads(output.read_text())["traceEvents"]
    assert {e["name"] for e in events if "graph_shell" in e.get("args", {})} == {
        "G0#0/t0 · kernel_r0",
        f"G{0 if same_callable else 1}#0/t0 · kernel_r1",
    }
    members = sorted(
        (event["args"] for event in events if "graph_shell" in event.get("args", {})),
        key=lambda a: a["rank"],
    )
    left, right = members
    assert (left["rank"], right["rank"]) == (0, 1)
    assert (left["subtask_slot"], right["subtask_slot"]) == (1, 1)
    assert (left["graph_instance"] == right["graph_instance"]) == same_callable
    assert left["correlation_id"] != right["correlation_id"]
    assert left["graph_hue"] != right["graph_hue"]


def test_recorded_window_refuses_multi_rank_host_placement_without_source_changes(tmp_path):
    root = tmp_path / "dfx_outputs"
    paths = [_write_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7) for rank in (0, 1)]
    for path in paths:
        records = path / "chip_swimlane_records.json"
        raw = json.loads(records.read_text())
        raw["metadata"]["collection"] = {"recorded_window": True, "counts_unknown": True}
        records.write_text(json.dumps(raw))
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    output = tmp_path / "rejected.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])
    with pytest.raises(ValueError, match="recorded windows cannot be merged"):
        sc._generate_l3_trace(args, root)
    assert not output.exists()
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_native_exports_retain_clock_and_completeness_metadata(tmp_path, monkeypatch):
    from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace  # noqa: PLC0415

    from simpler_setup.tools import l2_pftrace  # noqa: PLC0415

    def read_metadata(path):
        trace = Trace.FromString(path.read_bytes())
        (field,) = [
            field
            for packet in trace.packet
            for field in packet.chrome_events.metadata
            if field.name == "simpler.swimlane"
        ]
        return json.loads(field.json_value)

    def convert(source, output, *options):
        monkeypatch.setattr(sys, "argv", ["converter", str(source), *options, "-o", str(output)])
        assert sc.main() == 0

    root = tmp_path / "dfx_outputs"
    for rank in (0, 1):
        _write_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7)
    merged = tmp_path / "merged.pftrace"
    convert(root, merged, "--dispatch", "d0")
    packets = Trace.FromString(merged.read_bytes()).packet
    dispatch_at_825 = {
        flow: i
        for i, packet in enumerate(packets)
        if packet.timestamp == 825
        and packet.track_event.name == "dispatch"
        and packet.track_event.type == packet.track_event.TYPE_INSTANT
        for flow in packet.track_event.flow_ids
    }
    (arrow,) = [
        (dispatch_at_825[flow], i)
        for i, packet in enumerate(packets)
        if packet.timestamp == 825 and packet.track_event.name == "task(t7)"
        for flow in packet.track_event.terminating_flow_ids
        if flow in dispatch_at_825
    ]
    assert arrow[0] < arrow[1]
    metadata = read_metadata(merged)
    assert metadata["cross_rank_uncertainty_ns"] == 12_000
    assert [r["placement"]["slack_ns"] for r in metadata["ranks"]] == [6_000, 6_000]

    source = root / "rank0" / "d0" / "chip_swimlane_records.json"
    raw = json.loads(source.read_text())
    raw["metadata"].pop("clock_alignment", None)
    raw["metadata"]["host_capture"].update(status="dropped", dropped_records=1, error="record_allocation_failed")
    standalone = tmp_path / "partial.json"
    standalone.write_text(json.dumps(raw))
    native, chrome = tmp_path / "partial.pftrace", tmp_path / "converted.json"
    convert(standalone, native)
    convert(standalone, chrome)
    expected = json.loads(chrome.read_text())["metadata"]
    assert expected["trace_status"] == "partial"
    assert expected["cross_domain_latency_available"] is False
    assert expected["cross_domain_gap_unknown"] is True
    assert read_metadata(native) == expected

    repacked = tmp_path / "repacked.pftrace"
    monkeypatch.setattr(sys, "argv", ["l2_pftrace", str(chrome), str(repacked)])
    l2_pftrace.main()
    assert read_metadata(repacked) == expected


def test_device_execution_trace_preserves_shared_host_preparation(tmp_path):
    recording = tmp_path / "recording_3"
    execution = recording / "execution_19"
    execution.mkdir(parents=True)
    raw_path = execution / "chip_swimlane_records.json"
    preparation_path = recording / "host_preparation.json"
    preparation_path.write_text("{}")
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    trace_path = trace_dir / "execution.json"
    end = {"sequence": 19, "recording_key": 3}
    capture = Capture(runtime=HBG_RUNTIME)
    capture.aicore_task(task_id=4, core_id=0, start=10, end=20)
    capture.metadata(
        collection={"recorded_window": True, "execution_end": end},
        host_preparation_file="../host_preparation.json",
    )
    raw = capture.build()
    raw_path.write_text(json.dumps(raw))
    data = sc._decode_perf_data(raw)

    assert sc._convert_recorded_window(data, raw_path, trace_path) == 0
    trace = json.loads(trace_path.read_text())
    assert trace["metadata"]["collection"]["execution_end"] == end
    assert "host_invocation" not in trace["metadata"]["collection"]
    assert [e["args"]["execution_sequence"] for e in trace["traceEvents"] if e["ph"] == "X"] == [19]
    assert (trace_dir / trace["metadata"]["host_preparation_source"]).resolve() == preparation_path
    assert sum(event["ph"] == "X" for event in trace["traceEvents"]) == 1
    with pytest.raises(ValueError, match="must not replace its raw input"):
        sc._convert_recorded_window(data, raw_path, preparation_path)
    assert preparation_path.read_text() == "{}"

    for invalid in ("../../host_preparation.json", "../another.json", "/host_preparation.json"):
        data["host_preparation_source"] = invalid
        with pytest.raises(ValueError, match="host_preparation_file"):
            sc._convert_recorded_window(data, raw_path, trace_path)


def test_l3_directory_merge_uses_common_host_origin_and_rank_namespaces(tmp_path):
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    output_path, rank_metadata = sc._generate_l3_trace(args, root)

    assert output_path == output
    assert [item["rank"] for item in rank_metadata] == [0, 1]
    trace = json.loads(output.read_text())
    # The axis starts at the earliest window any Rank can have begun in, and
    # each Rank is drawn at the earliest position its own window allows.
    assert trace["metadata"]["runtime"] == HBG_RUNTIME
    assert trace["metadata"]["global_origin_ns"] == 1_000
    assert trace["metadata"]["host_clock_domain_id"] == "same-boot"
    assert trace["metadata"]["layout"] == "containment_spliced_multi_rank"
    # 8 us of window around a 2 us run wall, twice: either end of a cross-Rank
    # read carries its own Rank's 6 us.
    assert trace["metadata"]["cross_rank_uncertainty_ns"] == 12_000
    assert trace["metadata"]["dispatch_pairing"] == "local_capture_index"
    assert [item["placement"]["slack_ns"] for item in rank_metadata] == [6_000, 6_000]
    assert [item["placement"]["outer_pid"] for item in rank_metadata] == [1_000, 1_001]
    assert [item["host_pairing"]["source"] for item in rank_metadata] == ["device_window_fit"] * 2

    process_names = {
        event["args"]["name"]
        for event in trace["traceEvents"]
        if event.get("ph") == "M" and event.get("name") == "process_name"
    }
    assert "rank0 / Worker View" in process_names
    assert "rank1 / Worker View" in process_names
    worker_events = {
        event["args"]["taskId"]: event
        for event in trace["traceEvents"]
        if event.get("ph") == "X" and event.get("cat") == "event" and event.get("pid") % 100 == 4
    }
    assert worker_events[7]["pid"] == 104
    assert worker_events[7]["ts"] == 0.925
    assert worker_events[8]["pid"] == 204
    assert worker_events[8]["ts"] == 10.925
    # Every drawn slice carries the bound its Rank was placed under, so a
    # displacement between two Ranks can be read against it without leaving
    # the slice. The full record stays in `metadata.ranks[]`.
    assert [worker_events[task]["args"]["slack_ns"] for task in (7, 8)] == [6_000, 6_000]
    assert {
        event["args"]["slack_ns"]
        for event in trace["traceEvents"]
        if event.get("ph") == "X" and event["pid"] >= sc._RANK_PID_STRIDE
    } == {6_000}


@pytest.mark.parametrize("saved", [False, True], ids=["live", "saved"])
def test_hbg_frequency_preserves_display_origin_and_alignment(tmp_path, saved):
    path = _write_hbg_l3_rank(tmp_path, 0, host_shift_ns=0, task_id=7) / "chip_swimlane_records.json"
    raw, placement = sc._prepare_capture_clock_alignment(path)
    assert placement is not None
    if saved:
        placement = None
    # The first sample maps to 1000 ns, before the Host origin at 1500 ns.
    raw["soc_frequency"] = {"aicore_mhz": [[100, 800], [1100, 1650]]}
    data = sc._decode_perf_data(raw, placement=placement)
    assert data["timeline_metadata"]["source_timeline_origin_ns"] == 1500
    assert data["timeline_metadata"]["timeline_origin_ns"] == 1500
    assert data["soc_frequency"] == [(0.5, 1650)]
    assert data["aicpu_orchestrator_phases"][0][0]["start_time_us"] == 0
    task = data["tasks"][0]
    assert task["start_time_us"] == 0.5
    assert task["end_time_us"] == 0.6

    fixed = sc._decode_perf_data(raw, placement=placement, timeline_origin_ns=1500)
    assert fixed["timeline_metadata"]["timeline_origin_ns"] == 1500
    assert fixed["soc_frequency"] == [(0.5, 1650)]
    assert fixed["tasks"][0]["start_time_us"] == 0.5


@pytest.mark.parametrize("launch_marker", [False, True])
def test_l3_frequency_stays_in_each_rank_device_window(tmp_path, launch_marker):
    root = tmp_path / "dfx_outputs"
    _write_hbg_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    directory = _write_hbg_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    if launch_marker:
        with (directory / "host_clock_alignment.1001.log").open("a") as log:
            log.write(
                "[STRACE] v=1 pid=1001 tid=1001 inv=1 hid=abc depth=2 "
                "name=chip.run.runner_run.aicpu_launch ts=12000 dur=0\n"
            )
    path = directory / "chip_swimlane_records.json"
    raw = json.loads(path.read_text())
    # Rank 1's 2 us device block spans [100100, 102100) at 1 GHz, inside a longer execution.
    raw["metadata"]["collection"]["execution_end"] = {"sequence": 1, "start_cycle": 89_000, "end_cycle": 103_000}
    raw["soc_frequency"] = {
        "aicore_mhz": [
            [89_700, 800],
            [100_000, 900],
            [100_100, 1500],
            [101_100, 1650],
            [102_099, 1700],
            [102_100, 950],
        ]
    }
    path.write_text(json.dumps(raw))
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])
    output, _ = sc._generate_l3_trace(args, root)
    trace = json.loads(output.read_text())
    assert trace["metadata"]["global_origin_ns"] == 1000
    events = trace["traceEvents"]
    start_us = 11 if launch_marker else 10
    assert [(e["ts"], e["args"]["MHz"]) for e in events if e["ph"] == "C"] == [
        (start_us, 1500),
        (start_us + 1, 1650),
        (start_us + 1.999, 1700),
    ]
    assert sorted(e["ts"] for e in events if e.get("name") == "chip.run") == [0, 10]
    workers = [e for e in events if e["ph"] == "X" and e["pid"] % 100 == 4]
    assert sorted(e["ts"] for e in workers) == [1, start_us + 1]
    assert all(e["dur"] == pytest.approx(0.1) for e in workers)


def _native_counter_samples(data):
    from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace  # noqa: PLC0415

    return sorted(
        (p.timestamp, p.track_event.counter_value)
        for p in Trace.FromString(data).packet
        if p.track_event.type == p.track_event.TYPE_COUNTER
    )


@pytest.mark.parametrize("repack", [False, True], ids=["direct", "repacked"])
def test_native_l3_frequency_stays_inside_rank_window_after_rounding(tmp_path, monkeypatch, repack):
    from simpler_setup.tools import l2_pftrace  # noqa: PLC0415

    root = tmp_path / "dfx_outputs"
    for rank in (0, 1):
        directory = _write_hbg_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7)
        path = directory / "chip_swimlane_records.json"
        raw = json.loads(path.read_text())
        if rank == 0:
            rows = [[100, 1500], [2100, 900]]
        else:
            # The join midpoint is cycle 100100.5. The last in-window point is at 11999.5 ns.
            raw["scheduler_tasks"]["records"][0][3] = 101_301
            rows = [[100_100, 800], [100_102, 1650], [102_100, 950], [102_101, 900]]
        raw["soc_frequency"] = {"aicore_mhz": rows}
        path.write_text(json.dumps(raw))

    native = tmp_path / "trace.pftrace"
    output = tmp_path / "trace.json" if repack else native
    monkeypatch.setattr(sys, "argv", ["converter", str(root), "--dispatch", "d0", "-o", str(output)])
    assert sc.main() == 0
    if repack:
        events = json.loads(output.read_text())["traceEvents"]
        assert [e["ts"] for e in events if e["ph"] == "C"] == [0, 10.0015, 11.9995]
        monkeypatch.setattr(sys, "argv", ["l2_pftrace", str(output), str(native)])
        l2_pftrace.main()

    assert _native_counter_samples(native.read_bytes()) == [(0, 1500), (10_002, 1650), (11_999, 950)]


def test_native_repack_excludes_true_end_only_for_rank_frequency():
    from simpler_setup.tools import l2_pftrace  # noqa: PLC0415

    metadata = {
        "layout": "containment_spliced_multi_rank",
        "global_origin_ns": 1000,
        "ranks": [{"rank": 1, "placement": {"place_lo_ns": 11_000, "device_extent_ns": 2000}}],
    }
    counter = {"ph": "C", "pid": 204, "cat": "frequency", "name": "AI Core"}
    events = [
        {**counter, "ts": 9.9999, "args": {"MHz": 900}},
        {**counter, "ts": 11.9995, "args": {"MHz": 950, "other": 7}},
        {**counter, "ts": 12, "args": {"MHz": 1500}},
    ]

    merged = l2_pftrace.encode_l2_trace(events, metadata=metadata)
    assert _native_counter_samples(merged) == [(11_999, 950), (12_000, 7)]
    standalone = l2_pftrace.encode_l2_trace(events)
    assert _native_counter_samples(standalone) == [(10_000, 900), (12_000, 7), (12_000, 950), (12_000, 1500)]


def test_l3_directory_merge_persists_hbg_alignment(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture_dir = _write_hbg_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    sc._generate_l3_trace(args, root)

    trace = json.loads(output.read_text())
    assert trace["metadata"]["runtime"] == HBG_RUNTIME
    raw = json.loads((capture_dir / "chip_swimlane_records.json").read_text())
    alignment = raw["metadata"]["clock_alignment"]
    assert alignment["status"] == "bounded"
    decoded = sc.read_perf_data(
        capture_dir / "chip_swimlane_records.json",
        timeline_origin_ns=trace["metadata"]["global_origin_ns"],
    )
    worker = next(
        event
        for event in trace["traceEvents"]
        if event.get("ph") == "X" and event.get("cat") == "event" and event.get("pid") == 104
    )
    assert worker["ts"] == decoded["tasks"][0]["receive_time_us"]


def test_l3_directory_merge_uses_new_alignment_when_writeback_fails(tmp_path, monkeypatch, capsys):
    root = tmp_path / "dfx_outputs"
    capture_dir = _write_hbg_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    records_path = capture_dir / "chip_swimlane_records.json"
    raw = json.loads(records_path.read_text())
    old_alignment = {
        "status": "bounded",
        "device_anchor_cycles": 900,
        "host_anchor_ns": 90_000,
        "host_anchor_min_ns": 90_000,
        "host_anchor_max_ns": 90_100,
    }
    raw["metadata"]["clock_alignment"] = old_alignment
    records_path.write_text(json.dumps(raw))

    rank_traces = []
    generate_trace = sc.generate_chrome_trace_json

    def record_rank_trace(*args, **kwargs):
        trace = generate_trace(*args, **kwargs)
        rank_traces.append(trace)
        return trace

    original_replace = sc.os.replace

    def fail_writeback(source, destination):
        if destination == records_path:
            raise OSError("read-only capture")
        return original_replace(source, destination)

    monkeypatch.setattr(sc, "generate_chrome_trace_json", record_rank_trace)
    monkeypatch.setattr(sc.os, "replace", fail_writeback)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    sc._generate_l3_trace(args, root)

    assert "could not save clock alignment: read-only capture" in capsys.readouterr().err
    assert json.loads(records_path.read_text())["metadata"]["clock_alignment"] == old_alignment
    new_alignment = rank_traces[0]["metadata"]["clock_alignment"]
    assert new_alignment["status"] == "bounded"
    assert new_alignment != old_alignment

    merged = json.loads(output.read_text())
    worker = next(
        event
        for event in merged["traceEvents"]
        if event.get("ph") == "X" and event.get("cat") == "event" and event.get("args", {}).get("taskId") == 7
    )
    receive_cycles = raw["aicore_tasks"][0][3] - raw["aicore_tasks"][0][5]
    mapped_ns = new_alignment["host_anchor_ns"] + (
        (receive_cycles - new_alignment["device_anchor_cycles"]) * 1_000_000_000 / raw["metadata"]["clock_freq_hz"]
    )
    expected_ts = (mapped_ns - merged["metadata"]["global_origin_ns"]) / 1000
    assert worker["ts"] == pytest.approx(expected_ts, abs=0.001)


def test_l3_directory_merge_groups_the_two_clock_domains_into_blocks(tmp_path):
    """Everything read off the Host log first, then the Chip captures.

    Interleaving them one Rank at a time puts a `CLOCK_MONOTONIC` window
    between two device timelines, which is the comparison the merge exists to
    make and the one a reader should not have to scroll past.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    sc._generate_l3_trace(args, root)

    events = json.loads(output.read_text())["traceEvents"]
    names = {event["pid"]: event["args"]["name"] for event in events if event.get("name") == "process_name"}
    # Perfetto orders process groups by pid and ignores `process_sort_index`,
    # so the pid order is the layout. Assert on it, not on the sort index.
    lanes = [names[pid] for pid in sorted(names)]
    assert lanes[:6] == [
        "rank0 / Host",
        "rank0 / Device phases (placed)",
        "rank0 / Placement Bound",
        "rank1 / Host",
        "rank1 / Device phases (placed)",
        "rank1 / Placement Bound",
    ], lanes
    assert all(name.startswith(("rank0 / ", "rank1 / ")) for name in lanes[6:])
    assert not any(name.endswith(("Host", "Device phases (placed)", "Placement Bound")) for name in lanes[6:]), lanes
    # The sort index mirrors the pid, for any viewer that does read it.
    sort = {event["pid"]: event["args"]["sort_index"] for event in events if event.get("name") == "process_sort_index"}
    assert sorted(sort, key=lambda pid: sort[pid]) == sorted(sort)


def test_l3_directory_merge_draws_the_host_log_beside_the_capture(tmp_path):
    """One trace carries both clock domains, joined by the placement.

    The Host call tree is on its own clock and carries no placement error; the
    `clk=dev` phases the same log holds are placed into the window and cover
    the head of the run the capture records nothing for.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    sc._generate_l3_trace(args, root)

    events = json.loads(output.read_text())["traceEvents"]
    names = {event["pid"]: event["args"]["name"] for event in events if event.get("name") == "process_name"}
    slices = [event for event in events if event.get("ph") == "X"]
    by_lane = {
        names[pid]: [event for event in slices if event["pid"] == pid]
        for pid in names
        if names[pid].startswith("rank0")
    }
    # The window is the same interval whether it is read off the Host lane or
    # off the bound lane — the second is drawn from the first.
    runner = next(e for e in by_lane["rank0 / Host"] if e["name"] == "chip.run.runner_run")
    outer = next(e for e in by_lane["rank0 / Placement Bound"] if e["name"].startswith("chip.run.runner_run ("))
    assert (runner["ts"], runner["dur"]) == (outer["ts"], outer["dur"])
    # The placed run wall starts at the window it was placed in, per the
    # lower-bound placement policy.
    wall = next(e for e in by_lane["rank0 / Device phases (placed)"] if e["name"].endswith("device_wall"))
    assert wall["ts"] == runner["ts"]
    assert wall["args"]["slack_ns"] == 6_000
    # Nothing is drawn before the axis origin.
    assert min(event["ts"] for event in slices) == 0.0


def test_l3_derived_host_logs_reopen_without_session_logs(tmp_path):
    root = tmp_path / "dfx_outputs"
    captures = [_write_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7) for rank in (0, 1)]
    for rank, capture in enumerate(captures):
        _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=rank, group_size=2)
    parent = root / "host.2000.log"
    parent.write_text(
        "[STRACE] v=1 pid=2000 tid=2000 inv=1 hid=abc depth=1 "
        "name=node.graph_build ts=100 dur=1950 run_id=17\n"
        "[STRACE] v=1 pid=2000 tid=2000 inv=1 hid=abc depth=1 "
        "name=node.dispatch ts=400 dur=100 run_id=17 task_slot=5\n"
        "[STRACE] v=1 pid=2000 tid=2000 inv=1 hid=abc depth=1 "
        "name=node.dispatch ts=500 dur=100 run_id=17 task_slot=6\n"
    )
    (root / "host.3000.log").write_text(
        "[STRACE] v=1 pid=3000 tid=3000 inv=2 hid=abc depth=1 "
        "name=network1.submit ts=250 dur=150 run_id=99 task_slot=2\n"
        "[STRACE] v=1 pid=3000 tid=3000 inv=2 hid=abc depth=1 "
        "name=network1.dispatch ts=300 dur=400 run_id=99 task_slot=2\n"
        "[STRACE] v=1 pid=3000 tid=3000 inv=2 hid=abc depth=1 "
        "name=network1.complete ts=500 dur=1000 run_id=99 task_slot=2\n"
        "[STRACE] v=1 pid=3000 tid=3000 inv=3 hid=abc depth=1 "
        "name=network1.dispatch ts=800 dur=300 run_id=99 task_slot=222\n"
        "[STRACE] v=1 pid=3000 tid=3000 inv=0 hid=abc depth=1 "
        "name=network1.scheduler_loop ts=600 dur=500\n"
    )
    sources = sorted(root.glob("host.*.log"))
    output = root / "l3_swimlane.json"
    args = sc._build_parser().parse_args(
        [
            str(root),
            "--dispatch-id",
            "17:5",
            "-o",
            str(output),
            "--publish-derived-host-logs",
            *sum((["--host-log", str(p)] for p in sources), []),
        ]
    )
    sc._generate_l3_trace(args, root)
    original = json.loads(output.read_text())
    assert all(not Path(path).is_absolute() for path in original["metadata"]["host_logs"])
    assert any(event.get("name") == "node.dispatch" for event in original["traceEvents"])
    assert any(event.get("name") == "node.graph_build" for event in original["traceEvents"])
    assert original["metadata"]["dispatcher_pids"] == [2000]
    assert not any(event.get("name", "").startswith("network1.") for event in original["traceEvents"])
    assert not any(
        event.get("name") == "node.dispatch" and event.get("args", {}).get("task_slot") == 6
        for event in original["traceEvents"]
    )
    for capture in captures:
        identity = json.loads((capture / "dispatch_identity.json").read_text())
        assert (capture / identity["host_trace"]).is_file()
        assert (capture / identity["parent_host_trace"]).is_file()
    assert (
        len(
            {
                json.loads((capture / "dispatch_identity.json").read_text())["host_trace_publication_id"]
                for capture in captures
            }
        )
        == 1
    )
    for source in sources:
        source.unlink()
    output.chmod(0o640)
    offline = sc._build_parser().parse_args([str(root), "--dispatch-id", "17:5", "-o", str(output)])
    sc._generate_l3_trace(offline, root)
    reopened = json.loads(output.read_text())
    assert output.stat().st_mode & 0o777 == 0o640
    assert reopened["traceEvents"] == original["traceEvents"]
    assert reopened["metadata"]["host_logs"] == original["metadata"]["host_logs"]

    for capture in captures:
        sidecar = capture / "dispatch_identity.json"
        identity = json.loads(sidecar.read_text())
        identity.pop("host_trace_publication_id")
        sidecar.write_text(json.dumps(identity))
    sc._generate_l3_trace(offline, root)
    assert json.loads(output.read_text())["traceEvents"] == original["traceEvents"]

    missing = captures[0] / json.loads((captures[0] / "dispatch_identity.json").read_text())["host_trace"]
    missing.unlink()
    with pytest.raises(ValueError, match="derived Host log is missing"):
        sc._generate_l3_trace(offline, root)


def _write_parent_dispatch_span(root, *, ts=400):
    (root / "host.2000.log").write_text(
        "[STRACE] v=1 pid=2000 tid=2000 inv=1 hid=abc depth=1 "
        f"name=node.dispatch ts={ts} dur=100 run_id=17 task_slot=5\n"
    )


def _paired_l3_with_parent(root):
    captures = [_write_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7) for rank in (0, 1)]
    for rank, capture in enumerate(captures):
        _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=rank, group_size=2)
    _write_parent_dispatch_span(root)
    sources = sorted(root.glob("host.*.log"))
    output = root / "l3_swimlane.json"
    args = sc._build_parser().parse_args(
        [
            str(root),
            "--dispatch-id",
            "17:5",
            "-o",
            str(output),
            "--publish-derived-host-logs",
            *sum((["--host-log", str(p)] for p in sources), []),
        ]
    )
    return captures, sources, output, args


def test_derived_logs_split_adjacent_records_by_invocation(tmp_path):
    root = tmp_path / "dfx_outputs"
    captures, _sources, _output, args = _paired_l3_with_parent(root)
    source = root / "host.1000.log"
    first = "[STRACE] v=1 pid=1000 tid=1000 inv=1 hid=abc depth=1 name=chip.run.bind ts=2000 dur=10 "
    other = "[STRACE] v=1 pid=1000 tid=1000 inv=2 hid=abc depth=1 name=chip.run.bind ts=3000 dur=10 "
    source.write_text(source.read_text() + first + other + first + "\n")

    sc._generate_l3_trace(args, root)

    identity = json.loads((captures[0] / "dispatch_identity.json").read_text())
    derived = (captures[0] / identity["host_trace"]).read_text()
    assert "inv=2" not in derived
    assert derived.count("name=chip.run.bind") == 2
    assert derived.count("[STRACE]") == 6


def test_derived_log_publication_rolls_back_all_rank_identities(tmp_path, monkeypatch):
    root = tmp_path / "dfx_outputs"
    captures, _sources, output, args = _paired_l3_with_parent(root)
    before = [(capture / "dispatch_identity.json").read_text() for capture in captures]
    original_replace = sc.os.replace
    failure_path = captures[1] / "dispatch_identity.json"

    def fail_second_sidecar(source, destination):
        if destination == failure_path:
            raise OSError("injected Rank 1 publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(sc.os, "replace", fail_second_sidecar)
    with pytest.raises(OSError, match="injected Rank 1"):
        sc._generate_l3_trace(args, root)
    assert [(capture / "dispatch_identity.json").read_text() for capture in captures] == before
    assert not output.exists()


def test_failed_republication_keeps_the_previous_derived_logs(tmp_path, monkeypatch):
    root = tmp_path / "dfx_outputs"
    captures, sources, output, args = _paired_l3_with_parent(root)
    sc._generate_l3_trace(args, root)
    previous_trace = json.loads(output.read_text())
    previous_identities = [(capture / "dispatch_identity.json").read_text() for capture in captures]
    previous_log_paths = {
        capture / json.loads(sidecar)[key]
        for capture, sidecar in zip(captures, previous_identities)
        for key in ("host_trace", "parent_host_trace")
    }
    previous_logs = {path: path.read_text() for path in previous_log_paths}

    source = root / "host.1000.log"
    source.write_text(
        source.read_text() + "[STRACE] v=1 pid=1000 tid=1000 inv=1 hid=abc depth=2 name=chip.run.bind ts=2000 dur=10\n"
    )
    original_replace = sc.os.replace
    failure_path = captures[1] / "dispatch_identity.json"

    def fail_second_sidecar(staged, destination):
        if destination == failure_path:
            raise OSError("injected Rank 1 publication failure")
        return original_replace(staged, destination)

    monkeypatch.setattr(sc.os, "replace", fail_second_sidecar)
    with pytest.raises(OSError, match="injected Rank 1"):
        sc._generate_l3_trace(args, root)
    assert [(capture / "dispatch_identity.json").read_text() for capture in captures] == previous_identities
    assert {path: path.read_text() for path in previous_logs} == previous_logs
    assert json.loads(output.read_text()) == previous_trace

    for source in sources:
        source.unlink()
    offline = sc._build_parser().parse_args([str(root), "--dispatch-id", "17:5", "-o", str(output)])
    sc._generate_l3_trace(offline, root)
    assert json.loads(output.read_text())["traceEvents"] == previous_trace["traceEvents"]


@pytest.mark.parametrize("failure_mode", ["directory", "replace"])
def test_failed_trace_write_restores_previous_host_links(tmp_path, monkeypatch, failure_mode):
    root = tmp_path / "dfx_outputs"
    captures, sources, output, args = _paired_l3_with_parent(root)
    sc._generate_l3_trace(args, root)
    previous_trace = json.loads(output.read_text())
    previous_identities = [(capture / "dispatch_identity.json").read_text() for capture in captures]

    source = root / "host.1000.log"
    source.write_text(
        source.read_text() + "[STRACE] v=1 pid=1000 tid=1000 inv=1 hid=abc depth=2 name=chip.run.bind ts=2000 dur=10\n"
    )
    if failure_mode == "directory":
        blocked_output = root / "blocked.json"
        blocked_output.mkdir()
        args.output = str(blocked_output)
    else:
        original_replace = sc.os.replace

        def fail_trace_replace(staged, destination):
            if destination == output:
                raise OSError("injected trace replace failure")
            return original_replace(staged, destination)

        monkeypatch.setattr(sc.os, "replace", fail_trace_replace)
    with pytest.raises(OSError):
        sc._generate_l3_trace(args, root)

    assert [(capture / "dispatch_identity.json").read_text() for capture in captures] == previous_identities
    assert json.loads(output.read_text()) == previous_trace
    for source in sources:
        source.unlink()
    offline_output = root / "reopened.json"
    offline = sc._build_parser().parse_args([str(root), "--dispatch-id", "17:5", "-o", str(offline_output)])
    sc._generate_l3_trace(offline, root)
    assert json.loads(offline_output.read_text())["traceEvents"] == previous_trace["traceEvents"]


def test_offline_merge_rejects_mixed_derived_log_publications(tmp_path):
    root = tmp_path / "dfx_outputs"
    captures, sources, output, args = _paired_l3_with_parent(root)
    sc._generate_l3_trace(args, root)
    sidecar = captures[0] / "dispatch_identity.json"
    identity = json.loads(sidecar.read_text())
    identity["host_trace_publication_id"] = "0" * 32
    sidecar.write_text(json.dumps(identity))
    for source in sources:
        source.unlink()

    offline = sc._build_parser().parse_args([str(root), "--dispatch-id", "17:5", "-o", str(output)])
    with pytest.raises(ValueError, match="different publications"):
        sc._generate_l3_trace(offline, root)


def test_ambiguous_parent_pids_leave_rank_timeline_without_parent_spans(tmp_path):
    root = tmp_path / "dfx_outputs"
    _captures, _sources, output, args = _paired_l3_with_parent(root)
    other_parent = root / "host.3000.log"
    other_parent.write_text(
        "[STRACE] v=1 pid=3000 tid=3000 inv=1 hid=abc depth=1 name=node.submit ts=500 dur=100 run_id=17 task_slot=5\n"
    )
    args.host_log.append(str(other_parent))

    sc._generate_l3_trace(args, root)

    trace = json.loads(output.read_text())
    assert trace["metadata"]["parent_dispatch_status"] == "missing"
    assert trace["metadata"]["dispatcher_pids"] == []
    assert trace["metadata"]["rank_count"] == 2
    assert not any(event.get("name", "").startswith("node.") for event in trace["traceEvents"])


@pytest.mark.parametrize("session_available", [True, False])
def test_parent_paired_l3_keeps_rank_merge_without_parent_log(tmp_path, session_available):
    root = tmp_path / "dfx_outputs"
    captures, _sources, output, args = _paired_l3_with_parent(root)
    if session_available:
        # Another dispatch overlaps the Rank windows but must not be drawn as
        # the missing parent of this group.
        (root / "host.2000.log").write_text(
            "[STRACE] v=1 pid=2000 tid=2000 inv=1 hid=abc depth=1 "
            "name=node.dispatch ts=1500 dur=20000 run_id=17 task_slot=6\n"
        )
        args.host_log = [str(source) for source in sorted(root.glob("host.*.log"))]
    else:
        (root / "host.2000.log").unlink()
        # The automatic path has no --host-log and discovers only Rank-local
        # alignment files after the session spool becomes unavailable.
        for rank, capture in enumerate(captures):
            (root / f"host.{1000 + rank}.log").rename(capture / f"host_clock_alignment.{1000 + rank}.log")
        args.host_log = []

    sc._generate_l3_trace(args, root)
    for capture in captures:
        identity = json.loads((capture / "dispatch_identity.json").read_text())
        if session_available:
            assert (capture / identity["host_trace"]).is_file()
        else:
            assert "host_trace" not in identity
        assert "parent_host_trace" not in identity
    trace = json.loads(output.read_text())
    assert trace["metadata"]["parent_dispatch_status"] == "missing"
    assert trace["metadata"]["rank_count"] == 2
    assert trace["metadata"]["dispatcher_pids"] == []
    if session_available:
        for source in sorted(root.glob("host.*.log")):
            source.unlink()
        offline = sc._build_parser().parse_args([str(root), "--dispatch-id", "17:5", "-o", str(output)])
        sc._generate_l3_trace(offline, root)
        reopened = json.loads(output.read_text())
        assert reopened["metadata"]["parent_dispatch_status"] == "missing"
        assert reopened["traceEvents"] == trace["traceEvents"]


def test_manual_host_log_merges_without_writing_derived_paths(tmp_path):
    root = tmp_path / "dfx_outputs"
    captures, sources, output, args = _paired_l3_with_parent(root)
    session = tmp_path / "session_logs"
    session.mkdir()
    external = [source.rename(session / source.name) for source in sources]
    args.host_log = [str(path) for path in external]
    args.publish_derived_host_logs = False

    sc._generate_l3_trace(args, root)

    metadata = json.loads(output.read_text())["metadata"]
    assert metadata["parent_dispatch_status"] == "present"
    assert metadata["host_logs"] == [str(path) for path in external]
    for capture in captures:
        assert "host_trace" not in json.loads((capture / "dispatch_identity.json").read_text())


def test_manual_host_log_merges_legacy_captures_without_sidecars(tmp_path):
    root = tmp_path / "dfx_outputs"
    for rank in (0, 1):
        _write_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7)
    sources = sorted(root.glob("host.*.log"))
    output = root / "manual.json"
    args = sc._build_parser().parse_args(
        [str(root), "--dispatch", "d0", "-o", str(output), *sum((["--host-log", str(p)] for p in sources), [])]
    )

    sc._generate_l3_trace(args, root)

    assert json.loads(output.read_text())["metadata"]["rank_count"] == 2


def test_parent_dispatch_uses_the_latest_matching_submission_before_the_rank():
    lines = [
        f"[STRACE] v=1 pid=2000 tid=2000 inv=1 hid=abc depth=0 name={name} ts={start} dur=20 run_id=17 task_slot=5"
        for name, start in (
            ("node.submit", 100),
            ("node.dispatch", 120),
            ("node.complete", 300),
            ("node.submit", 800),
            ("node.dispatch", 820),
            ("node.complete", 1600),
        )
    ]
    selected = sc._dispatcher_spans(list(parse_spans(lines)), set(), (1000, 1500), (17, 5))
    assert [(span.name, span.ts) for span in selected] == [
        ("node.submit", 800),
        ("node.dispatch", 820),
        ("node.complete", 1600),
    ]


def test_l3_directory_merge_leaves_the_standalone_host_swimlane_alone(tmp_path):
    """The merge reads the same log; it does not change what the other tool writes."""
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    logs = sorted(root.glob("host.*.log"))
    spans = [span for log in logs for span in parse_spans(log.read_text().splitlines())]

    before = build_host_trace(spans)
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(tmp_path / "l3.json")])
    sc._generate_l3_trace(args, root)

    assert build_host_trace(spans) == before


def test_l3_directory_merge_keeps_scheduler_streams_and_lifecycle_records(tmp_path):
    root = tmp_path / "dfx_outputs"
    for rank in (0, 1):
        capture_dir = _write_hbg_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank + 7)
        records_path = capture_dir / "chip_swimlane_records.json"
        records = json.loads(records_path.read_text())
        device_base = records["aicore_tasks"][0][3] - 1_000
        # Replaces the built stream: this test needs each Rank's three stream
        # ids to differ from one another, which is what it is checking survives
        # the merge.
        records["scheduler_records"] = {
            "streams": [
                {
                    "platform": "a5",
                    "producer": "aicore",
                    "scheduler_id": rank + 2,
                    "worker_id": rank + 4,
                    "core_type": "aiv",
                    "physical_core_id": rank,
                    "capture": {"committed": 1, "dropped": 0, "truncated": False},
                    "records": [
                        {
                            "start_cycles": device_base + 700,
                            "end_cycles": device_base + 750,
                            "loop_iter": 0,
                            "kind": "state_probe",
                            "tasks_processed": 1,
                            "task_id": rank + 7,
                        }
                    ],
                    "metrics": [],
                }
            ],
        }
        records["aicpu_lifecycle_records"] = [
            {
                "aicpu_thread_id": rank,
                "register_release_start_cycles": device_base + 600,
                "register_release_end_cycles": device_base + 650,
            }
        ]
        records["scheduler_tasks"]["producer"] = "aicore"
        records_path.write_text(json.dumps(records))

    output = tmp_path / "l3.json"
    # AICore streams do not identify the logged AICPU sched window.
    # Pin the processes for these otherwise indistinguishable captures.
    args = sc._build_parser().parse_args(
        [
            str(root),
            "--dispatch",
            "d0",
            "-o",
            str(output),
            "--rank-pid",
            "0=1000:1",
            "--rank-pid",
            "1=1001:1",
        ]
    )

    sc._generate_l3_trace(args, root)

    events = json.loads(output.read_text())["traceEvents"]
    process_names = {
        event["args"]["name"] for event in events if event.get("ph") == "M" and event.get("name") == "process_name"
    }
    assert "rank0 / AICore Scheduler" in process_names
    assert "rank1 / AICore Scheduler" in process_names
    assert not any(name.endswith(" / Scheduler View") for name in process_names)
    register_releases = [event for event in events if event.get("name") == "register_release"]
    assert {event["args"]["rank"] for event in register_releases} == {0, 1}


def test_l3_parent_dispatch_identity_pairs_different_local_capture_indexes(tmp_path):
    root = tmp_path / "dfx_outputs"
    rank0 = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, dispatch="d0")
    rank1 = _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8, dispatch="d1")
    _write_dispatch_identity(rank0, run_id=17, task_slot=5, group_index=0, group_size=2)
    _write_dispatch_identity(rank1, run_id=17, task_slot=5, group_index=1, group_size=2)
    _write_parent_dispatch_span(root)
    output = tmp_path / "semantic.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch-id", "17:5", "-o", str(output)])

    _, rank_metadata = sc._generate_l3_trace(args, root)

    trace = json.loads(output.read_text())
    assert [Path(item["input"]).parent.name for item in rank_metadata] == ["d0", "d1"]
    assert trace["metadata"]["dispatch_pairing"] == "parent_dispatch_identity"
    assert trace["metadata"]["dispatch_identity"] == {
        "run_id": 17,
        "task_slot": 5,
        "group_size": 2,
        "callable_digest": "ab" * 32,
    }
    assert [item["dispatch_identity"]["group_index"] for item in rank_metadata] == [0, 1]


def test_l3_local_capture_selector_rejects_different_parent_dispatches(tmp_path):
    root = tmp_path / "dfx_outputs"
    rank0 = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    rank1 = _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    _write_dispatch_identity(rank0, run_id=17, task_slot=5, group_index=0, group_size=2)
    _write_dispatch_identity(rank1, run_id=17, task_slot=6, group_index=1, group_size=2)
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    with pytest.raises(ValueError, match="different parent dispatches"):
        sc._generate_l3_trace(args, root)


def test_l3_auto_discovery_rejects_incomplete_parent_group(tmp_path):
    root = tmp_path / "dfx_outputs"
    rank0 = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    _write_dispatch_identity(rank0, run_id=17, task_slot=5, group_index=0, group_size=2)

    with pytest.raises(ValueError, match="incomplete parent dispatch 17:5"):
        sc.discover_l3_conversion_targets(root)


def test_l3_auto_discovery_pairs_two_groups_despite_reordered_d_paths(tmp_path):
    root = tmp_path / "dfx_outputs"
    captures = {
        (0, "d0"): (17, 5, 0),
        (0, "d1"): (17, 6, 0),
        (1, "d0"): (17, 6, 1),
        (1, "d1"): (17, 5, 1),
    }
    for (rank, dispatch), (run_id, task_slot, group_index) in captures.items():
        capture_dir = _write_l3_rank(
            root,
            rank,
            host_shift_ns=rank * 10_000,
            task_id=rank * 10 + int(dispatch.removeprefix("d")),
            dispatch=dispatch,
        )
        _write_dispatch_identity(
            capture_dir,
            run_id=run_id,
            task_slot=task_slot,
            group_index=group_index,
            group_size=2,
        )

    targets = sc.discover_l3_conversion_targets(root)

    assert [(target["dispatch"], target["dispatch_id"]) for target in targets] == [
        (None, "17:5"),
        (None, "17:6"),
    ]
    assert [[path.name for path in target["capture_dirs"]] for target in targets] == [["d0", "d1"], ["d1", "d0"]]


def test_l3_auto_discovery_keeps_paired_groups_when_the_remainder_is_asymmetric(tmp_path, capsys):
    # A group is paired by (run_id, task_slot), so it is unaffected by what the
    # leftover dN sets look like. Refusing the whole root would discard exactly
    # the pairing the parent identity exists to make.
    root = tmp_path / "dfx_outputs"
    for rank, group_index in ((0, 0), (1, 1)):
        capture_dir = _write_l3_rank(root, rank, host_shift_ns=rank * 10_000, task_id=rank, dispatch="d0")
        _write_dispatch_identity(capture_dir, run_id=17, task_slot=5, group_index=group_index, group_size=2)
    # An extra individually submitted capture on rank0 only: no sibling to pair
    # it with, and no identity that would let it pair by anything but its name.
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=99, dispatch="d1")

    targets = sc.discover_l3_conversion_targets(root)

    assert [(target["dispatch"], target["dispatch_id"]) for target in targets] == [(None, "17:5")]
    assert "refusing to pair asymmetric local capture indexes" in capsys.readouterr().err


def test_rank_namespace_does_not_turn_rank_into_a_counter_series():
    trace = {
        "traceEvents": [
            {"ph": "C", "pid": 2, "tid": 1, "args": {"AIC": 3, "AIV": 4}},
            {"ph": "X", "pid": 4, "tid": 2, "args": {"taskId": 9}},
        ]
    }

    sc._namespace_rank_trace(trace, 2, 6_000)

    counter, task = trace["traceEvents"]
    # Rank 2's views land in the third Chip stride: the first is reserved for
    # the Host-domain block, which has to sort below every Chip view.
    assert counter["pid"] == 302
    assert counter["args"] == {"AIC": 3, "AIV": 4}
    assert task["pid"] == 304
    assert task["args"]["rank"] == 2


def test_rank_namespace_rejects_a_view_pid_wider_than_the_stride():
    trace = {"traceEvents": [{"ph": "X", "pid": sc._RANK_PID_STRIDE, "tid": 1, "args": {}}]}

    with pytest.raises(ValueError, match="does not fit the per-Rank stride"):
        sc._namespace_rank_trace(trace, 1, 6_000)


def test_l3_directory_merge_rejects_ranks_from_different_host_clocks(tmp_path, capsys):
    """Two Hosts' windows are not on one axis, and containment cannot make them so.

    What would put them there is the window of the level that dispatched to
    both, which is a level up and not in these artifacts — so this refuses and
    says which input is missing rather than splicing two unrelated clocks.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, clock_domain="boot-a")
    rank1_dir = _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8, clock_domain="boot-b")
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    with pytest.raises(ValueError, match="different Host clocks"):
        sc._generate_l3_trace(args, root)

    # A capture from before the field existed is placed anyway: the merge it is
    # asked for is same-host by construction, and the warning says so.
    rank1_path = rank1_dir / "chip_swimlane_records.json"
    rank1 = json.loads(rank1_path.read_text())
    rank1["metadata"].pop("host_clock_domain_id")
    rank1_path.write_text(json.dumps(rank1))
    sc._generate_l3_trace(args, root)
    assert "predates metadata.host_clock_domain_id" in capsys.readouterr().err


def test_l3_directory_merge_needs_a_host_log_to_place_ranks(tmp_path):
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    for log in root.glob("host.*.log"):
        log.unlink()
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    legacy_dir = root / "rank0" / "d0"
    (legacy_dir / "host.1000.log").write_text("not an alignment archive\n")
    with pytest.raises(ValueError, match="no host_clock_alignment.*log under"):
        sc._generate_l3_trace(args, root)


def test_l3_directory_merge_refuses_to_guess_between_look_alike_ranks(tmp_path):
    """Ranks running the same shape leave nothing to pair them by.

    Neither artifact names the other — the Host log's identity attributes are
    the dispatch's, identical across the group — so when the device windows
    match too, guessing would place a Rank's work in another Rank's window.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    # The same scheduler-phase length as Rank 0, so the Host windows match too
    # and nothing distinguishes the two.
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8, sched_record_ns=50)
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    with pytest.raises(ValueError, match="pair ambiguously"):
        sc._generate_l3_trace(args, root)

    pinned = sc._build_parser().parse_args(
        [str(root), "--dispatch", "d0", "--rank-pid", "0=1000", "--rank-pid", "1=1001"]
    )
    _, rank_metadata = sc._generate_l3_trace(pinned, root)
    assert [item["host_pairing"]["pid"] for item in rank_metadata] == [1_000, 1_001]
    assert [item["host_pairing"]["source"] for item in rank_metadata] == ["pinned", "pinned"]


@pytest.mark.parametrize(
    ("level", "description"),
    [(1, "AICore timing + optional frequency"), (3, "AICore + Scheduler task timing + scheduler phases")],
)
def test_task_statistics_without_scheduler_timestamps_hides_scheduler_metrics(capsys, level, description):
    tasks = [
        {
            "task_id": 1,
            "func_id": 0,
            "core_id": 0,
            "core_type": "aic",
            "start_time_us": 1.0,
            "end_time_us": 6.0,
            "duration_us": 5.0,
            "dispatch_time_us": 0.0,
            "finish_time_us": 0.0,
            "receive_time_us": 0.5,
            "local_setup_us": 0.5,
            "execution_sequence": 1,
        }
    ]

    sc.print_task_statistics(tasks, {"0": "kernel"}, chip_swimlane_level=level)

    output = capsys.readouterr().out
    row = next(line for line in output.splitlines() if line.startswith("0        kernel"))
    total = next(line for line in output.splitlines() if line.startswith("TOTAL"))
    assert f"Source chip_swimlane_level: {level} ({description}; recorded in chip_swimlane_records.json)" in output
    assert row.split() == ["0", "kernel", "1", "5.00", "-", "-", "-", "-", "-", "0.50"]
    assert total.split() == ["TOTAL", "1", "5.00", "-"]
    assert "AICore Observed Span: 5.50 us (from earliest AICore receive to latest AICore end)" in output
    assert "Total Test Time" not in output
    assert "Host-computed" not in output


def test_task_statistics_computes_dispatch_to_kernel_delay_on_host(capsys):
    tasks = [
        {
            "task_id": i,
            "func_id": 0,
            "core_id": 0,
            "core_type": "aic",
            "start_time_us": start,
            "end_time_us": start + 5,
            "duration_us": 5,
            "dispatch_time_us": dispatch,
            "finish_time_us": start + 6,
        }
        for i, (dispatch, start) in enumerate([(1.0, 3.0), (10.0, 13.0)])
    ]
    sc.print_task_statistics(tasks, {"0": "kernel"}, chip_swimlane_level=3)
    assert "Dispatch→kernel start (Host-computed): Total = 5.00 us, Max = 3.00 us" in capsys.readouterr().out


@pytest.mark.parametrize(
    "invalid_timing",
    [
        {"dispatch_time_us": 0.0, "finish_time_us": 0.0},
        {"dispatch_time_us": 0.0, "finish_time_us": -100.0},
        {"dispatch_time_us": -1.0, "finish_time_us": 106.0},
        {"finish_time_us": 106.0},
        {"dispatch_time_us": 0.0},
        {},
    ],
)
@pytest.mark.parametrize("invalid_func_id", [0, 1])
def test_task_statistics_delay_summary_excludes_invalid_scheduler_timing(capsys, invalid_timing, invalid_func_id):
    tasks = [
        {
            "task_id": 0,
            "func_id": 0,
            "start_time_us": 2.0,
            "end_time_us": 7.0,
            "duration_us": 5.0,
            "dispatch_time_us": 0.0,
            "finish_time_us": 8.0,
        },
        {
            "task_id": 1,
            "func_id": invalid_func_id,
            "start_time_us": 100.0,
            "end_time_us": 105.0,
            "duration_us": 5.0,
            **invalid_timing,
        },
    ]

    sc.print_task_statistics(tasks, chip_swimlane_level=3)

    output = capsys.readouterr().out
    assert "Dispatch→kernel start (Host-computed): Total = 2.00 us, Max = 2.00 us" in output
    row = next(line for line in output.splitlines() if line.startswith("0 "))
    assert row.split()[2:] == ["2" if invalid_func_id == 0 else "1", "5.00", "8.00", "62.5%", "2.00", "1.00", "-", "-"]
    assert "Avg Exec = 5.00 us,  Avg Latency (dispatch->finish) = 8.00 us,  Exec/Latency = 62.50%" in output
    if invalid_func_id == 1:
        invalid_row = next(line for line in output.splitlines() if line.startswith("1 "))
        assert invalid_row.split()[2:] == ["1", "5.00", "-", "-", "-", "-", "-", "-"]


def test_load_func_names_auto_discovery_and_explicit_precedence(tmp_path):
    input_path = tmp_path / "chip_swimlane_records.json"
    name_map_path = tmp_path / "name_map_case.json"
    name_map_path.write_text(
        json.dumps(
            {
                "callable_id_to_name": {"0": "kernel"},
                "orchestrator_name": "orchestrator",
            }
        )
    )
    args = sc._build_parser().parse_args([str(input_path)])

    func_names, orchestrator_name = sc._load_func_names(args, input_path)

    assert func_names == {"0": "kernel"}
    assert orchestrator_name == "orchestrator"

    explicit_path = tmp_path / "explicit.json"
    explicit_path.write_text(json.dumps({"callable_id_to_name": {"0": "explicit"}}))
    explicit_args = sc._build_parser().parse_args([str(input_path), "--func-names", str(explicit_path)])
    func_names, _ = sc._load_func_names(explicit_args, input_path)

    assert func_names == {"0": "explicit"}


def test_shared_l2_prefix_requires_explicit_host_graph_and_names(tmp_path, monkeypatch):
    recording = tmp_path / "recording_1"
    execution = recording / "execution_4"
    execution.mkdir(parents=True)
    records = execution / "chip_swimlane_records.json"
    raw = (
        Capture(runtime=HBG_RUNTIME, execution_sequence=4)
        .task(task_id=7, start=100, end=110)
        .task(task_id=8, start=120, end=130)
        .build()
    )
    records.write_text(json.dumps(raw))
    names = tmp_path / "name_map.json"
    names.write_text(json.dumps({"callable_id_to_name": {"0": "selected_kernel"}}))
    graph = tmp_path / "deps.json"
    graph.write_text(
        json.dumps(
            {
                "tasks": [{"task_id": task, "kernel_ids": [-1, 0, -1], "block_num": 1} for task in (7, 8)],
                "edges": [{"pred": 7, "succ": 8}],
            }
        )
    )
    # Replays of the same recording can share its Host companions.
    (recording / "execution_5").mkdir()
    assert sc.capture_dependencies(records) == graph
    assert sc._find_sibling_name_map(records) == names

    # A second Host preparation can replace the prefix files before its first replay.
    other = tmp_path / "recording_2"
    other.mkdir()
    (other / "host_preparation.json").write_text("{}")
    assert sc._find_sibling_name_map(records) is None

    def convert(*options):
        output = tmp_path / "trace.json"
        monkeypatch.setattr(sys, "argv", ["converter", str(records), "-o", str(output), *options])
        assert sc.main() == 0
        return json.loads(output.read_text())["traceEvents"]

    events = convert()
    assert not any(event.get("name") == "dependency" for event in events)
    assert "selected_kernel" not in _worker_slice_names(events, 4)[7]
    events = convert("--deps-json", str(graph), "--func-names", str(names))
    assert any(event.get("name") == "dependency" for event in events)
    assert _worker_slice_names(events, 4)[7] == "t7-selected_kernel"

    local = execution / "deps.json"
    local.write_text(graph.read_text())
    assert sc.capture_dependencies(records) == local


def test_host_orchestrator_phases_without_a_containing_window_stay_composite(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=1_000_000)
            .metadata(
                core_to_thread=[0],
                orchestrator_clock_domain="host_monotonic_ns",
                timeline_relation="host_orchestration_precedes_device",
            )
            .host_orchestrated(origin_ns=1_000)
            .task(task_id=7, reg_task_id=1, start=100, end=110, dispatch=90, finish=120)
            .sched_phase(phase="dispatch", start=80, end=85)
            .host_orch_phase(task_id=7, start_ns=1_000, end_ns=3_000)
            .build()
        )
    )

    capture = json.loads(raw.read_text())
    capture["soc_frequency"] = {"aicore_mhz": [[79, 800], [80, 1650], [81, 1850]]}
    assert sc._decode_perf_data(capture)["soc_frequency"] == [(2.0, 1650), (3.0, 1850)]

    data = sc.read_perf_data(raw)

    assert data["scheduler_task_producer"] == "aicpu"
    assert data["orchestrator_source"] == "host"
    assert data["aicpu_orchestrator_phases"][0][0]["start_time_us"] == 0.0
    assert data["aicpu_orchestrator_phases"][0][0]["end_time_us"] == 2.0
    assert data["scheduler_records"][0][0]["start_time_us"] == 2.0
    assert data["tasks"][0]["dispatch_time_us"] == 12.0
    assert data["timeline_metadata"] == {
        "collection": {"execution_end": {"sequence": 1}},
        "layout": "causal_composite",
        "trace_status": "complete",
        "relation": "host_orchestration_precedes_device",
        "host_capture": {
            "status": "complete",
            "expected_records": 1,
            "recorded_records": 1,
            "dropped_records": 0,
            "error": None,
        },
        "host_records_complete": True,
        "cross_domain_gap_unknown": True,
        "cross_domain_latency_available": False,
        "logical_seam_us": 2.0,
        "source_timeline_origin_ns": 1_000,
        "timeline_origin_ns": 1_000,
    }

    trace_path = tmp_path / "merged_swimlane.json"
    _trace(
        data["tasks"],
        str(trace_path),
        scheduler_phases=data["scheduler_records"],
        orchestrator_phases=data.get("aicpu_orchestrator_phases"),
        orchestrator_source=data["orchestrator_source"],
        timeline_metadata=data["timeline_metadata"],
        core_to_thread=data["core_to_thread"],
    )
    trace = json.loads(trace_path.read_text())
    assert trace["metadata"]["layout"] == "causal_composite"
    assert any(
        event.get("ph") == "M"
        and event.get("name") == "process_name"
        and event.get("args", {}).get("name") == "Host Orchestrator"
        for event in trace["traceEvents"]
    )
    assert not any(
        event.get("cat") == "flow" and event.get("name") == "submit→dispatch" for event in trace["traceEvents"]
    )


def test_single_capture_uses_host_timeline_when_a_containing_window_is_given(tmp_path):
    """One capture placed inside the window the Host log says contained it.

    The `sched` window joins the two artifacts onto one device-phase timeline,
    and the window's spare width becomes the placement's published slack.
    """
    document = (
        Capture(runtime=TMR_RUNTIME, level=4, clock_freq_hz=1_000_000_000)
        .metadata(core_to_thread=[0], host_clock_domain_id="same-boot", host_timeline_origin_ns=1_000)
        .task(task_id=7, reg_task_id=1, start=2_100, end=2_200, dispatch=2_000, finish=2_300)
        .sched_phase(phase="dispatch", start=1_900, end=1_950)
        .aicpu_orch_phase(task_id=7, start=1_800, end=1_850)
        .build()
    )
    raw = tmp_path / "chip_swimlane_records.json"
    placement = _write_capture_with_placement(raw, document)

    data = sc.read_perf_data(raw, placement=placement)

    assert data["orchestrator_source"] == "aicpu"
    # Device cycle 2100 sits 925 ns into the run wall, which is drawn from the
    # window's start at Host ns 1000; the origin is this capture's own 1000.
    assert data["tasks"][0]["start_time_us"] == 0.925
    assert data["timeline_metadata"]["layout"] == "containment_spliced"
    assert data["timeline_metadata"]["host_clock_domain_id"] == "same-boot"
    assert data["timeline_metadata"]["source_timeline_origin_ns"] == 1_000
    assert data["timeline_metadata"]["placement"]["slack_ns"] == 3_000
    assert data["timeline_metadata"]["placement"]["join"]["sources"] == ["sched", "device_wall"]
    # The `sched` window is 50 ns wider than the records inside it, which is
    # exactly how well the two artifacts can be joined.
    assert data["timeline_metadata"]["placement"]["join"]["residual_ns"] == 50


def test_aicore_scheduler_records_keep_common_shape_and_stream_metadata(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=HBG_RUNTIME, level=3, clock_freq_hz=1_000_000_000)
            .task(task_id=7, reg_task_id=7, start=120, end=180, dispatch=115, finish=185, receive_to_start=10)
            .aicpu_lifecycle(
                thread_id=1,
                handshake_start_cycles=90,
                handshake_complete_cycles=91,
                config_start_cycles=92,
                topology_complete_cycles=93,
                context_publish_start_cycles=93,
                context_publish_complete_cycles=94,
                bootstrap_wait_start_cycles=95,
                bootstrap_complete_cycles=96,
                register_release_start_cycles=97,
                register_release_end_cycles=98,
                exit_signal_start_cycles=181,
                exit_signal_end_cycles=182,
                exit_wait_start_cycles=183,
                exit_wait_end_cycles=184,
            )
            # The three ids differ on purpose: the stream's position comes from
            # scheduler_id alone, and the other two must survive untouched.
            .aicore_sched_phase(
                phase="state_probe",
                start=100,
                end=110,
                scheduler_id=2,
                worker_id=6,
                physical_core_id=9,
                task_id=7,
                loop_iter=3,
                metrics={"claim_retries": 2},
            )
            .aicore_sched_phase(
                phase="idle",
                start=111,
                end=119,
                scheduler_id=2,
                worker_id=6,
                physical_core_id=9,
                tasks_processed=0,
                loop_iter=3,
            )
            .build()
        )
    )

    data = sc.read_perf_data(raw)

    assert [task["task_id"] for task in data["tasks"]] == [7]
    assert data["scheduler_task_producer"] == "aicore"
    assert data["tasks"][0]["dispatch_time_us"] == pytest.approx(0.025)
    assert data["tasks"][0]["finish_time_us"] == pytest.approx(0.095)
    assert data["scheduler_streams"][0]["producer"] == "aicore"
    # The stream declares scheduler_id 2, so it occupies slot 2 and the two
    # unreported ids below it stay empty — list position is the scheduler index.
    assert [bool(records) for records in data["scheduler_records"]] == [False, False, True]
    assert data["scheduler_streams"][2]["producer"] == "aicore"
    assert data["scheduler_records"][2][0]["claim_retries"] == 2
    assert data["scheduler_records"][2][1]["task_id"] is None
    assert data["aicpu_lifecycle_records"][0]["register_release_start_time_us"] == pytest.approx(0.007)

    trace_path = tmp_path / "merged_swimlane.json"
    _trace(
        data["tasks"],
        str(trace_path),
        runtime_name=HBG_RUNTIME,
        scheduler_phases=data["scheduler_records"],
        scheduler_streams=data["scheduler_streams"],
        aicpu_lifecycle_records=data["aicpu_lifecycle_records"],
    )
    events = json.loads(trace_path.read_text())["traceEvents"]
    assert any(
        event.get("name") == "process_name" and event.get("args", {}).get("name") == "AICore Scheduler"
        for event in events
    )
    assert any(event.get("cat") == "scheduler" and event.get("name") == "idle" for event in events)
    assert any(
        event.get("name") == "process_name" and event.get("args", {}).get("name") == "AICPU Lifecycle"
        for event in events
    )
    assert any(
        event.get("name") == "thread_name" and event.get("args", {}).get("name") == "AICPU Thread 1" for event in events
    )
    assert any(event.get("cat") == "aicpu_lifecycle" and event.get("name") == "bootstrap_wait" for event in events)


def test_level_two_rejects_missing_scheduler_task_timing(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            # An AICore row with no scheduler row to join it: the omission is
            # what the level check is for.
            Capture(runtime=TMR_RUNTIME, clock_freq_hz=1_000_000_000)
            .aicore_task(task_id=7, reg_task_id=7, start=120, end=180, receive_to_start=10)
            .build()
        )
    )

    with pytest.raises(ValueError, match="level 2 requires Scheduler task timing for every AICore task"):
        sc.read_perf_data(raw)


@pytest.mark.parametrize("producer", ["aicpu", "aicore"])
def test_level_two_accepts_task_timing_from_either_scheduler_producer(tmp_path, producer):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=TMR_RUNTIME, clock_freq_hz=1_000_000_000, scheduler_producer=producer)
            .task(task_id=7, reg_task_id=7, start=120, end=180, dispatch=115, finish=185, receive_to_start=10)
            .build()
        )
    )

    data = sc.read_perf_data(raw)

    assert data["scheduler_task_producer"] == producer
    assert data["tasks"][0]["dispatch_time_us"] == pytest.approx(0.005)
    assert data["tasks"][0]["finish_time_us"] == pytest.approx(0.075)


@pytest.mark.parametrize("producer", ["aicpu", "aicore"])
@pytest.mark.parametrize("level", [2, 3, 4])
def test_aicore_detail_keeps_task_boundaries_and_flows_on_worker_view(tmp_path, producer, level):
    capture = Capture(runtime=HBG_RUNTIME, level=level, clock_freq_hz=1_000_000, scheduler_producer=producer)
    for task_id, offset in [(7, 0), (8, 60)]:
        capture.task(
            task_id=task_id,
            start=40 + offset,
            end=70 + offset,
            dispatch=20 + offset,
            finish=75 + offset,
            receive_to_start=5,
        )
        if level >= 3:
            add_phase = capture.aicore_sched_phase if producer == "aicore" else capture.sched_phase
            add_phase(phase="dispatch", start=18 + offset, end=22 + offset, task_id=task_id)
            add_phase(phase="complete", start=75 + offset, end=78 + offset, task_id=task_id)
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(capture.build()))
    before = raw.read_bytes()
    data = sc.read_perf_data(raw)
    trace = _trace(
        data["tasks"],
        None,
        runtime_name=HBG_RUNTIME,
        scheduler_task_producer=data["scheduler_task_producer"],
        chip_swimlane_level=data["chip_swimlane_level"],
        scheduler_phases=data.get("scheduler_records"),
        scheduler_streams=data.get("scheduler_streams"),
        core_to_thread=[0],
        deps_edges={7: [8]},
    )
    events = trace["traceEvents"]
    hidden = producer == "aicore" and level >= 3
    assert any(e.get("pid") == 3 for e in events) is not hidden
    workers = [e for e in events if e.get("pid") == 4 and e.get("ph") == "X"]
    assert len(workers) == 2
    origin = 18 if level >= 3 else 20
    for event, offset in zip(workers, (0, 60)):
        assert event["ts"] == 35 + offset - origin
        assert event["dur"] == 35
        assert event["args"]["kernel-duration-us"] == 30
        if hidden:
            args = event["args"]
            assert args["dispatch-time-us"] == 20 + offset - origin
            assert args["receive-time-us"] == 35 + offset - origin
            assert args["kernel-start-time-us"] == 40 + offset - origin
            assert args["kernel-end-time-us"] == 70 + offset - origin
            assert args["finish-time-us"] == 75 + offset - origin
            assert args["scheduler-duration-us"] == 55
    flows = [e for e in events if e.get("ph") in ("s", "f")]
    for flow_id in {e["id"] for e in flows}:
        assert sorted(e["ph"] for e in flows if e["id"] == flow_id) == ["f", "s"]
    names = {e["name"] for e in flows}
    assert "dependency" in names
    if level >= 3:
        assert {"dispatch", "complete"} <= names
    assert raw.read_bytes() == before


@pytest.mark.parametrize("dispatch_cycles,finish_cycles", [(125, 185), (115, 175)])
def test_level_two_accepts_cross_producer_clock_skew(tmp_path, dispatch_cycles, finish_cycles):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=TMR_RUNTIME, clock_freq_hz=1_000_000_000)
            .task(
                task_id=7,
                reg_task_id=7,
                start=120,
                end=180,
                dispatch=dispatch_cycles,
                finish=finish_cycles,
                receive_to_start=10,
            )
            .build()
        )
    )

    data = sc.read_perf_data(raw)

    assert data["tasks"][0]["task_id"] == 7


@pytest.mark.parametrize(
    "aicore_timing,scheduler_timing,error",
    [
        ((180, 120, 10), (115, 185), "expected 0 < start_cycles <= end_cycles"),
        ((120, 180, 120), (115, 185), "expected 0 <= receive_to_start_cycles < start_cycles"),
        ((120, 180, 10), (185, 115), "expected 0 < dispatch_cycles <= finish_cycles"),
    ],
)
def test_level_two_rejects_invalid_same_producer_timing(tmp_path, aicore_timing, scheduler_timing, error):
    start_cycles, end_cycles, receive_to_start_cycles = aicore_timing
    dispatch_cycles, finish_cycles = scheduler_timing
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            # Timings the decoder must reject, so they are stated rather than
            # defaulted -- the builder's defaults are all valid.
            Capture(runtime=TMR_RUNTIME, clock_freq_hz=1_000_000_000)
            .task(
                task_id=7,
                reg_task_id=7,
                start=start_cycles,
                end=end_cycles,
                dispatch=dispatch_cycles,
                finish=finish_cycles,
                receive_to_start=receive_to_start_cycles,
            )
            .build()
        )
    )

    with pytest.raises(ValueError, match=error):
        sc.read_perf_data(raw)


def test_level_one_accepts_aicore_only_timing(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=TMR_RUNTIME, level=1, clock_freq_hz=1_000_000_000)
            .aicore_task(task_id=7, reg_task_id=7, start=120, end=180, receive_to_start=10)
            .build()
        )
    )

    data = sc.read_perf_data(raw)

    assert [task["task_id"] for task in data["tasks"]] == [7]
    assert "dispatch_time_us" not in data["tasks"][0]
    assert "finish_time_us" not in data["tasks"][0]
    assert "scheduler_task_producer" not in data


def test_level_one_skips_overhead_counters_without_scheduler_timing(tmp_path):
    trace_path = tmp_path / "merged_swimlane.json"
    _trace(
        [
            # A level-1 task: no scheduler timing, so none of the fields a
            # dispatch would supply.
            {
                "task_id": 7,
                "func_id": -1,
                "core_id": 0,
                "core_type": "aiv",
                "start_time_us": 1.0,
                "end_time_us": 2.0,
                "duration_us": 1.0,
                "receive_time_us": 0.5,
                "local_setup_us": 0.5,
                "execution_sequence": 1,
            }
        ],
        str(trace_path),
        deps_edges={7: [8]},
        emit_overhead=True,
    )

    events = json.loads(trace_path.read_text())["traceEvents"]
    assert not any(event.get("cat") == "overhead" for event in events)


@pytest.mark.parametrize(
    ("scheduler_tasks", "error"),
    [
        ({"producer": "host", "records": []}, "producer"),
        ({"producer": "aicore", "records": [[0, 1, 2]]}, "four-column"),
    ],
)
def test_scheduler_tasks_reject_schema_drift(tmp_path, scheduler_tasks, error):
    raw = tmp_path / "chip_swimlane_records.json"
    document = Capture(runtime=TMR_RUNTIME, clock_freq_hz=1_000_000_000).build()
    # Each case is a section the builder would not write, so it replaces one.
    document["scheduler_tasks"] = scheduler_tasks
    raw.write_text(json.dumps(document))

    with pytest.raises(ValueError, match=error):
        sc.read_perf_data(raw)


def _sched_stream(scheduler_id, *, start_cycles, kind="complete", tasks_processed=1, producer="aicpu"):
    return {
        "platform": "a5",
        "producer": producer,
        "scheduler_id": scheduler_id,
        "worker_id": scheduler_id,
        "core_type": "aicpu",
        "physical_core_id": None,
        "capture": {"committed": 1, "dropped": 0, "truncated": False},
        "records": [
            {
                "start_cycles": start_cycles,
                "end_cycles": start_cycles + 10,
                "loop_iter": 1,
                "kind": kind,
                "tasks_processed": tasks_processed,
                "task_id": None,
            }
        ],
        "metrics": [],
    }


def test_sparse_scheduler_streams_keep_their_own_ids_as_list_positions(tmp_path):
    """A stream that recorded nothing is omitted by the writer; the remaining
    streams must still land at the index their own ``scheduler_id`` names.

    Consumers treat the position in ``scheduler_records`` as the scheduler
    thread index and join it against ``core_to_thread``, whose values are AICPU
    thread indices. Appending the retained streams densely renumbers them, so a
    run where thread 0 stayed idle charges every later thread's work to the
    wrong index.
    """
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            {
                "chip_swimlane_level": 3,
                "metadata": {
                    "runtime": TMR_RUNTIME,
                    "clock_freq_hz": 1_000_000_000,
                    "num_cores": 1,
                    "core_types": ["aiv"],
                },
                "scheduler_records": {
                    # Thread 0 recorded nothing, so the writer skipped it.
                    "streams": [
                        _sched_stream(1, start_cycles=100),
                        _sched_stream(2, start_cycles=200),
                        _sched_stream(3, start_cycles=300),
                    ],
                },
            }
        )
    )

    data = sc.read_perf_data(raw)

    phases = data["scheduler_records"]
    assert len(phases) == 4, f"expected slots 0..3, got {len(phases)}"
    assert phases[0] == [], "the omitted idle thread must stay an empty slot, not be dropped"
    # Record times are rebased on the run origin, so assert the ordering the
    # three cycle stamps imply rather than absolute values.
    starts = [phases[index][0]["start_time_us"] for index in (1, 2, 3)]
    assert starts == sorted(starts) and len(set(starts)) == 3, f"streams landed out of order: {starts}"

    # The parallel metadata list is indexed by the same position, so it has to
    # be padded in lockstep or lane naming drifts against the records.
    streams = data["scheduler_streams"]
    assert len(streams) == len(phases)
    assert [stream.get("scheduler_id") for stream in streams] == [0, 1, 2, 3]


def test_scheduler_records_reject_schema_drift(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            {
                "chip_swimlane_level": 3,
                "metadata": {"runtime": TMR_RUNTIME, "clock_freq_hz": 1_000_000_000},
                "scheduler_records": {
                    "streams": [{"records": [{"kind": "idle"}], "metrics": []}],
                },
            }
        )
    )

    with pytest.raises(ValueError, match="must contain exactly"):
        sc.read_perf_data(raw)


def test_scheduler_metrics_cannot_overwrite_fixed_record_fields(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    document = (
        Capture(runtime=TMR_RUNTIME, level=3, clock_freq_hz=1_000_000_000)
        .sched_phase(phase="dispatch", start=10, end=20, loop_iter=0, tasks_processed=0)
        .build()
    )
    # A legal record with a metric that claims one of its fields -- the builder
    # would only ever write metrics that do not.
    document["scheduler_records"]["streams"][0]["metrics"] = [{"record_index": 0, "start_cycles": 30}]
    raw.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="metric overwrites fixed record fields"):
        sc.read_perf_data(raw)


def test_lifecycle_interval_can_start_at_relative_time_origin(tmp_path):
    trace_path = tmp_path / "merged_swimlane.json"
    _trace(
        [],
        str(trace_path),
        aicpu_lifecycle_records=[
            {
                "aicpu_thread_id": 1,
                "handshake_start_time_us": 0.0,
                "handshake_complete_time_us": 2.0,
            }
        ],
    )

    events = json.loads(trace_path.read_text())["traceEvents"]
    interval = next(event for event in events if event.get("name") == "handshake_partition")
    assert interval["ts"] == 0.0
    assert interval["dur"] == 2.0


def test_lifecycle_register_release_can_be_at_relative_time_origin(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=TMR_RUNTIME, level=1, clock_freq_hz=1_000_000_000)
            .aicore_task(task_id=7, reg_task_id=7, start=120, end=180, receive_to_start=10)
            .aicpu_lifecycle(thread_id=0, register_release_start_cycles=90, register_release_end_cycles=91)
            .build()
        )
    )

    data = sc.read_perf_data(raw)
    assert data["aicpu_lifecycle_records"][0]["register_release_start_time_us"] == 0.0

    trace_path = tmp_path / "merged_swimlane.json"
    _trace(
        data["tasks"],
        str(trace_path),
        aicpu_lifecycle_records=data["aicpu_lifecycle_records"],
    )

    events = json.loads(trace_path.read_text())["traceEvents"]
    register_release = next(event for event in events if event.get("name") == "register_release")
    assert register_release["ts"] == 0.0


def test_lifecycle_omits_missing_register_release(tmp_path):
    trace_path = tmp_path / "merged_swimlane.json"
    _trace(
        [],
        str(trace_path),
        aicpu_lifecycle_records=[{"aicpu_thread_id": 0}],
    )

    events = json.loads(trace_path.read_text())["traceEvents"]
    assert not any(event.get("name") == "register_release" for event in events)


def test_host_capture_is_complete_when_the_pool_holds_more_than_the_submit_projection(tmp_path):
    """A pool record count above the projected one is normal, not incomplete.

    The producer records every timed host operation — bind segments and the
    sub-operations of a submit — while this file carries only the ones that
    submit a task. Completeness therefore compares `expected_records` (the pass's
    task count) against the projection, and `pool_records` is context.
    """
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=1_000_000)
            .metadata(
                core_to_thread=[0],
                orchestrator_clock_domain="host_monotonic_ns",
                timeline_relation="host_orchestration_precedes_device",
            )
            .host_orchestrated(origin_ns=1_000, records=2, pool_records=339)
            .task(task_id=7, reg_task_id=1, start=100, end=110, dispatch=90, finish=120)
            .host_orch_phase(task_id=7, start_ns=1_000, end_ns=3_000)
            .host_orch_phase(task_id=8, start_ns=3_000, end_ns=4_000, submit_idx=1)
            .build()
        )
    )

    data = sc.read_perf_data(raw)

    assert data["timeline_metadata"]["host_records_complete"] is True
    assert data["timeline_metadata"]["host_capture"]["status"] == "complete"
    assert data["timeline_metadata"]["host_capture"]["pool_records"] == 339
    assert "converter_validation_errors" not in data["timeline_metadata"]["host_capture"]


def test_host_and_device_timestamps_share_one_axis_through_containment(tmp_path):
    """A host-orchestrating runtime's two clocks, joined without calibration.

    Host orchestration records are Host ns already; the device records reach the
    same axis through the window that contained them. The seam is bounded rather
    than closed, so the layout publishes `slack_ns` instead of claiming a fit.
    """
    document = (
        Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=1_000_000_000)
        .metadata(
            core_to_thread=[0],
            orchestrator_clock_domain="host_monotonic_ns",
            timeline_relation="host_orchestration_precedes_device",
        )
        .host_orchestrated(origin_ns=1_500)
        .task(task_id=7, reg_task_id=1, start=2_100, end=2_200, dispatch=2_000, finish=2_300)
        .sched_phase(phase="dispatch", start=1_900, end=1_950)
        .host_orch_phase(task_id=7, start_ns=1_500, end_ns=1_800)
        .build()
    )
    raw = tmp_path / "chip_swimlane_records.json"
    placement = _write_capture_with_placement(raw, document)

    data = sc.read_perf_data(raw, placement=placement)

    # Host orchestration is on its own clock and keeps its exact offsets; the
    # device records land just after it, where the window allows them earliest.
    assert data["aicpu_orchestrator_phases"][0][0]["start_time_us"] == 0.0
    assert data["aicpu_orchestrator_phases"][0][0]["end_time_us"] == 0.3
    assert data["tasks"][0]["dispatch_time_us"] == 0.325
    assert data["tasks"][0]["start_time_us"] == 0.425
    assert data["timeline_metadata"]["layout"] == "containment_spliced"
    assert data["timeline_metadata"]["cross_domain_latency_available"] is True
    assert data["timeline_metadata"]["placement"]["slack_ns"] == 3_000
    assert data["timeline_metadata"]["source_timeline_origin_ns"] == 1_500
    assert data["timeline_metadata"]["timeline_origin_ns"] == 1_500


def test_dropped_host_capture_is_visible_and_disables_cross_domain_flows(tmp_path):
    for case_name, host_phases, capture_status, dropped_records, capture_error in (
        (
            "partial",
            [[{"submit_idx": 0, "task_id": 7, "start_host_ns": 1_500, "end_host_ns": 1_800}]],
            "dropped",
            1,
            "record_allocation_failed",
        ),
        ("all_dropped", [], "dropped", 1, "record_allocation_failed"),
        ("silent_missing", [], "complete", 0, None),
    ):
        raw = tmp_path / f"{case_name}.json"
        document = (
            Capture(runtime=HBG_RUNTIME, level=4, clock_freq_hz=1_000_000_000)
            .metadata(
                core_to_thread=[0],
                timeline_relation="host_orchestration_precedes_device",
                host_timestamp_quantization_ns=0,
            )
            .host_orchestrated(
                origin_ns=1_500 if host_phases else 0,
                records=sum(len(records) for records in host_phases),
                status=capture_status,
                expected_records=sum(len(records) for records in host_phases) + 1,
                dropped_records=dropped_records,
                error=capture_error,
            )
            .task(task_id=7, reg_task_id=1, start=2_100, end=2_200, dispatch=2_000, finish=2_300)
            .sched_phase(phase="dispatch", start=1_900, end=1_950)
            .build()
        )
        # The phases are this case's parameter, including the empty list that
        # says records were expected and none survived.
        document["host_orchestrator_phases"] = host_phases
        placement = _write_capture_with_placement(raw, document)

        data = sc.read_perf_data(raw, placement=placement)

        assert data["timeline_metadata"]["layout"] == "containment_spliced"
        assert data["timeline_metadata"]["trace_status"] == "partial"
        assert data["timeline_metadata"]["host_capture"]["status"] == capture_status
        assert data["timeline_metadata"]["host_records_complete"] is False
        assert data["timeline_metadata"]["cross_domain_latency_available"] is False
        assert data["timeline_metadata"].get("host_records_missing", False) is (not host_phases)
        if case_name == "silent_missing":
            assert data["timeline_metadata"]["host_capture"]["converter_validation_errors"] == [
                "expected_record_count_mismatch"
            ]

        trace_path = tmp_path / f"{case_name}_trace.json"
        _trace(
            data["tasks"],
            str(trace_path),
            scheduler_phases=data["scheduler_records"],
            orchestrator_phases=data.get("aicpu_orchestrator_phases"),
            orchestrator_source=data["orchestrator_source"],
            timeline_metadata=data["timeline_metadata"],
            core_to_thread=data["core_to_thread"],
        )
        trace = json.loads(trace_path.read_text())
        assert not any(
            event.get("cat") == "flow" and event.get("name") == "submit→dispatch" for event in trace["traceEvents"]
        )


def test_graph_prepare_phases_create_independent_execution_tracks(tmp_path):
    out = tmp_path / "trace.json"
    outer_a = 3
    outer_b = 7
    task_a0 = _hbg_sub_task(outer_a, 0)
    task_a1 = _hbg_sub_task(outer_a, 1)
    task_b0 = _hbg_sub_task(outer_b, 0)
    scheduler_phases = [
        [
            sched_record(phase="graph_prepare", task_id=outer_a, start=1.0, end=1.4, tasks_processed=1),
            sched_record(phase="graph_prepare", task_id=outer_a, start=1.5, end=1.8, tasks_processed=1),
            sched_record(phase="graph_prepare", task_id=outer_b, start=5.0, end=5.2, tasks_processed=1),
        ]
    ]
    tasks = [
        _task_row(task_a0, 0, dispatch=2.0, start=2.2, end=3.0, receive=2.1),
        _task_row(task_a1, 1, dispatch=3.2, start=3.4, end=4.0, receive=3.3),
        _task_row(task_b0, 0, dispatch=5.3, start=5.5, end=6.0, receive=5.4),
    ]

    _trace(
        tasks,
        str(out),
        scheduler_phases=scheduler_phases,
        core_to_thread=[0, 0],
        runtime_name=HBG_RUNTIME,
    )

    with open(out) as f:
        events = json.load(f)["traceEvents"]
    assert not any(event.get("pid") == 5 for event in events)
    graph_events = [event for event in events if event.get("args", {}).get("stage")]
    prepare = [e for e in graph_events if e["args"].get("stage") == "prepare_context"]
    batches = [e for e in graph_events if e["args"].get("stage") == "prepare_batch"]
    assert len(prepare) == 2
    assert batches == []
    assert {e["tid"] for e in prepare + batches} == {30000}
    assert all(e["pid"] == 2 for e in graph_events)


def test_spmd_pred_routes_dependency_to_earliest_slice(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [
        _task_row(pred_id, core_id, dispatch=10.0 + core_id, start=11.0 + core_id, end=20.0 + core_id)
        for core_id in range(4)
    ]
    tasks.append(_task_row(succ_id, 10))
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 4, succ_id: 1}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 1
    assert _count_dependency_flow_starts(out, pid=3) == 1
    assert not _has_spmd_block_level_track(out)
    flow = _first_worker_dependency_flow(out)
    assert flow[0]["output_task_count"] == 4
    assert flow[0]["input_task_count"] == 1
    assert flow[0]["tid"] == _core_tid(0)
    assert flow[0]["ts"] == tasks[0]["receive_time_us"]
    sched_flow = _first_scheduler_dependency_flow(out)
    assert sched_flow[0]["output_task_count"] == 4
    assert sched_flow[0]["input_task_count"] == 1
    assert sched_flow[0]["ts"] == tasks[0]["dispatch_time_us"]
    assert sched_flow[1]["ts"] == tasks[4]["dispatch_time_us"]


@pytest.mark.parametrize("runtime", [HBG_RUNTIME, TMR_RUNTIME])
@pytest.mark.parametrize("level", [1, 2, 4])
def test_perf_data_preserves_each_block_dispatch_identity(tmp_path, runtime, level):
    capture = Capture(runtime=runtime, level=level, execution_sequence=9)
    for index, dispatch_id in enumerate((0, (1 << 32) - 1)):
        arguments = {
            "task_id": 7,
            "core_id": 0,
            "reg_task_id": dispatch_id,
            "start": 100 + index * 100,
            "end": 150 + index * 100,
        }
        if level == 1:
            capture.aicore_task(**arguments)
        else:
            capture.task(**arguments)
    raw = tmp_path / "capture.json"
    raw.write_text(json.dumps(capture.build()))

    tasks = sc.read_perf_data(raw)["tasks"]

    assert [task["reg_task_id"] for task in tasks] == [0, (1 << 32) - 1]
    assert [task["task_id"] for task in tasks] == [7, 7]
    assert [task["execution_sequence"] for task in tasks] == [9, 9]
    assert len({sc._execution_key(task) for task in tasks}) == 2


@pytest.mark.parametrize("runtime", [HBG_RUNTIME, TMR_RUNTIME])
@pytest.mark.parametrize("level", [1, 4])
@pytest.mark.parametrize("reverse_blocks", [False, True])
def test_multiblock_same_core_flows_bind_to_each_worker_execution(tmp_path, runtime, level, reverse_blocks):
    capture = Capture(runtime=runtime, level=level, clock_freq_hz=1_000_000, execution_sequence=11)
    for task_id, shift in ((7, 0), (8, 200)):
        blocks = [(0, 90, 100, 140, 160), (1, 130, 170, 180, 190)]
        for block, dispatch, start, end, finish in reversed(blocks) if reverse_blocks else blocks:
            arguments = {
                "task_id": task_id,
                "reg_task_id": task_id * 2 + block,
                "start": start + shift,
                "end": end + shift,
                "receive_to_start": 5,
            }
            if level == 1:
                capture.aicore_task(**arguments)
            else:
                capture.task(**arguments, dispatch=dispatch + shift, finish=finish + shift)
    raw = tmp_path / "capture.json"
    raw.write_text(json.dumps(capture.build()))
    data = sc.read_perf_data(raw)
    out = tmp_path / "trace.json"
    _trace(
        data["tasks"],
        str(out),
        deps_edges={7: [8]},
        deps_block_map={7: 2, 8: 2},
        runtime_name=runtime,
    )
    events = json.loads(out.read_text())["traceEvents"]

    for pid in (4,) if level == 1 else (3, 4):
        flows = [event for event in events if event.get("name") == "dependency" and event.get("pid") == pid]
        assert len(flows) == (4 if pid == 4 else 2)
        for task_id, phase in ((7, "s"), (8, "f")):
            bars = [
                event
                for event in events
                if event.get("ph") == "X" and event.get("pid") == pid and event.get("args", {}).get("taskId") == task_id
            ]
            assert len(bars) == 2
            if pid == 3:
                assert len({event["tid"] for event in bars}) == 2, "overlapping dispatches need separate lanes"
            anchors = bars if pid == 4 and phase == "f" else [min(bars, key=lambda event: event["ts"])]
            assert {(e["bind_id"], e["tid"], e["ts"]) for e in flows if e["ph"] == phase} == {
                (e["id"], e["tid"], e["ts"]) for e in anchors
            }


def test_multiblock_same_core_complete_flow_binds_to_matching_execution(tmp_path):
    raw = tmp_path / "capture.json"
    raw.write_text(
        json.dumps(
            Capture(runtime=TMR_RUNTIME, level=4, clock_freq_hz=1_000_000)
            .metadata(core_to_thread=[0])
            .task(task_id=7, reg_task_id=0, start=100, end=140, dispatch=90, finish=160)
            .task(task_id=7, reg_task_id=1, start=170, end=180, dispatch=130, finish=190)
            .sched_phase(phase="complete", start=185, end=195)
            .build()
        )
    )
    data = sc.read_perf_data(raw)
    out = tmp_path / "trace.json"
    _trace(
        data["tasks"],
        str(out),
        scheduler_phases=data["scheduler_records"],
        core_to_thread=data["core_to_thread"],
        deps_block_map={7: 2},
        runtime_name=TMR_RUNTIME,
    )
    events = json.loads(out.read_text())["traceEvents"]
    for pid in (3, 4):
        bars = [event for event in events if event.get("ph") == "X" and event.get("pid") == pid]
        anchor = min(bars, key=lambda event: event["ts"])
        starts = [
            event
            for event in events
            if event.get("name") == "complete" and event.get("ph") == "s" and event.get("pid") == pid
        ]
        assert len(starts) == 1
        assert starts[0]["bind_id"] == anchor["id"]
        assert starts[0]["tid"] == anchor["tid"]


def test_spmd_succ_routes_dependency_to_each_worker_slice(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [
        _task_row(pred_id, 0, dispatch=0.0, start=-0.5, end=-0.1, receive=-0.6),
        _task_row(succ_id, 26, func_id=1, dispatch=0.2, start=1.44, end=3.02, receive=0.0),
        _task_row(succ_id, 33, func_id=1, dispatch=0.1, start=1.14, end=2.92, receive=0.06),
    ]
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 1, succ_id: 2}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 2
    assert _count_dependency_flow_starts(out, pid=3) == 1
    assert _worker_flow_finish_tids(out) == {_core_tid(26), _core_tid(33)}
    worker_flow = _first_worker_dependency_flow(out)
    scheduler_flow = _first_scheduler_dependency_flow(out)
    assert worker_flow[0]["output_task_count"] == 1
    assert worker_flow[0]["input_task_count"] == 2
    assert worker_flow[1]["tid"] == _core_tid(26)
    assert worker_flow[1]["ts"] == 0.0
    assert scheduler_flow[1]["tid"] == _aicpu_tid(33)
    assert scheduler_flow[1]["ts"] == 0.1


def test_hb_violation_flows_render_between_bar_starts(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [
        _task_row(pred_id, 0, dispatch=10.0, start=11.0, end=20.0, receive=10.5),
        _task_row(succ_id, 1, dispatch=15.0, start=22.0, end=30.0, receive=19.0),
    ]

    out = _generate_trace(tasks, {pred_id: [succ_id]}, {pred_id: 1, succ_id: 1}, tmp_path)

    worker_flow = _first_worker_dependency_flow(out)
    assert [event["name"] for event in worker_flow] == ["hb_violation", "hb_violation"]
    assert [event["ts"] for event in worker_flow] == [10.5, 19.0]

    scheduler_flow = _first_scheduler_dependency_flow(out)
    assert [event["name"] for event in scheduler_flow] == ["hb_violation", "hb_violation"]
    assert [event["ts"] for event in scheduler_flow] == [10.0, 15.0]


def test_spmd_to_spmd_one_producer_anchor_feeds_all_worker_slices(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [_task_row(pred_id, core_id, dispatch=10.0 + core_id) for core_id in range(4)]
    tasks.extend(_task_row(succ_id, core_id, dispatch=30.0 + core_id) for core_id in range(4))
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 4, succ_id: 4}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4, tid=_core_tid(0)) == 4
    assert _count_dependency_flow_starts(out, pid=4) == 4
    assert _count_dependency_flow_starts(out, pid=3) == 1
    assert not _has_spmd_block_level_track(out)
    flow = _first_worker_dependency_flow(out)
    assert flow[0]["output_task_count"] == 4
    assert flow[0]["input_task_count"] == 4


def test_spmd_mix_to_mix_uses_anchor_cartesian_product(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [
        _task_row(pred_id, 0, "aic", func_id=1, dispatch=10.0, start=11.0, end=20.0),
        _task_row(pred_id, 1, "aiv", func_id=2, dispatch=10.1, start=11.1, end=20.1),
        _task_row(pred_id, 3, "aiv", func_id=2, dispatch=10.3, start=11.3, end=20.3),
        _task_row(succ_id, 4, "aic", func_id=1, dispatch=30.0, start=31.0, end=40.0, receive=30.5),
        _task_row(succ_id, 5, "aiv", func_id=2, dispatch=30.1, start=31.1, end=40.1, receive=30.6),
        _task_row(succ_id, 7, "aiv", func_id=2, dispatch=30.3, start=31.3, end=40.3, receive=30.8),
    ]
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 3, succ_id: 3}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 6
    finish_tids = _worker_flow_finish_tids(out)
    assert finish_tids == {_core_tid(4), _core_tid(5), _core_tid(7)}


def test_spmd_aiv_only_pred_connects_to_all_mix_spmd_succ_slices(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [
        _task_row(pred_id, 24, "aiv", dispatch=10.0, start=11.0, end=20.0),
        _task_row(pred_id, 30, "aiv", dispatch=10.3, start=11.3, end=20.3),
        _task_row(succ_id, 0, "aic", func_id=1, dispatch=30.0, start=31.0, end=40.0, receive=30.5),
        _task_row(succ_id, 24, "aiv", func_id=2, dispatch=30.1, start=31.1, end=40.1, receive=30.6),
        _task_row(succ_id, 27, "aiv", func_id=2, dispatch=30.3, start=31.3, end=40.3, receive=30.8),
    ]
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 16, succ_id: 24}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 3
    assert _worker_flow_finish_tids(out) == {_core_tid(0), _core_tid(24), _core_tid(27)}


def test_mix_keeps_worker_view_dependency_flows(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [
        _task_row(pred_id, 0, "aic", dispatch=10.0, start=11.0, end=20.0, receive=10.5),
        _task_row(pred_id, 1, "aiv", dispatch=10.1, start=11.1, end=20.1, receive=10.6),
        _task_row(pred_id, 2, "aiv", dispatch=10.2, start=11.2, end=20.2, receive=10.7),
        _task_row(succ_id, 3, "aic", dispatch=30.0, start=31.0, end=40.0, receive=30.5),
        _task_row(succ_id, 4, "aiv", dispatch=30.1, start=31.1, end=40.1, receive=30.6),
        _task_row(succ_id, 5, "aiv", dispatch=30.2, start=31.2, end=40.2, receive=30.7),
    ]
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 1, succ_id: 1}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 9
    assert not _has_spmd_block_level_track(out)
    with open(out) as f:
        mix_flows = [
            e
            for e in json.load(f)["traceEvents"]
            if e.get("cat") == "flow"
            and e.get("name") in ("dependency", "hb_violation")
            and e.get("ph") == "s"
            and e.get("pid") == 4
        ]
    assert all(e["output_task_count"] == 1 and e["input_task_count"] == 1 for e in mix_flows)


def test_spmd_fallback_without_block_map(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [_task_row(pred_id, core_id, dispatch=10.0 + core_id) for core_id in range(3)]
    tasks.append(_task_row(succ_id, 10))
    deps_edges = {pred_id: [succ_id]}

    out = _generate_trace(tasks, deps_edges, None, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 1
    flow = _first_worker_dependency_flow(out)
    assert flow[0]["tid"] == _core_tid(0)


def test_worker_flow_anchor_rows_picks_earliest_visible_slice_per_func_id():
    task_map = {
        1: [
            _task_row(1, 5, "aiv", func_id=2, start=12.0, receive=10.0),
            _task_row(1, 0, "aiv", func_id=2, start=11.0, receive=10.0),
            _task_row(1, 2, "aic", func_id=1, start=13.0, receive=12.0),
            _task_row(1, 7, "aic", func_id=1, start=12.0, receive=11.0),
        ]
    }
    rows = sc._worker_flow_anchor_rows(1, task_map, {1})
    assert len(rows) == 2
    by_func = {r["func_id"]: r["core_id"] for r in rows}
    assert by_func == {1: 7, 2: 0}


def test_identify_spmd_task_ids_respects_authoritative_block_num_one():
    task_map = {
        1: [_task_row(1, 0), _task_row(1, 1), _task_row(1, 2)],
        2: [_task_row(2, 0), _task_row(2, 1)],
    }
    deps_block_map = {1: 1, 2: 4}
    # Multiplicity is observed per run, so the helper takes run -> task_id -> rows.
    # These rows are one capture with no identity, which is its own run domain.
    spmd_ids = sc._identify_spmd_task_ids({None: task_map}, deps_block_map)
    assert spmd_ids == {2}


@pytest.mark.parametrize("recorded_window", [False, True])
@pytest.mark.parametrize("capture_platform,clusters,vectors", [("a6", 54, 1), (None, 32, 2)])
def test_calendar_worker_lanes(recorded_window, capture_platform, clusters, vectors):
    capture = Capture(
        runtime=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        level=2,
        scheduler_producer="aicore",
        core_types=["aic"] * clusters + ["aiv"] * (vectors * clusters),
    )
    if capture_platform:
        capture.metadata(platform=capture_platform)
    if recorded_window:
        capture.metadata(collection={"recorded_window": True})
    last_vector = clusters + vectors * clusters - 1
    for worker in (0, clusters - 1, clusters, last_vector):
        capture.task(task_id=worker, core_id=worker, start=10, end=20)
    tasks = sc._decode_perf_data(capture.build())["tasks"]
    if recorded_window:
        lanes = {t["lane"]: t["worker_lane"][0] for t in tasks if t["population"] == "aicore_tasks"}
        assert lanes[last_vector] == f"Cluster {clusters - 1:02d} · V{vectors - 1}"
        assert lanes[clusters - 1] == f"Cluster {clusters - 1:02d} · C"
    else:
        lanes = {t["core_id"]: (t["cluster_index"], t["cluster_lane"]) for t in tasks}
        assert lanes == {
            0: (0, 0),
            clusters - 1: (clusters - 1, 0),
            clusters: (0, 1),
            last_vector: (clusters - 1, vectors),
        }


def test_calendar_l2_worker_labels_put_task_id_first():
    tasks = [_task_row(2, 1), _task_row(7, 0, "aic", func_id=1), _task_row(7, 2, func_id=2)]
    # MIX Graph members have a captured block count but no entry in deps.json.
    member = _hbg_sub_task(8, 0)
    for block in range(2):
        fields = {"parent_task_id": 8, "block_num": 2, "block_idx": block}
        tasks.append(_task_row(member, 3 + block, "aic", func_id=3) | fields)
        tasks.append(_task_row(member, 5 + block, "aiv", func_id=4) | fields)
    trace = _trace(
        tasks,
        None,
        runtime_name=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        chip_swimlane_level=2,
        func_id_to_name={"0": "add", "1": "proj_aic", "2": "proj_aiv", "3": "proj_aic__3", "4": "lookup_aiv__3"},
        deps_block_map={2: 1, 7: 2},
        graph_instances=[{"shell": 8, "definition": "body/1", "execution_sequence": 1}],
    )
    workers = [e for e in trace["traceEvents"] if e["pid"] == 4 and e["ph"] == "X"]
    graph_label = "G0#0/t0 · lookup_aiv__3_spmd / proj_aic__3_spmd"
    assert sorted(event["name"] for event in workers) == [graph_label] * 4 + ["t2-add", "t7-proj_spmd", "t7-proj_spmd"]


def test_spmd_task_display_name_suffix():
    names = {"16": "fa_fused_aic", "17": "fa_fused_aiv", "18": "fa_fused_aic_spmd", "19": "fa_fused_aiv_spmd"}
    assert {sc._task_display_name(func_id, names, "r2t18", spmd=True) for func_id in range(16, 20)} == {
        "fa_fused_spmd(r2t18)"
    }
    assert sc._task_display_name(16, names, "r2t18") == "fa_fused_aic(r2t18)"
    assert sc._task_display_name(18, names, "r2t18") == sc._task_display_name(19, names, "r2t18")
    assert sc._task_display_name(-1, {}, "r2t18", spmd=True) == "task_spmd(r2t18)"
    assert sc._task_display_name(0, {"0": "spmd_write_aiv"}, "t0", spmd=True) == "spmd_write_aiv(t0)"
    assert sc._task_display_name(0, {"0": "SPMDKernel"}, "t0", spmd=True) == "SPMDKernel(t0)"


def test_spmd_cross_type_dependency_reaches_each_worker_slice(tmp_path):
    pred_id = 100
    succ_id = 200
    tasks = [_task_row(pred_id, core_id, "aic", dispatch=10.0 + core_id) for core_id in range(1, 9, 3)]
    tasks.extend(_task_row(succ_id, core_id, "aiv", dispatch=30.0 + core_id) for core_id in range(24, 40, 2))
    deps_edges = {pred_id: [succ_id]}
    deps_block_map = {pred_id: 8, succ_id: 16}

    out = _generate_trace(tasks, deps_edges, deps_block_map, tmp_path)
    assert _count_dependency_flow_starts(out, pid=4) == 8
    assert _worker_flow_finish_tids(out) == {_core_tid(core) for core in range(24, 40, 2)}


def _complete_flows(trace_path):
    with open(trace_path) as f:
        events = json.load(f)["traceEvents"]
    return [e for e in events if e.get("cat") == "flow" and e.get("name") == "complete"]


def _aicpu_tid(core_id):
    # Non-overlapping single-task-per-core cases keep the base Scheduler View lane.
    return 10000 + core_id * 10


def test_complete_flow_uses_independent_view_anchors(tmp_path):
    task_id = 100
    tasks = [
        _task_row(task_id, 26, dispatch=0.2, start=1.44, end=3.02, receive=0.0),
        _task_row(task_id, 33, dispatch=0.1, start=1.14, end=2.92, receive=0.06),
    ]
    deps_edges = {}
    deps_block_map = {task_id: 2}
    scheduler_phases = [[sched_record(phase="complete", start=3.5, end=4.5)]]
    core_to_thread = [0] * 34

    out = tmp_path / "trace.json"
    _trace(
        tasks,
        str(out),
        deps_edges=deps_edges,
        deps_block_map=deps_block_map,
        scheduler_phases=scheduler_phases,
        core_to_thread=core_to_thread,
    )

    flows = _complete_flows(out)
    starts_p4 = [e for e in flows if e.get("ph") == "s" and e.get("pid") == 4]
    starts_p3 = [e for e in flows if e.get("ph") == "s" and e.get("pid") == 3]
    assert len(starts_p4) == 1
    assert len(starts_p3) == 1

    p4 = starts_p4[0]
    p3 = starts_p3[0]
    assert p4["tid"] == _core_tid(26)
    assert p4["ts"] == tasks[0]["end_time_us"] - 0.01
    assert p3["tid"] == _aicpu_tid(33)
    assert p3["ts"] == tasks[1]["finish_time_us"] - 0.01

    finishes = [e for e in flows if e.get("ph") == "f"]
    assert len(finishes) == 2
    assert len({(e["pid"], e["tid"], e["ts"]) for e in finishes}) == 1


def test_complete_phase_preserves_runtime_fin_count(tmp_path):
    task_id = 101
    tasks = [
        _task_row(task_id, 0, start=1.0, end=2.0),
        _task_row(task_id, 1, start=1.5, end=2.5),
    ]
    scheduler_phases = [
        [
            # A5/a2a3 runtime count: two AICore FINs, one of which may be a
            # non-final SPMD sub-block retire.
            sched_record(phase="complete", start=2.5, end=3.5, tasks_processed=2)
        ]
    ]

    out = tmp_path / "trace.json"
    _trace(
        tasks,
        str(out),
        scheduler_phases=scheduler_phases,
        core_to_thread=[0, 0],
        deps_edges={},
        deps_block_map={task_id: 2},
    )

    with out.open() as f:
        events = json.load(f)["traceEvents"]
    complete = next(e for e in events if e.get("cat") == "scheduler" and e.get("name") == "complete(2)")
    assert complete["args"]["finishes_processed"] == 2
    assert complete["args"]["finish_rows_attributed"] == 2


def test_hbg_resolution_thread_uses_one_lane_and_exports_queue_depths(tmp_path):
    out = tmp_path / "trace.json"
    scheduler_phases = [
        [],
        [
            sched_record(
                phase="resolve_standalone",
                start=1.0,
                end=2.0,
                tasks_processed=1,
                shared_at_start=[1, 2, 3],
                shared_at_end=[4, 5, 6],
            ),
            sched_record(phase="async_poll", start=2.0, end=3.0, shared_at_start=[4, 5, 6], shared_at_end=[7, 8, 9]),
            sched_record(phase="dummy", start=3.0, end=4.0, shared_at_start=[7, 8, 9], shared_at_end=[10, 11, 12]),
        ],
    ]

    _trace([], str(out), scheduler_phases=scheduler_phases, core_to_thread=[0], runtime_name=HBG_RUNTIME)

    events = json.loads(out.read_text())["traceEvents"]
    p_phases = [event for event in events if event.get("cat") == "scheduler" and event.get("tid") // 10 == 3001]
    assert [(event["name"], event["tid"]) for event in p_phases] == [
        ("resolve(1)", 30010),
        ("async_poll(0)", 30010),
        ("dummy(0)", 30010),
    ]
    queue_samples = [event for event in events if event.get("name") == "shared_ready_queue"]
    assert [(event["ts"], event["args"]) for event in queue_samples] == [
        (2.0, {"AIC": 4, "AIV": 5, "MIX": 6}),
        (3.0, {"AIC": 7, "AIV": 8, "MIX": 9}),
        (4.0, {"AIC": 10, "AIV": 11, "MIX": 12}),
    ]


def test_tmr_nested_resolve_stays_on_scheduler_sublane(tmp_path):
    out = tmp_path / "trace.json"
    scheduler_phases = [
        [
            sched_record(phase="complete", start=1.0, end=4.0),
            sched_record(phase="resolve", start=2.0, end=3.0),
        ]
    ]

    _trace([], str(out), scheduler_phases=scheduler_phases, core_to_thread=[0], runtime_name=TMR_RUNTIME)

    events = json.loads(out.read_text())["traceEvents"]
    complete = next(event for event in events if event.get("name") == "complete(0)")
    resolve = next(event for event in events if event.get("name") == "resolve(0)")
    assert complete["tid"] == 30000
    assert resolve["tid"] == 30001


def test_aicore_scheduler_uses_one_lane_and_display_names(tmp_path):
    out = tmp_path / "trace.json"
    scheduler_phases = [
        [
            sched_record(phase="complete", start=1.0, end=2.0, tasks_processed=1, task_id=23),
            sched_record(phase="complete", start=2.0, end=3.0, tasks_processed=1, task_id=23),
            sched_record(phase="state_probe", start=4.0, end=5.0, tasks_processed=1, task_id=5),
            sched_record(phase="dispatch", start=5.0, end=6.0, tasks_processed=1, task_id=5),
            sched_record(phase="dispatch", start=6.0, end=7.0, tasks_processed=1, task_id=7),
            sched_record(phase="state_probe", start=7.0, end=8.0, tasks_processed=1, task_id=9),
        ]
    ]
    scheduler_streams = [
        {
            "producer": "aicore",
            "scheduler_id": 3,
            "worker_id": 34,
            "core_type": "aiv",
            "physical_core_id": 26,
        }
    ]

    _trace(
        [],
        str(out),
        scheduler_phases=scheduler_phases,
        scheduler_streams=scheduler_streams,
        core_to_thread=[0],
        runtime_name=HBG_RUNTIME,
    )

    events = json.loads(out.read_text())["traceEvents"]
    scheduler_metadata = [
        event
        for event in events
        if event.get("ph") == "M"
        and event.get("pid") == 2
        and event.get("name") == "thread_name"
        and event.get("tid") != 3999
    ]
    assert [(event["tid"], event["args"]["name"]) for event in scheduler_metadata] == [(30000, "Scheduler_34")]
    phases = [event for event in events if event.get("cat") == "scheduler"]
    assert {event["tid"] for event in phases} == {30000}
    assert [event["name"] for event in phases] == [
        "Completion(t23)",
        "Completion(t23)",
        "StateProbe(t5)",
        "Dispatch(t5)",
        "Dispatch(t7)",
        "StateProbe(t9)",
    ]
    assert [event["args"]["task_id"] for event in phases] == [23, 23, 5, 5, 7, 9]


def test_complete_flow_worker_view_only_without_scheduler_phases(tmp_path):
    # Without scheduler_phases the complete-flow block is skipped entirely:
    # neither view gets a complete arrow (regression guard on the gate).
    task_id = 100
    tasks = [_task_row(task_id, 0)]

    out = _generate_trace(tasks, {}, {task_id: 1}, tmp_path)
    assert _complete_flows(out) == []


def test_aicpu_worker_lanes_and_full_dummy_ids_follow_runtime_threads(tmp_path):
    out = tmp_path / "trace.json"
    dummy_r1t1 = _tmr(1, 1)
    dummy_r2t1 = _tmr(2, 1)
    alloc_r3t1 = _tmr(3, 1)
    scheduler_phases = [
        [],
        [sched_record(phase="dummy_task", task_id=dummy_r1t1, start=1.0, end=1.0)],
        [sched_record(phase="dummy_task", task_id=dummy_r2t1, start=2.0, end=2.0)],
        [],
    ]
    orchestrator_phases = [[sched_record(phase="orch_submit", task_id=alloc_r3t1, start=3.0, end=4.0)]]

    _trace(
        [],
        str(out),
        scheduler_phases=scheduler_phases,
        orchestrator_phases=orchestrator_phases,
        core_to_thread=[0, 1, 2],
        deps_edges={dummy_r1t1: [dummy_r2t1]},
        deps_kernel_map={dummy_r1t1: [-1, -1, -1], dummy_r2t1: [-1, -1, -1]},
        runtime_name=TMR_RUNTIME,
    )

    with open(out) as f:
        events = json.load(f)["traceEvents"]
    aicpu_lanes = {
        event["tid"]: event["args"]["name"]
        for event in events
        if event.get("ph") == "M"
        and event.get("pid") == 4
        and event.get("args", {}).get("name", "").startswith("AICPU_")
    }
    assert aicpu_lanes == {
        19001: "AICPU_1",
        19002: "AICPU_2",
        19003: "AICPU_3",
    }
    assert next(event for event in events if event.get("name") == "dummy(r1t1)")["tid"] == 19001
    assert next(event for event in events if event.get("name") == "dummy(r2t1)")["tid"] == 19002
    assert next(event for event in events if event.get("name") == "alloc(r3t1)")["tid"] == 19003

    flow = _first_worker_dependency_flow(out)
    assert [(event["ph"], event["tid"]) for event in flow] == [("s", 19001), ("f", 19002)]


def test_host_submissions_do_not_create_device_workers_or_shift_the_device_origin():
    trace = _trace(
        [_task_row(7, 0, start=105, end=115, dispatch=104, receive=105)],
        None,
        scheduler_phases=[
            [sched_record(phase="dispatch", start=100, end=104)],
            [],
            [],
            [],
            [sched_record(phase="graph_localize", task_id=24, start=101, end=103, tasks_processed=1)],
        ],
        orchestrator_phases=[[sched_record(phase="orch_submit", task_id=0, start=0, end=1)]],
        orchestrator_source="host",
        core_to_thread=[0],
        runtime_name=HBG_RUNTIME,
    )
    host, chip = split_trace_views(trace)
    assert not any(e.get("args", {}).get("phase") == "alloc" for e in chip["traceEvents"])
    assert not any(
        e.get("pid") == 4 and e.get("name") == "thread_name" for e in chip["traceEvents"] if e.get("tid", 0) >= 19000
    )
    assert min(e["ts"] for e in chip["traceEvents"] if "ts" in e) == 0
    kernel = next(e for e in chip["traceEvents"] if e.get("cat") == "event" and e.get("ph") == "X")
    assert (kernel["ts"], kernel["dur"]) == (5, 10)
    assert chip["metadata"]["split_view"]["source_time_offset_us"] == 100
    assert any(e.get("ph") == "X" and e["ts"] == 0 for e in host["traceEvents"])


def test_deps_dummy_without_runtime_record_is_not_rendered_as_alloc(tmp_path, capsys):
    out = tmp_path / "trace.json"
    dummy_task_id = _tmr(1, 1)

    _trace(
        [],
        str(out),
        scheduler_phases=[[]],
        orchestrator_phases=[[sched_record(phase="orch_submit", task_id=dummy_task_id, start=2.0, end=3.0)]],
        deps_kernel_map={dummy_task_id: [-1, -1, -1]},
        runtime_name=TMR_RUNTIME,
    )

    with open(out) as f:
        events = json.load(f)["traceEvents"]
    assert not any(event.get("name") == "alloc(r1t1)" for event in events)
    assert "dummy(r1t1) has no dummy_task scheduler record" in capsys.readouterr().err


def test_predicated_skip_uses_aicpu_worker_lane_and_dependency_anchor(tmp_path):
    out = tmp_path / "trace.json"
    skipped_task_id = _tmr(1, 2)
    consumer_task_id = _tmr(1, 3)
    scheduler_phases = [[sched_record(phase="predicated_skip", task_id=skipped_task_id, start=2.0, end=2.0)]]
    orchestrator_phases = [[sched_record(phase="orch_submit", task_id=skipped_task_id, start=1.0, end=1.5)]]

    _trace(
        [_task_row(consumer_task_id, 0, dispatch=3.0, start=4.0, end=5.0, receive=3.5)],
        str(out),
        func_id_to_name={"21": "exp_gate_mm"},
        scheduler_phases=scheduler_phases,
        orchestrator_phases=orchestrator_phases,
        core_to_thread=[0],
        deps_edges={skipped_task_id: [consumer_task_id]},
        deps_kernel_map={skipped_task_id: [21, -1, -1]},
        deps_block_map={skipped_task_id: 2, consumer_task_id: 1},
        runtime_name=TMR_RUNTIME,
    )

    with open(out) as f:
        events = json.load(f)["traceEvents"]
    marker = next(event for event in events if event.get("name") == "exp_gate_mm_spmd(r1t2)")
    assert marker["pid"] == 4
    assert marker["tid"] == 19000
    assert marker["dur"] == 0.02
    assert marker["args"] == {
        "loop_iter": 0,
        "task_id": skipped_task_id,
        "event-hint": "exp_gate_mm_spmd(r1t2)",
        "predicated_pass": False,
        "execution_sequence": 1,
    }
    assert "cname" not in marker
    assert not any(event.get("name") == "alloc(r1t2)" for event in events)

    flow = _first_worker_dependency_flow(out)
    assert [(event["ph"], event["tid"]) for event in flow] == [("s", 19000), ("f", _core_tid(0))]


def test_predicated_skip_without_deps_is_not_rendered_as_alloc(tmp_path):
    out = tmp_path / "trace.json"
    skipped_task_id = _tmr(1, 2)

    _trace(
        [],
        str(out),
        scheduler_phases=[[sched_record(phase="predicated_skip", task_id=skipped_task_id, start=2.0, end=2.0)]],
        orchestrator_phases=[[sched_record(phase="orch_submit", task_id=skipped_task_id, start=1.0, end=1.5)]],
        core_to_thread=[0],
        runtime_name=TMR_RUNTIME,
    )

    with open(out) as f:
        events = json.load(f)["traceEvents"]
    marker = next(event for event in events if event.get("name") == "task(r1t2)")
    assert marker["pid"] == 4
    assert marker["tid"] == 19000
    assert marker["args"] == {
        "loop_iter": 0,
        "task_id": skipped_task_id,
        "event-hint": "task(r1t2)",
        "predicated_pass": False,
        "execution_sequence": 1,
    }
    assert not any(event.get("name") == "alloc(r1t2)" for event in events)


def _append_l3_invocations(root, rank, *, host_shift_ns, count, captured_index, sched_window_ns):
    """Rewrite one Rank's Host log as a process that ran `count` times.

    A Host log covers the whole run, not the one invocation a capture holds, so
    this is the ordinary shape rather than an edge case. Every invocation gets
    the same window and the same `sched` phase — a repeated call of one
    callable — and is told apart only by the dispatch its root `chip.run` span
    names, which `next_dispatch_id_` increments once per worker per dispatch.

    ``captured_index`` keeps its invocation on the window `_write_l3_rank` gave
    the capture, so the decoys sit a millisecond either side of it.
    """
    pid = 1000 + rank
    lines = []
    for index in range(count):
        inv = index + 1
        start_ns = host_shift_ns + 1_000 + (index - captured_index) * 1_000_000
        prefix = f"[mono_ns={start_ns}][T0x1][TIMING] emit_host_span: "
        head = f"[STRACE] v=1 pid={pid} tid={pid} inv={inv} hid=abc"
        lines += [
            f"{prefix}{head} depth=0 name=chip.run ts={start_ns - 500} dur=9000 "
            f"run_id=17 dispatch_id={inv} slot_id=0 generation=1 ctx=0x42",
            f"{prefix}{head} depth=1 name=chip.run.runner_run ts={start_ns} dur=8000 ",
            f"{prefix}{head} depth=2 name=chip.run.runner_run.device_wall ts=0 dur=2000 clk=dev",
            f"{prefix}{head} depth=3 name=chip.run.runner_run.device_wall.sched ts=700 dur={sched_window_ns} clk=dev",
        ]
    (root / f"host.{pid}.log").write_text("\n".join(lines) + "\n")


def _strip_dispatch_attributes(root):
    """Make the logs look like a capture that predates the identity attributes."""
    for log in root.glob("host.*.log"):
        log.write_text(log.read_text().replace(" run_id=17 dispatch_id=", " no_id=17 no_dispatch="))


@pytest.mark.parametrize("wrong", [None, {"pid": 1001, "inv": 1}, {"pid": 1000, "inv": 2}])
def test_l3_device_execution_cannot_fall_back_to_window_fit(tmp_path, wrong):
    root = tmp_path / "dfx_outputs"
    directory = _write_hbg_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    path = directory / "chip_swimlane_records.json"
    raw = json.loads(path.read_text())
    collection = raw["metadata"]["collection"]
    if wrong is None:
        del collection["host_invocation"]
    else:
        collection["host_invocation"] = wrong
    path.write_text(json.dumps(raw))
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])
    with pytest.raises(ValueError, match="host_invocation"):
        sc._generate_l3_trace(args, root)


def test_l3_directory_merge_picks_the_captured_invocation_out_of_a_repeated_run(tmp_path):
    """A Host log holds every invocation; only one of them is the capture's.

    The device windows are identical across a repeated call, so the fit alone
    can neither pick one nor afford to enumerate them. The dispatch the capture
    names narrows it to that round, and the fit then only has the two Ranks of
    that round to tell apart.
    """
    root = tmp_path / "dfx_outputs"
    for rank, task_id in ((0, 7), (1, 8)):
        host_shift_ns = 5_000_000 + rank * 10_000
        capture_dir = _write_l3_rank(root, rank, host_shift_ns=host_shift_ns, task_id=task_id)
        _append_l3_invocations(
            root,
            rank,
            host_shift_ns=host_shift_ns,
            count=4,
            captured_index=2,
            sched_window_ns=100 + rank * 100,
        )
        _write_dispatch_identity(capture_dir, run_id=17, task_slot=5, group_index=rank, group_size=2)
        # `_write_dispatch_identity` numbers this from the dN index; the capture
        # is d0 but the run's third dispatch, which is the case that matters.
        path = capture_dir / "dispatch_identity.json"
        identity = json.loads(path.read_text())
        identity["endpoint_dispatch_id"] = 3
        path.write_text(json.dumps(identity))

    _write_parent_dispatch_span(root, ts=5_000_000)

    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])
    _, rank_metadata = sc._generate_l3_trace(args, root)

    assert [item["host_pairing"]["pid"] for item in rank_metadata] == [1_000, 1_001]
    assert [item["host_pairing"]["inv"] for item in rank_metadata] == [3, 3]


def test_l3_directory_merge_refuses_a_pairing_search_it_cannot_finish(tmp_path):
    """Without the dispatch, the same repeated run is not scorable at all.

    Enumerating whole assignments over every invocation in the log is
    factorial in the log's length, so it has to refuse rather than grind.
    """
    root = tmp_path / "dfx_outputs"
    for rank in range(4):
        host_shift_ns = 60_000_000 + rank * 10_000
        _write_l3_rank(root, rank, host_shift_ns=host_shift_ns, task_id=7 + rank)
        _append_l3_invocations(
            root,
            rank,
            host_shift_ns=host_shift_ns,
            count=20,
            captured_index=0,
            sched_window_ns=100 + rank * 100,
        )
    _strip_dispatch_attributes(root)
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    with pytest.raises(ValueError, match="too many to score"):
        sc._generate_l3_trace(args, root)


def test_l3_rank_pid_pin_names_the_invocation_when_the_process_ran_more_than_once(tmp_path):
    """`RANK=PID` cannot name one of four runs of that process."""
    root = tmp_path / "dfx_outputs"
    for rank, task_id in ((0, 7), (1, 8)):
        host_shift_ns = 5_000_000 + rank * 10_000
        _write_l3_rank(root, rank, host_shift_ns=host_shift_ns, task_id=task_id)
        _append_l3_invocations(
            root,
            rank,
            host_shift_ns=host_shift_ns,
            count=4,
            captured_index=2,
            sched_window_ns=100 + rank * 100,
        )
    _strip_dispatch_attributes(root)

    bare = sc._build_parser().parse_args(
        [str(root), "--dispatch", "d0", "--rank-pid", "0=1000", "--rank-pid", "1=1001"]
    )
    with pytest.raises(ValueError, match=r"4 placeable invocations \(inv 1, 2, 3, 4\)"):
        sc._generate_l3_trace(bare, root)

    pinned = sc._build_parser().parse_args(
        [str(root), "--dispatch", "d0", "--rank-pid", "0=1000:3", "--rank-pid", "1=1001:3"]
    )
    _, rank_metadata = sc._generate_l3_trace(pinned, root)

    assert [(item["host_pairing"]["pid"], item["host_pairing"]["inv"]) for item in rank_metadata] == [
        (1_000, 3),
        (1_001, 3),
    ]


def _write_l3_scheduler_log(root, *, pid=900, spans):
    """Model an explicitly supplied L3 process log at the conversion root.

    The automatic runtime path keeps this cumulative log in the process-session
    spool. This fixture places the same input at the root to exercise directory
    conversion's explicit full-log discovery.
    """
    lines = []
    for name, ts, dur, tid, inv in spans:
        prefix = f"[mono_ns={ts}][T0x1][TIMING] emit_host_span: "
        lines.append(
            f"{prefix}[STRACE] v=1 pid={pid} tid={tid} inv={inv} hid=def depth=1 name={name} ts={ts} dur={dur} "
            f"run_id=17 task_slot=5 worker_id=0 dispatch_id={inv}"
        )
    (root / f"host.{pid}.log").write_text("\n".join(lines) + "\n")


def test_l3_directory_merge_draws_the_dispatching_process_beside_the_ranks(tmp_path):
    """The L3 scheduler's own lanes belong in the L3 swimlane.

    Its spans are Host CLOCK_MONOTONIC and same-host cross-process comparable,
    so they go straight onto the axis — no placement, and no `slack_ns`, which
    is a device-clock term only.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    _write_l3_scheduler_log(
        root,
        spans=[
            ("node.submit", 200, 300, 900, 1),
            ("node.dispatch", 600, 9_000, 901, 1),
            ("node.complete", 9_800, 400, 901, 1),
        ],
    )
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    output_path, _ = sc._generate_l3_trace(args, root)
    trace = json.loads(output_path.read_text())

    assert trace["metadata"]["dispatcher_pids"] == [900]
    # The axis now starts at the scheduler's first span, which opens before any
    # Rank's window: an origin taken from the windows alone would put it at a
    # negative timestamp.
    assert trace["metadata"]["global_origin_ns"] == 200

    dispatcher = [event for event in trace["traceEvents"] if event.get("ph") == "X" and event["pid"] < 11]
    assert {event["name"] for event in dispatcher} == {"node.submit", "node.dispatch", "node.complete"}
    assert all("slack_ns" not in event["args"] for event in dispatcher)
    assert [event["ts"] for event in dispatcher if event["name"] == "node.dispatch"] == [0.4]
    # Perfetto orders process groups by pid, so the scheduler has to sort below
    # every Rank's Host lane, which in turn sorts below every Chip view.
    process_pids = sorted(
        event["pid"] for event in trace["traceEvents"] if event.get("ph") == "M" and event.get("name") == "process_name"
    )
    assert process_pids[0] == 1
    assert min(pid for pid in process_pids if pid >= sc._HOST_BLOCK_PID_BASE) == sc._HOST_BLOCK_PID_BASE


def test_l3_directory_merge_leaves_out_the_dispatches_it_is_not_merging(tmp_path):
    """The scheduler's log covers the run; the merge covers one dispatch.

    Grouping is per `(pid, inv)`, which is how a multi-round L3 run separates
    its dispatches, so the round that did not produce these captures is left
    out whole.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    _write_l3_scheduler_log(
        root,
        spans=[
            ("node.dispatch", 600, 9_000, 901, 1),
            ("node.dispatch", 5_000_000, 9_000, 901, 2),
        ],
    )
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    output_path, _ = sc._generate_l3_trace(args, root)
    trace = json.loads(output_path.read_text())

    dispatcher = [event for event in trace["traceEvents"] if event.get("ph") == "X" and event["pid"] < 11]
    assert [event["args"]["os_pid"] for event in dispatcher] == [900]
    assert [event["ts"] for event in dispatcher] == [0.0]


def test_l3_directory_merge_draws_the_scheduler_loops_that_carry_no_invocation(tmp_path):
    """`node.scheduler_loop` belongs to a thread, not to a run.

    It is emitted with `inv=0`, so every loop of the whole run shares one
    pseudo-invocation and the invocation cannot be the selection unit: taking
    them as a group draws all of them or none. They are selected span by span
    instead, against the story the dispatch spans already staked out — which
    reaches past the Ranks' own windows at both ends, since a loop both
    precedes the first dispatch and follows the last completion.
    """
    root = tmp_path / "dfx_outputs"
    _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8)
    _write_l3_scheduler_log(
        root,
        spans=[
            # `graph_build` closes before the Ranks open and is kept only
            # because its invocation is: the invocation is the unit here.
            ("node.graph_build", 200, 400, 900, 1),
            ("node.dispatch", 700, 9_000, 901, 1),
            # Bracketing loops: one before the Ranks open, one after they close.
            ("node.scheduler_loop", 300, 100, 901, 0),
            ("node.scheduler_loop", 9_600, 200, 901, 0),
            # A loop from a later dispatch, outside the story entirely.
            ("node.scheduler_loop", 5_000_000, 200, 901, 0),
        ],
    )
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0"])

    output_path, _ = sc._generate_l3_trace(args, root)
    trace = json.loads(output_path.read_text())

    loops = [
        event for event in trace["traceEvents"] if event.get("ph") == "X" and event["name"] == "node.scheduler_loop"
    ]
    assert sorted(event["ts"] for event in loops) == [0.1, 9.4]
    assert "node.graph_build" in {
        event["name"] for event in trace["traceEvents"] if event.get("ph") == "X" and event["pid"] == 1
    }


# A task_id carries whichever TaskId layout its runtime uses and nothing in the value
# says which, so every decode in these tools is chosen from the runtime the document
# names. The tests below pin both halves of that: the per-runtime decoders, and the
# one place the choice is made.
#
# The three minters below are the only place these tests spell the bit positions, so a
# layout change lands in one spot rather than in every expectation.


def _one_task_document(runtime_name, task_id):
    """A level-1 capture holding exactly one AICore task.

    ``runtime_name`` of None strips the name back out after building, for the
    test about a document that carries none. The builder requires one, so the
    removal is deliberate and says so here rather than reading as a field that
    was always optional.
    """
    document = (
        Capture(runtime=runtime_name or TMR_RUNTIME, level=1, clock_freq_hz=1_000_000_000)
        .aicore_task(task_id=task_id, reg_task_id=7, start=120, end=180, receive_to_start=10)
        .build()
    )
    if runtime_name is None:
        del document["metadata"]["runtime"]
    return document


def test_an_hbg_document_carries_id_space_and_parent_not_ring_id(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    sub_task = _hbg_sub_task(3, 0)
    raw.write_text(json.dumps(_one_task_document("host_build_graph", sub_task)))

    data = sc.read_perf_data(raw)

    (task,) = data["tasks"]
    assert task["task_id"] == sub_task
    assert task["id_space"] == 1
    assert task["parent_task_id"] == 3
    assert "ring_id" not in task
    # Carried through so every downstream stage picks the layout this decode did.
    assert data["runtime"] == "host_build_graph"


def test_a_document_without_a_runtime_is_refused(tmp_path):
    """A capture from before the name existed cannot be decoded, and says so.

    The collector writes metadata.runtime unconditionally and fails to compile without
    SIMPLER_RUNTIME_NAME, so a document lacking it predates that writer rather than
    being a shape to accommodate.
    """
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(json.dumps(_one_task_document(None, _tmr(2, 100))))

    with pytest.raises(ValueError, match="metadata.runtime is missing"):
        sc.read_perf_data(raw)


def test_a_refused_document_is_named_in_the_error(tmp_path):
    """The rejection says which file it read.

    A merged multi-rank run decodes one capture per rank, so "metadata.runtime is
    missing" on its own leaves the reader with no way to tell which one to
    re-capture. read_perf_data knows the path and passes it down.
    """
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(json.dumps(_one_task_document(None, _tmr(2, 100))))

    with pytest.raises(ValueError, match=re.escape(str(raw))):
        sc.read_perf_data(raw)


def test_a_corrupt_task_id_names_the_row_that_carried_it(tmp_path):
    """A row whose id will not decode reports the row, not just the 64-bit value.

    An hbg id whose space field reads 3 is either the invalid sentinel or a corrupt
    record, and TaskId refuses it rather than deriving plausible-looking row fields.
    The raw value alone would leave the reader grepping a capture that holds
    thousands of rows, so the join key is added where the decode is attempted.
    """
    document = (
        Capture(runtime=HBG_RUNTIME, level=2, clock_freq_hz=1_000_000_000)
        .task(task_id=(1 << 64) - 1, core_id=3, start=100, end=110, dispatch=90, finish=120)
        .build()
    )
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="core_id=3"):
        sc.read_perf_data(raw)


def test_a_tmr_document_decodes_by_its_own_name(tmp_path):
    raw = tmp_path / "chip_swimlane_records.json"
    raw.write_text(json.dumps(_one_task_document(TMR_RUNTIME, _tmr(2, 100))))

    data = sc.read_perf_data(raw)

    (task,) = data["tasks"]
    assert task["ring_id"] == 2
    assert "id_space" not in task
    assert data["runtime"] == TMR_RUNTIME


def test_the_trace_names_the_runtime_its_labels_follow(tmp_path):
    """critical_path re-formats ids from the merged trace alone, so the trace must say.

    Without the name in `metadata`, that tool would have nothing to pick a decoder
    from and would silently label hbg ids with the tmr layout.
    """
    out = tmp_path / "trace.json"
    sub_task = _hbg_sub_task(3, 0)

    _trace([_task_row(sub_task, 0)], str(out), runtime_name="host_build_graph", core_to_thread=[0])

    trace = json.loads(out.read_text())
    assert trace["metadata"]["runtime"] == "host_build_graph"
    worker_bars = [
        event
        for event in trace["traceEvents"]
        if event.get("ph") == "X" and event.get("pid") == 4 and "g3t0" in event.get("name", "")
    ]
    assert worker_bars, "a sub-task's Worker View bar is labelled with its parent and index"


def test_a_trace_must_name_the_runtime_its_labels_follow(tmp_path):
    """The trace is what critical_path reads, so it cannot leave the layout unstated."""
    out = tmp_path / "trace.json"

    with pytest.raises(ValueError, match="metadata.runtime is missing"):
        sc.generate_chrome_trace_json([_task_row(_tmr(2, 100), 0)], str(out), core_to_thread=[0])


# ---------------------------------------------------------------------------
# Retained captures: one artifact per run, paired by its own dispatch identity
# ---------------------------------------------------------------------------
#
_NONCE = "0f1e2d3c4b5a6978"
# Rank 0's Worker View in a merged trace: the single-Rank view's pid 4, moved
# one stride up by `_namespace_rank_trace`.
_RANK0_WORKER_PID = sc._RANK_PID_STRIDE + 4


def _worker_slice_names(events, pid):
    """Each task's drawn name on one Worker View lane, keyed by its task id.

    Only the per-task slices carry `taskId`; the lane also holds allocation
    bars for dependency endpoints that produced no record, which this skips
    rather than keys on.
    """
    return {
        event["args"]["taskId"]: event["name"]
        for event in events
        if event.get("ph") == "X"
        and event.get("cat") == "event"
        and event.get("pid") == pid
        and "taskId" in event.get("args", {})
    }


def _publish_execution(
    capture_dir, *, sequence, nonce=_NONCE, rank=None, run_id=17, dispatch_id=None, status="identified"
):
    """Publish one Device execution under the dispatch's original output prefix."""
    fixed = capture_dir / "chip_swimlane_records.json"
    raw = json.loads(fixed.read_text())
    if rank is None:
        rank = int(capture_dir.parent.name.removeprefix("rank"))
    if dispatch_id is None:
        dispatch_id = int(capture_dir.name.removeprefix("d")) + 1
    stated = status == "identified"
    collection = raw["metadata"].setdefault("collection", {})
    collection["execution_end"] = {"sequence": sequence}
    collection["host_invocation"] = {"pid": 1000 + rank, "inv": 1}
    collection["dispatch"] = {
        "status": status,
        "owner_instance_id": nonce if stated else None,
        "chip_rank": rank if stated else None,
        "capture_index": 0 if stated else None,
        "run_id": run_id if stated else None,
        "endpoint_dispatch_id": dispatch_id if stated else None,
        "task_slot": 5 if stated else None,
        "group_index": 0 if stated else None,
        "group_size": 1 if stated else None,
        "pipeline_slot": 0,
        "pipeline_generation": 1,
    }
    execution = capture_dir / "recording_1" / f"execution_{sequence}"
    execution.mkdir(parents=True)
    artifact = execution / "chip_swimlane_records.json"
    artifact.write_text(json.dumps(raw))
    fixed.unlink()
    return artifact


def _identity_with_nonce(capture_dir, *, nonce=_NONCE, **kwargs):
    """Write a sidecar carrying the owner nonce the artifact publishes."""
    _write_dispatch_identity(capture_dir, **kwargs)
    path = capture_dir / "dispatch_identity.json"
    identity = json.loads(path.read_text())
    identity["owner_instance_id"] = nonce
    path.write_text(json.dumps(identity))


def test_an_execution_capture_is_found_by_the_identity_it_publishes(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)

    assert sc._capture_records_path(capture) == artifact
    # A matching dispatch owns the Host companions two levels above the file.
    assert sc._companion_directory(artifact) == capture
    assert sc._capture_directory_of(artifact) == capture


def test_an_execution_capture_whose_identity_disagrees_is_not_paired(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    # Another incarnation's nonce: the pid, the sequence and the directory are all
    # identical, so only the nonce separates the two.
    artifact = _publish_execution(capture, sequence=4, nonce="aaaaaaaaaaaaaaaa")

    assert sc._capture_records_path(capture) is None
    # Unpaired, and its companions are refused rather than guessed at.
    assert sc._companion_directory(artifact) == artifact.parent


def test_an_execution_capture_stating_no_identity_is_never_matched(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    _publish_execution(capture, sequence=4, status="unidentified")

    assert sc._capture_records_path(capture) is None


@pytest.mark.parametrize(
    ("field", "value"),
    (
        # Every spelling of "nothing stated" the producers can write. A key
        # carrying one of these would match every other run that stated as
        # little, so it must name nothing instead.
        ("owner_instance_id", "0" * 16),
        ("owner_instance_id", "not-hex-at-all!!"),
        ("run_id", 0),
        ("endpoint_dispatch_id", 0),
        ("chip_rank", sc._ABSENT_CHIP_RANK),
        ("chip_rank", True),
    ),
)
def test_an_artifact_with_an_absent_key_component_is_not_paired(tmp_path, field, value):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)
    raw = json.loads(artifact.read_text())
    raw["metadata"]["collection"]["dispatch"][field] = value
    artifact.write_text(json.dumps(raw))

    assert sc._artifact_dispatch_key(artifact) is None
    assert sc._capture_records_path(capture) is None


def test_an_execution_capture_with_no_sidecar_is_not_paired(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _publish_execution(capture, sequence=4)

    assert sc._capture_records_path(capture) is None


def test_two_execution_captures_claiming_one_identity_pair_neither(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    first = _publish_execution(capture, sequence=4)
    # A second file under the same key, which no correct producer writes: the
    # reader reports it rather than taking whichever it globbed first.
    duplicate = capture / "recording_2" / "execution_4"
    duplicate.mkdir(parents=True)
    (duplicate / first.name).write_text(first.read_text())

    assert sc._capture_records_path(capture) is None


def test_a_crash_temporary_is_not_read_as_an_execution_capture(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)
    # Publication is a `link` onto the final name, so a `.tmp` is never an
    # artifact — including one holding bytes that would otherwise parse.
    (artifact.parent / "chip_swimlane_records.json.tmp").write_text(artifact.read_text())

    assert sc._capture_records_path(capture) == artifact


def test_an_execution_capture_with_invalid_final_json_is_reported_not_paired(tmp_path, capsys):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)
    artifact.write_text("{ this is not json")

    assert sc._capture_records_path(capture) is None
    assert str(artifact) in capsys.readouterr().err


def test_device_execution_directory_must_match_the_recorded_sequence(tmp_path):
    capture = _write_l3_rank(tmp_path, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)
    artifact.parent.rename(artifact.parent.with_name("execution_5"))

    assert sc._capture_records_path(capture) is None


def test_dispatch_selects_its_execution_among_other_recordings_with_the_same_sequence(tmp_path):
    capture = _write_l3_rank(tmp_path, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)
    other = capture / "recording_2" / "execution_4"
    other.mkdir(parents=True)
    raw = json.loads(artifact.read_text())
    raw["metadata"]["collection"]["dispatch"]["owner_instance_id"] = "abcdef1234567890"
    (other / artifact.name).write_text(json.dumps(raw))

    assert sc._capture_records_path(capture) == artifact
    assert sc._companion_directory(artifact) == capture
    assert sc._companion_directory(other / artifact.name) == other


def test_execution_captures_are_discovered_across_dispatch_directories(tmp_path):
    """One prefix per submission, so each run's artifact sits in its own dN."""
    root = tmp_path / "dfx_outputs"
    first = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, dispatch="d0")
    second = _write_l3_rank(root, 0, host_shift_ns=5_000, task_id=8, dispatch="d1")
    _identity_with_nonce(first, run_id=17, task_slot=5, group_index=0, group_size=1)
    _identity_with_nonce(second, run_id=18, task_slot=5, group_index=0, group_size=1)
    _publish_execution(first, sequence=4, run_id=17)
    _publish_execution(second, sequence=9, run_id=18)

    targets = sc.discover_l3_conversion_targets(root)

    assert [target["dispatch"] for target in targets] == ["d0", "d1"]
    assert [Path(target["capture_dirs"][0]).name for target in targets] == ["d0", "d1"]
    # Each selector resolves back to the artifact its own dN holds, which is
    # what the SceneTest postprocessor re-invokes the CLI with.
    for target, capture in ((targets[0], first), (targets[1], second)):
        inputs, _ = sc._discover_l3_rank_inputs(root, target["dispatch"])
        assert [path.parents[2] for _, path in inputs] == [capture]


def test_an_execution_group_pairs_from_its_sidecars(tmp_path):
    """Grouping stays sidecar-sourced: `task_slot` and `group_size` are
    cross-checked by the artifact rather than read out of it."""
    root = tmp_path / "dfx_outputs"
    rank0 = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, dispatch="d0")
    rank1 = _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8, dispatch="d0")
    _identity_with_nonce(rank0, run_id=17, task_slot=5, group_index=0, group_size=2)
    _identity_with_nonce(rank1, run_id=17, task_slot=5, group_index=1, group_size=2)
    _publish_execution(rank0, sequence=4, run_id=17)
    _publish_execution(rank1, sequence=4, run_id=17)

    inputs, pairing = sc._discover_l3_rank_inputs(root, None, dispatch_identity="17:5")

    assert [rank for rank, _ in inputs] == [0, 1]
    assert [path.parent.name for _, path in inputs] == ["execution_4", "execution_4"]
    assert pairing["dispatch_pairing"] == "parent_dispatch_identity"
    # The same group is found by traversal, with the capture directories the
    # companions live in rather than the artifacts' own parents.
    targets = sc.discover_l3_conversion_targets(root)
    assert [target["dispatch_id"] for target in targets] == ["17:5"]
    assert [Path(path).name for path in targets[0]["capture_dirs"]] == ["d0", "d0"]


def test_an_execution_group_across_owner_incarnations_is_refused(tmp_path):
    """Two Workers can agree on (run_id, task_slot); they are not one group."""
    root = tmp_path / "dfx_outputs"
    rank0 = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, dispatch="d0")
    rank1 = _write_l3_rank(root, 1, host_shift_ns=10_000, task_id=8, dispatch="d0")
    _identity_with_nonce(rank0, run_id=17, task_slot=5, group_index=0, group_size=2)
    _identity_with_nonce(rank1, nonce="aaaaaaaaaaaaaaaa", run_id=17, task_slot=5, group_index=1, group_size=2)
    _publish_execution(rank0, sequence=4, run_id=17)
    _publish_execution(rank1, sequence=4, run_id=17, nonce="aaaaaaaaaaaaaaaa")

    with pytest.raises(ValueError, match="owner incarnations"):
        sc._discover_l3_rank_inputs(root, None, dispatch_identity="17:5")


def test_a_dispatch_key_two_directories_claim_pairs_neither(tmp_path, capsys):
    """Only a traversal can see this: one directory cannot know what another
    one claims, so the global check is where the ambiguity is caught."""
    root = tmp_path / "dfx_outputs"
    first = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, dispatch="d0")
    second = _write_l3_rank(root, 0, host_shift_ns=5_000, task_id=8, dispatch="d1")
    # The same whole key under two dispatch directories, which no correct
    # producer writes: `d1` is handed `d0`'s endpoint dispatch.
    _identity_with_nonce(first, run_id=17, task_slot=5, group_index=0, group_size=1)
    _identity_with_nonce(second, run_id=17, task_slot=5, group_index=0, group_size=1, endpoint_dispatch_id=1)
    _publish_execution(first, sequence=4, run_id=17, dispatch_id=1)
    _publish_execution(second, sequence=9, run_id=17, dispatch_id=1)

    targets = sc.discover_l3_conversion_targets(root)

    assert targets == []
    assert "is claimed by" in capsys.readouterr().err


def test_a_missing_capture_names_the_dispatch(tmp_path):
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    (capture / "chip_swimlane_records.json").unlink()

    with pytest.raises(ValueError, match="rank0 has no capture for d0"):
        sc._discover_l3_rank_inputs(root, "d0")


def test_an_execution_capture_converts_with_the_companions_of_its_own_dispatch(tmp_path):
    """The whole public conversion, not a lookup helper: a Device execution's
    sidecar, dependency file and name map all live two levels above it, and are
    read only after that directory's identity is confirmed to name it."""
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7, successor_task_id=8)
    # This run's own dependency capture, in the capture directory beside the
    # sidecar. It carries both halves the artifact cannot: the edge between the
    # two tasks, and the kernel each one ran — without which the decoder leaves
    # func_id at -1 and no name map can label anything.
    (capture / "name_map.json").write_text(
        json.dumps({"callable_id_to_name": {"0": "kernel_r0", "1": "kernel_r0_succ"}})
    )
    (capture / "deps.json").write_text(
        json.dumps(
            {
                "edges": [{"pred": 7, "succ": 8}],
                "tasks": [
                    {"task_id": 7, "kernel_ids": [-1, 0, -1], "block_num": 1},
                    {"task_id": 8, "kernel_ids": [-1, 1, -1], "block_num": 1},
                ],
            }
        )
    )
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    output_path, rank_metadata = sc._generate_l3_trace(args, root)

    assert output_path == output
    assert [item["rank"] for item in rank_metadata] == [0]
    assert [item["input"] for item in rank_metadata] == [str(artifact.relative_to(output.parent))]
    # The sidecar in dN, which the artifact's own directory does not hold.
    assert rank_metadata[0]["dispatch_identity"]["run_id"] == 17
    assert rank_metadata[0]["dispatch_identity"]["endpoint_dispatch_id"] == 1
    assert rank_metadata[0]["collection"]["execution_end"]["sequence"] == 4
    trace = json.loads(output.read_text())
    assert trace["metadata"]["dispatch_pairing"] == "local_capture_index"

    events = trace["traceEvents"]
    # Rank 0's Worker View, namespaced one stride above the Host block.
    worker_pid = _RANK0_WORKER_PID
    drawn = _worker_slice_names(events, worker_pid)
    # The name map and the kernel map both came from dN: without the kernel
    # map these read `task(...)`, and without the name map `func_0(...)`.
    assert drawn[7].startswith("kernel_r0(")
    assert drawn[8].startswith("kernel_r0_succ(")
    # And the edge between them, from the same directory's deps.json.
    flows = [
        event
        for event in events
        if event.get("cat") == "flow" and event.get("name") == "dependency" and event.get("pid") == worker_pid
    ]
    starts = [event for event in flows if event.get("ph") == "s"]
    assert len(starts) == 1
    finishes = [event for event in flows if event.get("ph") == "f" and event["id"] == starts[0]["id"]]
    assert len(finishes) == 1
    # The arrow leaves the predecessor's slice and lands on the successor's.
    assert starts[0]["ts"] < finishes[0]["ts"]


def test_an_execution_capture_without_a_dependency_file_cannot_name_its_task(tmp_path):
    """The negative control for the case above: the same capture with no
    dependency file beside it leaves the decoder at func_id -1, so the name map
    alone cannot label the task — which is what makes the assertions above
    evidence that both companions were read."""
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    _publish_execution(capture, sequence=4)
    output = tmp_path / "l3.json"
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(output)])

    sc._generate_l3_trace(args, root)

    trace = json.loads(output.read_text())
    drawn = _worker_slice_names(trace["traceEvents"], _RANK0_WORKER_PID)
    assert drawn[7].startswith("task(")


def test_an_unpaired_execution_capture_converts_from_what_it_was_given(tmp_path, capsys):
    """Explicit single-file conversion never reaches an unverified ancestor."""
    root = tmp_path / "dfx_outputs"
    capture = _write_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    _identity_with_nonce(capture, run_id=17, task_slot=5, group_index=0, group_size=1)
    artifact = _publish_execution(capture, sequence=4, nonce="aaaaaaaaaaaaaaaa")

    args = sc._build_parser().parse_args([str(artifact)])
    func_names, _ = sc._load_func_names(args, artifact)

    assert func_names == {}
    assert "is not paired with a dispatch identity" in capsys.readouterr().err


def test_calendar_l1_keeps_graph_task_identity_and_setup_interval(tmp_path):
    task = _task_row(_hbg_sub_task(7, 2), 0, start=11.0, end=20.0, receive=10.5, execution_sequence=4)
    output = tmp_path / "calendar.json"
    sc.generate_chrome_trace_json([task], str(output), runtime_name=HBG_RUNTIME, scheduler_model=CALENDAR_MODEL)
    events = json.loads(output.read_text())["traceEvents"]
    worker = [e for e in events if e.get("ph") == "X" and e.get("pid") == 4]
    assert len(worker) == 1
    assert "g7t2" in worker[0]["name"]
    assert worker[0]["dur"] == pytest.approx(9.5)
    assert worker[0]["args"]["kernel-duration-us"] == pytest.approx(9.0)
    assert worker[0]["args"]["local_setup_us"] == pytest.approx(0.5)
    assert worker[0]["args"]["execution_sequence"] == 4


def test_single_directory_single_conversion_preserves_host_attachment(tmp_path, monkeypatch):
    root = tmp_path / "dfx_outputs"
    directory = _write_hbg_l3_rank(root, 0, host_shift_ns=0, task_id=7)
    path = directory / "chip_swimlane_records.json"
    log = directory / "host_clock_alignment.1000.log"
    lines = [
        line + " run_id=17 dispatch_id=1 slot_id=0 generation=1 ctx=0x42" if "name=chip.run ts=" in line else line
        for line in log.read_text().splitlines()
    ]
    lines.append(
        "[STRACE] v=1 pid=1000 tid=1000 inv=1 hid=abc depth=2 name=chip.run.runner_run.aicpu_launch ts=2000 dur=0"
    )
    log.write_text("\n".join(lines) + "\n")
    (directory / "host_phase_records.jsonl").write_text(
        json.dumps(
            dict(pid=1000, inv=1, records=[dict(phase="graph_submit", start_ns=1500, end_ns=1800, tid=1000, detail=1)])
        )
        + "\n"
    )
    single = tmp_path / "single.json"
    monkeypatch.setattr(sys, "argv", ["converter", str(path), "-o", str(single)])
    assert sc.main() == 0
    identity = json.loads(path.read_text())["metadata"]["clock_alignment"]["host_identity"]
    args = sc._build_parser().parse_args([str(root), "--dispatch", "d0", "-o", str(tmp_path / "merged.json")])
    sc._generate_l3_trace(args, root)
    assert json.loads(path.read_text())["metadata"]["clock_alignment"]["host_identity"] == identity
    assert sc.main() == 0
    host, chip = split_trace_views(json.loads(single.read_text()))
    attached = attach_host_orch(host, chip)
    assert attached["metadata"]["host_orch_context"]["native_identity"] == identity


def test_device_orchestrator_regular_submits_do_not_declare_empty_worker_tracks():
    trace = _trace(
        [_task_row(7, 0)],
        None,
        orchestrator_phases=[[sched_record(phase="orch_submit", task_id=7, start=1, end=2)]],
        deps_kernel_map={7: [0, -1, -1]},
        core_to_thread=[0],
        runtime_name=TMR_RUNTIME,
    )
    assert not any(e.get("pid") == 4 and e.get("tid", 0) >= 19000 for e in trace["traceEvents"])


@pytest.mark.parametrize(
    "phase,label",
    [
        ("dispatch", "S: Dispatch and completion"),
        ("graph_publish", "M: Graph preparation"),
        ("async_poll", "P: Dependency resolution"),
        ("dummy", "P: Dependency resolution"),
    ],
)
def test_hbg_roles_follow_recorded_phases_without_core_assignment(phase, label):
    trace = _trace(
        [],
        None,
        scheduler_phases=[[sched_record(phase=phase, task_id=24, start=1, end=2, tasks_processed=1)]],
        runtime_name=HBG_RUNTIME,
    )
    lanes = [
        e["args"]["name"] for e in trace["traceEvents"] if e.get("name") == "thread_name" and e.get("tid") == 30000
    ]
    assert lanes == ["Sched_0 / " + label]
