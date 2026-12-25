# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""HBG calendar nested execution intervals retain exact accounting and runtime identity."""

import json
from typing import Any

import pytest
from _capture_builder import Capture

from simpler_setup.tools._runtime_dispatch import CALENDAR_MODEL, HBG_RUNTIME
from simpler_setup.tools.hbg.calendar import scheduler_view
from simpler_setup.tools.hbg.calendar.scheduler_view import calendar_subtask_slot
from simpler_setup.tools.hbg.graph_colors import apply_graph_colors
from simpler_setup.tools.hbg.task_id import TaskId
from simpler_setup.tools.l2_pftrace import _handoff_packet_order, encode_l2_trace
from simpler_setup.tools.swimlane_converter import generate_chrome_trace_json, read_perf_data


@pytest.mark.parametrize(("level", "memory_event"), [(3, None), (4, "bypass_load"), (4, "ssbuf_store"), (4, "dsb_all")])
def test_nested_kernel_in_step_exports_without_double_counting(tmp_path, level, memory_event):
    capture = Capture(runtime=HBG_RUNTIME, scheduler_model=CALENDAR_MODEL, level=level, scheduler_producer="aicore")
    capture.task(task_id=7, core_id=0, start=40, end=60)
    phases = [
        ("scalar_window", 10, 100, 0),
        ("scalar_percounter_step", 20, 80, 1),
        ("scalar_percounter_calendar_execute_lane", 30, 70, 2),
    ]
    if memory_event:
        phases.append((f"scalar_{memory_event}", 32, 35, 3))
    for kind, begin, end, depth in phases:
        metrics = {"scalar_depth": depth, "scalar_calls": 1}
        if depth == 0:
            metrics.update(scalar_schema=2, function_min_cycles=1 if level == 3 else 0)
        capture.aicore_sched_phase(phase=kind, start=begin, end=end, metrics=metrics)
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(capture.build()))
    data = read_perf_data(raw)
    profile = data["scalar_profiles"][0]
    assert profile["complete"]
    assert profile["kernel_cycles"] == 20
    assert profile["exclusive_cycles"]["scalar_percounter_calendar_execute_lane"] == (17 if memory_event else 20)
    assert profile["exclusive_cycles"]["scalar_percounter_step"] == 20
    assert sum(profile["exclusive_cycles"].values()) == 90
    trace = tmp_path / "trace.json"
    generate_chrome_trace_json(
        data["tasks"],
        str(trace),
        runtime_name=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        scheduler_phases=data["scheduler_records"],
        scheduler_streams=data["scheduler_streams"],
        scalar_profiles=data["scalar_profiles"],
        scheduler_task_producer="aicore",
        chip_swimlane_level=level,
    )
    output = json.loads(trace.read_text())
    assert output["metadata"]["runtime"] == HBG_RUNTIME
    assert output["metadata"]["scheduler_model"] == CALENDAR_MODEL
    assert output["metadata"]["scalar_function_capture"]["memory_operations"] == (
        "per_call" if level == 4 else "disabled"
    )
    names = {e["name"] for e in output["traceEvents"] if e["ph"] == "X" and e["pid"] == 2}
    assert {"step", "percounter_calendar_execute_lane"} <= names
    if memory_event:
        assert memory_event in names
    assert not any(name.startswith("scheduler_") for name in names)


@pytest.mark.parametrize("level", [2, 3, 4])
@pytest.mark.parametrize("credit", [0, 1])
def test_calendar_scheduler_tracks_preserve_role_and_defer_actor(tmp_path, level, credit):
    capture = Capture(
        runtime=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        level=level,
        scheduler_producer="aicore",
        core_types=["aic", "aic", "aiv", "aiv"],
    )
    capture.task(task_id=7, core_id=0, start=40, end=55)
    capture.task(task_id=7, core_id=2, start=44, end=62)
    raw = capture.build()
    raw["calendar_task_events"] = {
        "dropped": 0,
        "unmatched_deferred_updates": 0,
        "folded_task_ids": [],
        "inline_completed_task_ids": [],
        "boundary_records": [
            {
                "kind": kind,
                "cycles": cycles,
                "worker_id": 0,
                "cluster_index": 0,
                "cluster_lane": 0,
                "boundary": 2,
            }
            for kind, cycles in [("sync_all_issued", 21), ("sync_all_received", 25)]
        ],
        "records": [
            {
                "task_id": 7,
                "block_index": 0,
                "block_count": 1,
                "kind": kind,
                "cycles": cycles,
                "worker_id": worker,
                "cluster_index": cluster,
                "cluster_lane": lane,
                **extra,
            }
            for kind, cycles, worker, cluster, lane, extra in [
                ("row_begin", 16, 0, 0, 0, {}),
                ("row_begin", 20, 2, 0, 1, {}),
                ("handoff_wait_barrier", 22, 0, 0, 0, dict(end_cycles=25)),
                ("inputs_ready", 26, 0, 0, 0, {}),
                ("ready", 30, 0, 0, 0, {}),
                ("ready", 35, 2, 0, 1, {}),
                ("kernel_end", 55, 0, 0, 0, dict(dispatch_cycles=32, kernel_start_cycles=40, finish_cycles=58)),
                ("kernel_end", 62, 2, 0, 1, dict(dispatch_cycles=38, kernel_start_cycles=44, finish_cycles=64)),
                ("handoff_signal_barrier", 56, 0, 0, 0, dict(end_cycles=57)),
                ("handoff_wait_barrier", 57, 0, 0, 0, dict(end_cycles=60)),
                ("defer_registered", 61, 0, 0, 0, dict(deferred_group=4)),
                ("local_retired", 64, 0, 0, 0, {}),
                ("completion_issue", 65, 2, 0, 1, dict(contribution=credit)),
                ("local_retired", 66, 2, 0, 1, {}),
                ("defer_poll_begin", 70, 1, 1, 0, dict(deferred_group=4, source_worker_id=0)),
                ("defer_signal_ready", 85, 1, 1, 0, dict(deferred_group=4, source_worker_id=0)),
                ("deferred_completion_issue", 90, 1, 1, 0, dict(deferred_group=4, source_worker_id=0, contribution=1)),
            ]
        ],
    }
    raw["aicpu_lifecycle_records"] = [
        {
            "aicpu_thread_id": 1,
            "graph_shell_id": 5,
            "materialize_start_cycles": 10,
            "prefix_ticks": 2,
            "completion_relocate_ticks": 3,
            "task_bind_ticks": 4,
            "materialize_end_cycles": 20,
        },
        {
            "aicpu_thread_id": 1,
            "graph_prepare_start_cycles": 9,
            "graph_prepare_end_cycles": 20,
            "graph_tasks_prepared": 16,
            "calendar_bytes_written": 512,
        },
    ]
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(raw))
    data = read_perf_data(path)
    trace = generate_chrome_trace_json(
        data["tasks"],
        None,
        runtime_name=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        scheduler_task_producer="aicore",
        chip_swimlane_level=level,
        calendar_task_events=data["calendar_task_events"],
        aicpu_lifecycle_records=data["aicpu_lifecycle_records"],
    )
    events = trace["traceEvents"]
    scheduler = [e for e in events if e["pid"] == 3]
    workers = [e for e in events if e["pid"] == 4 and e["ph"] == "X"]
    assert len(workers) == 2
    assert all(e["args"]["block_idx"] == 0 and e["args"]["block_num"] == 1 for e in workers)
    assert workers[0]["dur"] == pytest.approx(15e6 / raw["metadata"]["clock_freq_hz"])
    assert sum(e["ph"] == "X" and "Output fence" in e["name"] for e in scheduler) == (0 if level == 2 else 2)
    assert all("Kernel execution" not in e["name"] for e in scheduler)
    barriers = [e for e in scheduler if e.get("cat") == "calendar_handoff_function"]
    assert [(e["args"]["kind"], e["args"]["cycles"], e["args"]["end_cycles"]) for e in barriers] == [
        ("handoff_wait_barrier", 22, 25),
        ("handoff_signal_barrier", 56, 57),
        ("handoff_wait_barrier", 57, 60),
    ]
    assert "input barrier" in barriers[0]["name"]
    ready = [e for e in scheduler if e["ph"] == "i" and e["args"]["kind"] == "ready"]
    assert len({e["tid"] for e in ready}) == 2
    assert sum(e["ph"] == "i" and e["args"]["kind"] == "completion_issue" for e in scheduler) == credit
    register = next(e for e in scheduler if e["ph"] == "i" and e["args"]["kind"] == "defer_registered")
    done = next(e for e in scheduler if e["ph"] == "i" and e["args"]["kind"] == "deferred_completion_issue")
    assert register["tid"] != done["tid"]
    assert done["args"]["source_worker_id"] == register["args"]["worker_id"]
    materialize = next(
        e for e in events if e.get("pid") == 6 and e["ph"] == "X" and e["args"].get("graph_shell_id") == 5
    )
    assert materialize["args"]["prefix_ticks"] == 2
    assert materialize["args"]["completion_relocate_ticks"] == 3
    assert materialize["args"]["task_bind_ticks"] == 4
    prepared = next(e for e in events if e.get("pid") == 6 and e["name"] == "Prepare Calendar")
    sync = next(e for e in scheduler if e.get("cat") == "calendar_boundary" and e["ph"] == "X")
    assert prepared["args"]["graph_tasks_prepared"] == 16
    assert sync["ts"] >= prepared["ts"] + prepared["dur"]
    assert sync["args"]["boundary"] == 2


def test_graph_materialization_without_optional_costs():
    trace = generate_chrome_trace_json(
        [],
        None,
        runtime_name=HBG_RUNTIME,
        scheduler_model=CALENDAR_MODEL,
        scheduler_task_producer="aicore",
        chip_swimlane_level=2,
        aicpu_lifecycle_records=[
            {
                "aicpu_thread_id": 1,
                "graph_shell_id": 5,
                "materialize_start_time_us": 10,
                "materialize_end_time_us": 20,
            }
        ],
    )
    event = next(e for e in trace["traceEvents"] if e.get("name") == "Materialize Graph 5")
    assert event["args"] == {"aicpu_thread_id": 1, "graph_shell_id": 5}
    assert event["dur"] == 10


def test_same_runtime_calendar_tag_controls_current_aicore_wire(tmp_path):
    source = tmp_path / "aicore.json"
    capture = Capture(runtime=HBG_RUNTIME, scheduler_model=CALENDAR_MODEL, level=1, core_types=["aic", "aiv", "aiv"])
    raw = capture.aicore_task(task_id=7, core_id=2, start=40, end=60).build()
    raw["aicore_tasks"][0][-2:] = [4, 16]
    source.write_text(json.dumps(raw))
    (task,) = read_perf_data(source)["tasks"]
    assert (task["cluster_index"], task["cluster_lane"], task["block_idx"], task["block_num"]) == (0, 2, 4, 16)
    assert calendar_subtask_slot([-1, 12, -1], task["cluster_lane"]) == 1
    assert calendar_subtask_slot([11, 12, 13], task["cluster_lane"]) == 2

    raw["calendar_task_id_ranges"] = [[7, 10, TaskId.make_sub_task(4, 0).raw]]
    source.write_text(json.dumps(raw))
    (task,) = read_perf_data(source)["tasks"]
    assert task["task_id"] == TaskId.make_sub_task(4, 0).raw
    assert task["execution_sequence"] == 1
    del raw["calendar_task_id_ranges"]
    del raw["metadata"]["scheduler_model"]
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="6 columns"):
        read_perf_data(source)


def test_calendar_graph_replays_resolve_local_slots_and_keep_identity_without_names(tmp_path):
    source = tmp_path / "aicore.json"
    capture = Capture(runtime=HBG_RUNTIME, scheduler_model=CALENDAR_MODEL, level=1, core_types=["aic", "aiv", "aiv"])
    raw = capture.aicore_task(task_id=7, core_id=2, start=40, end=60).build()
    raw["aicore_tasks"][0][-2:] = [4, 16]
    raw["calendar_task_id_ranges"] = [
        [6, 9, TaskId.make_sub_task(4, 0).raw],
        [9, 12, TaskId.make_sub_task(5, 0).raw],
    ]
    raw["aicore_tasks"].append([2, 11, 2, 70, 90, 0, 0, 1])
    source.write_text(json.dumps(raw))
    assert all(task["func_id"] == -1 for task in read_perf_data(source)["tasks"])

    raw["graph_instances"] = [[4, "body/1", 0], [5, "body/1", 0]]
    # One control row and two different kernels in the template shared by both shells.
    raw["graph_kernel_ids"] = [[[-1, -1, -1], [-1, 12, -1], [19, 20, 21]]]
    source.write_text(json.dumps(raw))
    complete = read_perf_data(source)
    tasks = complete["tasks"]
    assert [(task["task_id"], task["subtask_slot"], task["func_id"]) for task in tasks] == [
        (TaskId.make_sub_task(4, 1).raw, 1, 12),
        (TaskId.make_sub_task(5, 2).raw, 2, 21),
    ]
    assert all(task["execution_sequence"] == 1 for task in tasks)

    for bad_slots in (None, [19, 20], [19, -1, -1]):
        template = [*raw["graph_kernel_ids"][0][:2], bad_slots]
        source.write_text(json.dumps({**raw, "graph_kernel_ids": [template]}))
        with pytest.raises(ValueError, match="shell 5.*local task 2.*recapture"):
            read_perf_data(source)

    for bad_row in (
        {"shell": 5, "definition": "body/1"},
        [5, "body/1"],
        [6, "body/1", 0],
        [5, "body/1", -1],
        [5, "body/1", False],
        [5, "body/1", 1],
    ):
        instances = [raw["graph_instances"][0], bad_row]
        source.write_text(json.dumps({**raw, "graph_instances": instances}))
        with pytest.raises(ValueError, match="shell 5.*recapture"):
            read_perf_data(source)

    del raw["graph_kernel_ids"]
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="missing graph_kernel_ids.*recapture"):
        read_perf_data(source)
    raw["metadata"]["collection"].update(metadata_complete=False, verdict="partial_safe")
    source.write_text(json.dumps(raw))
    decoded = read_perf_data(source)
    assert [row["shell"] for row in decoded["graph_instances"]] == [4, 5]
    assert all(task["func_id"] == -1 for task in decoded["tasks"])

    def worker_slices(data):
        trace = generate_chrome_trace_json(
            data["tasks"],
            None,
            runtime_name=HBG_RUNTIME,
            scheduler_model=CALENDAR_MODEL,
            chip_swimlane_level=1,
            graph_instances=data["graph_instances"],
            func_id_to_name={"12": "pack", "21": "lookup"},
        )
        return [event for event in trace["traceEvents"] if event["pid"] == 4 and event["ph"] == "X"]

    named, partial = worker_slices(complete), worker_slices(decoded)
    assert [row["name"] for row in named] == ["G0#0/t1 · pack_spmd", "G0#1/t2 · lookup"]
    assert [row["name"] for row in partial] == ["G0#0/t1 · task_spmd", "G0#1/t2 · task"]
    for before, after in zip(named, partial):
        assert (before["ts"], before["dur"]) == (after["ts"], after["dur"])
        for field in ("correlation_id", "graph_hue", "graph_lightness"):
            assert before["args"][field] == after["args"][field]


@pytest.mark.parametrize("level", [None, 0, 1, 5])
def test_calendar_events_require_a_supported_capture_level(level):
    with pytest.raises(ValueError, match="calendar_task_events requires chip_swimlane_level"):
        generate_chrome_trace_json(
            [],
            None,
            runtime_name=HBG_RUNTIME,
            scheduler_model=CALENDAR_MODEL,
            calendar_task_events={},
            chip_swimlane_level=level,
        )


def test_handoff_boundaries_open_parent_first_and_close_child_first():
    parent = dict(cat="calendar_handoff", ph="X", dur=2)
    child = dict(cat="calendar_handoff_function", ph="X", dur=2)
    packets = [(12, "e", parent), (10, "b", child), (12, "e", child), (10, "b", parent)]
    assert sorted(packets, key=_handoff_packet_order) == [
        (10, "b", parent),
        (10, "b", child),
        (12, "e", child),
        (12, "e", parent),
    ]


def test_native_handoff_encloses_measured_call_with_identical_boundaries():
    proto = pytest.importorskip("perfetto.protos.perfetto.trace.perfetto_trace_pb2")

    lane = dict(pid=3, tid=1)
    span = dict(lane, ph="X", ts=10, dur=2)
    trace = proto.Trace.FromString(
        encode_l2_trace(
            [
                dict(pid=3, ph="M", name="process_name", args={"name": "Scheduler View"}),
                dict(lane, ph="M", name="thread_name", args={"name": "C00"}),
                dict(span, name="wait", cat="calendar_handoff_function"),
                dict(span, name="t1 → t3", cat="calendar_handoff"),
            ]
        )
    )
    packets = [p for p in trace.packet if p.HasField("track_event")]
    assert [(p.timestamp, p.track_event.name) for p in packets] == [
        (10000, "t1 → t3"),
        (10000, "wait"),
        (12000, ""),
        (12000, ""),
    ]


def test_l2_handoffs_partition_worker_gap_and_use_only_same_sequence_evidence():
    def kernel(task, worker, dispatch, start, end, finish, sequence=1):
        return dict(
            kind="kernel_end",
            execution_sequence=sequence,
            task_id=task,
            worker_id=worker,
            block_index=0,
            block_count=1,
            cluster_index=0,
            cluster_lane=worker,
            dispatch_us=dispatch,
            kernel_start_us=start,
            time_us=end,
            finish_us=finish,
        )

    records = [
        kernel(7, 0, 1, 2, 5, 7),
        kernel(9, 0, 16, 17, 20, 21),
        kernel(8, 1, 1, 4, 10, 11),
        kernel(8, 1, 1, 4, 15, 16, sequence=2),
    ]
    credit = dict(records[2], kind="completion_issue", time_us=12, contribution=1)
    capture = dict(records=[*records, credit], dropped=0, unmatched_deferred_updates=0)
    fence = dict(pid=3, tid=1, ph="X", ts=5, dur=2, args={"execution_sequence": 1, "kind": "output_fence"})
    # A second recorded interval nested in the first must never introduce another slice.
    nested = dict(fence, ts=6, dur=0.5)
    cuts = list(
        scheduler_view.handoff_events(capture, {1: {8: [9]}}, {8: [-1, 1, -1]}, {8: 1}, [fence, nested], 3, str)
    )
    (handoff,) = cuts
    assert (handoff["name"], handoff["ts"], handoff["dur"]) == ("7 [0] → 9 [0]", 5, 12)
    details = handoff["args"]
    assert details["outside_measured_slices_us"] == 10
    assert (details["predecessor_last_kernel_return_us"], details["last_return_task"]) == (10, 8)
    assert (details["predecessor_last_done_issue_us"], details["last_done_task"]) == (12, 8)
    assert (details["from_task"], details["to_task"]) == (7, 9)
    (crossing,) = scheduler_view.handoff_events(capture, {}, {}, {}, [dict(fence, ts=4)], 3, str)
    assert crossing["ph"] == "i" and crossing["args"]["outside_measured_slices_us"] == 11
    assert not list(scheduler_view.handoff_events({**capture, "dropped": 1}, {}, {}, {}, [], 3, str))


def test_l2_function_span_crosses_remote_return_without_splitting_or_double_counting():
    def event(kind, task, worker, time, **extra):
        return dict(
            kind=kind,
            task_id=task,
            worker_id=worker,
            cluster_lane=worker,
            cluster_index=0,
            block_index=0,
            block_count=1,
            cycles=time,
            **extra,
        )

    samples = [
        event(
            "kernel_end",
            1,
            0,
            10,
            dispatch_cycles=2,
            kernel_start_cycles=4,
            finish_cycles=10,
            row_begin_cycles=1,
            row_index=9,
            kernel_completion_cycles=12,
        ),
        event("kernel_end", 2, 1, 17, dispatch_cycles=3, kernel_start_cycles=13, finish_cycles=17),
        event("completion_issue", 2, 1, 19, contribution=1),
        event("handoff_load_binding", 3, 0, 14, end_cycles=19),
        event("handoff_wait_barrier", 1, 0, 20, end_cycles=22),
        event("handoff_spill_row", 1, 0, 22, end_cycles=22),
        event("handoff_mix_arrival", 3, 0, 25, end_cycles=27, peer_lane_mask=6),
        event(
            "kernel_end",
            3,
            0,
            34,
            dispatch_cycles=28,
            kernel_start_cycles=30,
            finish_cycles=34,
            row_begin_cycles=24,
            row_index=10,
        ),
    ]
    raw = dict(
        records=samples,
        boundary_records=[],
        dropped=0,
        unmatched_deferred_updates=0,
        folded_task_ids=[],
        inline_completed_task_ids=[],
    )
    for obsolete in ("handoff_prepare_call", "handoff_run_task_return", "handoff_next_binding"):
        with pytest.raises(ValueError, match="calendar task event kind"):
            scheduler_view.parse_capture({**raw, "records": [event(obsolete, 1, 0, 10, end_cycles=12)]})
    legacy_kernel = {**samples[0], "run_task_completion_cycles": 12}
    del legacy_kernel["kernel_completion_cycles"]
    with pytest.raises(ValueError, match="unexpected calendar completion field"):
        scheduler_view.parse_capture({**raw, "records": [legacy_kernel]})
    cap = scheduler_view.decode_capture(scheduler_view.parse_capture(raw), float, sequence=1)
    events = list(scheduler_view.trace_events(cap, 3, str))
    local = list(scheduler_view.handoff_events(cap, {1: {2: [3]}}, {2: [-1, 1, -1]}, {2: 1}, events, 3, str))
    funcs = [e for e in events if e["cat"] == "calendar_handoff_function"]
    assert [(e["args"]["function"], e["ts"], e.get("dur"), e["ph"]) for e in funcs] == [
        ("percounter_load_calendar_binding", 14, 5, "X"),
        ("percounter_wait_calendar_barrier", 20, 2, "X"),
        ("percounter_append_l2_row", 22, None, "i"),
        ("percounter_calendar_enter::wait_local", 25, 2, "X"),
    ]
    assert funcs[2]["args"]["operation_class"] == "GM access"
    assert "Wait for SSBUF arrival from AIV0 + AIV1" in funcs[-1]["name"]
    setup, handoff = [event for event in local if event["cat"] == "calendar_handoff"]
    caller = [event for event in local if event["cat"] == "calendar_handoff_caller"]
    assert any(event["dur"] <= 1 for event in caller)
    assert sum(event["dur"] for event in caller if event["args"]["to_task"] == 3) == 11
    assert any(event["args"]["end_at"] == "percounter_load_calendar_binding begin" for event in caller)
    assert all(
        event["args"]["function"]
        == (
            "percounter_run_task"
            if event["args"]["region"] == "dispatch to kernel start"
            else "percounter_calendar_execute_lane"
        )
        for event in caller
    )
    assert (setup["name"], setup["ts"], setup["dur"]) == ("Prepare 1 [0]", 1, 3)
    assert setup["ts"] + setup["dur"] == cap["records"][0]["kernel_start_us"]
    assert setup["args"]["first_row_setup_us"] == 3
    assert "from_task" not in setup["args"]
    assert (handoff["name"], handoff["ts"], handoff["dur"]) == ("1 [0] → 3 [0]", 10, 20)
    assert handoff["args"]["function_inclusive_us"] == {
        "percounter_load_calendar_binding": 5,
        "percounter_wait_calendar_barrier": 2,
        "percounter_calendar_enter::wait_local": 2,
    }
    assert handoff["args"]["operation_inclusive_us"] == {"GM access": 5, "Notification wait": 4}
    assert handoff["args"]["outside_measured_slices_us"] == 11
    assert handoff["args"]["phase_exclusive_us"] == {"Finish 1 [0]": 9, "Prepare 3 [0]": 9, "Wait 3 [0]": 2}
    assert handoff["args"]["unbracketed_code_regions_us"] == {
        "return to completion checkpoint": 2,
        "advance to next row": 5,
        "row setup to dispatch": 2,
        "dispatch to kernel start": 2,
    }
    assert "Preload next row binding" in funcs[0]["name"]
    assert not any(e["cat"] == "calendar_row_metadata" for e in events)
    assert funcs[0]["name"].startswith("Prepare 3 [0]")
    assert funcs[1]["name"] == "Finish 1 [0] · HWTS completion wait"
    # A binding prepared on entry includes a separate read of the row header.
    on_entry = {**raw, "records": [*samples[:3], event("handoff_load_binding", 3, 0, 26, end_cycles=27), *samples[4:]]}
    exported = scheduler_view.trace_events(
        scheduler_view.decode_capture(scheduler_view.parse_capture(on_entry), float, sequence=1), 3, str
    )
    (metadata,) = [e for e in exported if e["cat"] == "calendar_row_metadata"]
    assert (metadata["ts"], metadata["dur"], metadata["args"]["operation_class"]) == (24, 2, "GM access")

    assert handoff["args"]["kernel_completion_us"] == 12 and handoff["args"]["dispatch_us"] == 28
    assert handoff["args"]["predecessor_last_kernel_return_us"] == 17
    assert handoff["args"]["predecessor_last_done_issue_us"] == 19

    # Input readiness and the end of the HWTS measurement are distinct clocks.
    consumer = dict(samples[-1], wait_source="hardware_barrier", wait_start_cycles=27, inputs_ready_cycles=28)
    input_call = event("handoff_wait_barrier", 3, 0, 27, end_cycles=29)
    observed = {**raw, "records": [*samples[:-1], consumer, input_call]}
    decoded = scheduler_view.decode_capture(scheduler_view.parse_capture(observed), float, sequence=1)
    drawn = list(scheduler_view.trace_events(decoded, 3, str))
    waits = [e for e in drawn if e["name"] == "Wait 3 [0] · HWTS input barrier"]
    assert [(e["ts"], e["dur"]) for e in waits] == [(27, 2)]
    assert "function" not in waits[0]["args"] and "wait_function" not in waits[0]["args"]
    assert (waits[0]["args"]["interval_start_cycles"], waits[0]["args"]["interval_end_cycles"]) == (27, 29)
    assert waits[0]["args"]["inputs_ready_cycles"] == 28
    assert [
        (e["name"], e["ts"])
        for e in drawn
        if e["ph"] == "i" and e["name"] in ("Begin processing 3 [0] on this core", "Inputs ready for 3 [0]")
    ] == [("Begin processing 3 [0] on this core", 24), ("Inputs ready for 3 [0]", 28)]
    for function in ("percounter_wait_calendar_barrier", "percounter_advance_calendar_barrier"):
        explicit = dict(observed, records=[*samples[:-1], dict(consumer, wait_function=function), input_call])
        cap = scheduler_view.decode_capture(scheduler_view.parse_capture(explicit), float, sequence=1)
        events = list(scheduler_view.trace_events(cap, 3, str))
        (wait,) = [e for e in events if e["name"] == "Wait 3 [0] · HWTS input barrier"]
        assert wait["args"]["wait_function"] == function
        assert "function" not in wait["args"]
        cut = next(
            e for e in scheduler_view.handoff_events(cap, {}, {}, {}, events, 3, str) if e["args"].get("from_task") == 1
        )
        assert cut["args"]["function_inclusive_us"] == handoff["args"]["function_inclusive_us"]
    with pytest.raises(ValueError, match="handoff function interval"):
        scheduler_view.parse_capture({**raw, "records": [{**samples[3], "end_cycles": 13}]})


@pytest.mark.parametrize(
    ("source", "details", "label"),
    [
        ("initial_ready", {"wait_check_rounds": 1}, "Inputs ready on first check"),
        ("ssbuf_mix_release", {}, "SSBUF release"),
        ("hardware_barrier", {}, "HWTS input barrier"),
        ("hscb_group", {}, "HSCB group wait"),
        ("deferred_completion", {}, "Deferred completion"),
    ],
)
def test_consumer_wait_observation_partitions_handoff(source, details, label):
    coordinates = dict(block_index=0, block_count=1, worker_id=1, cluster_index=0, cluster_lane=1, row_index=0)
    previous = dict(
        coordinates,
        kind="kernel_end",
        task_id=2,
        dispatch_cycles=9,
        kernel_start_cycles=10,
        cycles=15,
        finish_cycles=16,
        wait_source="no_dependency",
    )
    current = dict(
        coordinates,
        kind="kernel_end",
        task_id=3,
        dispatch_cycles=23 if source == "hardware_barrier" else 29,
        kernel_start_cycles=30,
        cycles=42,
        finish_cycles=44,
        wait_source=source,
        wait_start_cycles=18,
        inputs_ready_cycles=25,
        **details,
    )
    raw = dict(
        records=[previous, current],
        boundary_records=[],
        dropped=0,
        unmatched_deferred_updates=0,
        folded_task_ids=[],
        inline_completed_task_ids=[],
    )
    capture = scheduler_view.decode_capture(scheduler_view.parse_capture(raw), float, sequence=1)
    bars = list(scheduler_view.trace_events(capture, 3, str))
    (wait,) = [e for e in bars if e.get("ph") == "X" and e["args"].get("kind") == scheduler_view.INPUT_WAIT]
    assert wait["name"].endswith(label)
    assert (wait["ts"], wait["dur"]) == (18, 7)
    assert {k: wait["args"][k] for k in ("wait_check_rounds",) if k in wait["args"]} == details
    (handoff,) = [
        event
        for event in scheduler_view.handoff_events(capture, {}, {}, {}, bars, 3, str)
        if event["cat"] == "calendar_handoff"
    ]
    assert (handoff["ts"], handoff["dur"]) == (15, 15)
    assert handoff["args"]["outside_measured_slices_us"] == 8
    assert wait["args"]["inputs_ready_us"] == 25
    for invalid in (
        {"inputs_ready_cycles": 31},
        {"wait_check_rounds": 0},
        {"wait_source": "no_dependency"},
    ):
        with pytest.raises(ValueError):
            scheduler_view.parse_capture({**raw, "records": [dict(current, **invalid)]})


def _intervening_row_capture() -> dict[str, Any]:
    lane = dict(worker_id=0, cluster_index=0, cluster_lane=0)
    block = dict(lane, block_index=0, block_count=1)
    a = dict(
        block,
        kind="kernel_end",
        task_id=1,
        row_index=0,
        dispatch_cycles=2,
        kernel_start_cycles=4,
        cycles=10,
        finish_cycles=11,
        kernel_completion_cycles=11,
    )
    b = dict(
        block,
        kind="completion_issue",
        task_id=2,
        contribution=1,
        cycles=18,
        wait_source="gm_watermark",
        wait_start_cycles=13,
        inputs_ready_cycles=15,
    )
    c = dict(
        block,
        kind="kernel_end",
        task_id=3,
        row_index=2,
        row_begin_cycles=20,
        dispatch_cycles=21,
        kernel_start_cycles=22,
        cycles=25,
        finish_cycles=25,
    )
    return dict(
        records=[a, b, c],
        boundary_records=[],
        dropped=0,
        unmatched_deferred_updates=0,
        folded_task_ids=[],
        inline_completed_task_ids=[],
    )


@pytest.mark.parametrize(("index", "with_done"), [(2, True), (2, False), (1, True), (None, False)])
def test_nonconsecutive_or_unknown_calendar_rows_keep_unproven_time_unresolved(index, with_done):
    raw = _intervening_row_capture()
    a, b, c = raw["records"]
    if index is None:
        del c["row_index"]
    else:
        c["row_index"] = index
    raw["records"] = [a, b, c] if with_done else [a, c]
    cap = scheduler_view.decode_capture(scheduler_view.parse_capture(raw), float, sequence=1)
    events = list(scheduler_view.trace_events(cap, 3, str))
    cut = next(
        e for e in scheduler_view.handoff_events(cap, {}, {}, {}, events, 3, str) if e["cat"] == "calendar_handoff"
    )
    expected = {"Finish 1 [0]": 1, "Prepare 3 [0]": 2, "Unresolved row transition": 7 if with_done else 9}
    if with_done:
        expected["Wait 2 [0]"] = 2
    assert cut["args"]["phase_exclusive_us"] == expected


@pytest.mark.parametrize("crosses", [False, True])
def test_native_scheduler_track_preserves_nested_and_touching_ownership(tmp_path, crosses):
    proto = pytest.importorskip("perfetto.protos.perfetto.trace.perfetto_trace_pb2")
    raw = _intervening_row_capture()
    _, _, c = raw["records"]
    lane = {k: c[k] for k in ("worker_id", "cluster_lane", "cluster_index")}
    raw["boundary_records"] = [
        dict(lane, kind="sync_all_issued", boundary=1, cycles=9 if crosses else 12),
        dict(lane, kind="sync_all_received", boundary=1, cycles=17),
    ]
    for start in (15, 19):
        raw["records"].append(
            dict(
                lane,
                kind="handoff_load_binding",
                task_id=3,
                block_index=0,
                block_count=1,
                cycles=start,
                end_cycles=start + 1,
            )
        )
    cap = scheduler_view.decode_capture(scheduler_view.parse_capture(raw), float, sequence=1)
    events = list(scheduler_view.trace_events(cap, 3, str))
    events.extend(list(scheduler_view.handoff_events(cap, {}, {}, {}, events, 3, str)))
    path = tmp_path / "handoff.pftrace"
    path.write_bytes(encode_l2_trace(events))
    # Read the native track stack as Perfetto does: an END closes the last BEGIN.
    trace = proto.Trace.FromString(path.read_bytes())
    stack = []
    slices = {}
    for packet in trace.packet:
        e = packet.track_event
        if e.type == e.TYPE_SLICE_END:
            name, begin, parent = stack.pop()
            slices[name, begin] = (packet.timestamp - begin, parent)
        elif e.type in (e.TYPE_SLICE_BEGIN, e.TYPE_INSTANT):
            name, begin = e.name, packet.timestamp
            parent = stack[-1][0] if stack else None
            if e.type == e.TYPE_SLICE_BEGIN:
                stack.append((name, begin, parent))
            else:
                slices[name, begin] = (0, parent)
            if name == "1 [0] → 3 [0]":
                phases = next(a for a in e.debug_annotations if a.name == "phase_exclusive_us")
                totals = {a.name: a.double_value for a in phases.dict_entries}
                assert totals["Calendar boundary"] == (4 if crosses else 2)
                assert totals["Unresolved row transition"] == (2 if crosses else 3)
                assert totals["Wait 2 [0]"] == 2 and totals["Prepare 3 [0]"] == 4
                assert sum(totals.values()) == 12
    assert not stack
    if crosses:
        at_return = [p.track_event.name for p in trace.packet if p.timestamp == 10000]
        assert at_return.index("1 [0] → 3 [0]") < at_return.index("Finish 1 [0] · Kernel return")
    boundary = "Calendar boundary · HWTS SyncAll"
    handoff = "1 [0] → 3 [0]"
    assert slices[handoff, 10000] == ((0, boundary) if crosses else (12000, None))
    assert slices["Wait 2 [0] · GM watermark", 13000] == (2000, boundary)
    assert slices["Prepare 3 [0] · GM · Preload next row binding", 15000] == (1000, boundary)
    (caller,) = [v for (name, ts), v in slices.items() if ts == 17000 and name.startswith("Unresolved row transition")]
    parent = None if crosses else handoff
    assert caller == (2000, parent)
    assert slices["Prepare 3 [0] · GM · Preload next row binding", 19000] == (1000, parent)


def test_control_wait_uses_its_own_observation_without_a_kernel_dispatch():
    control = dict(
        kind="completion_issue",
        contribution=1,
        task_id=5,
        block_index=0,
        block_count=1,
        worker_id=6,
        cluster_index=2,
        cluster_lane=0,
        cycles=40,
        wait_source="gm_watermark",
        wait_start_cycles=11,
        inputs_ready_cycles=21,
    )
    raw = dict(
        records=[control],
        boundary_records=[],
        dropped=0,
        unmatched_deferred_updates=0,
        folded_task_ids=[],
        inline_completed_task_ids=[],
    )
    capture = scheduler_view.decode_capture(scheduler_view.parse_capture(raw), float, sequence=1)
    bars = [e for e in scheduler_view.trace_events(capture, 3, str) if e["ph"] == "X"]
    assert len(bars) == 1
    assert (bars[0]["ts"], bars[0]["dur"], bars[0]["args"]["wait_source"]) == (11, 10, "gm_watermark")


def test_graph_colors_follow_definition_and_preserve_execution_identity():
    instances = [
        {"execution_sequence": 1, "shell": 0, "definition": "id/10"},
        {"execution_sequence": 1, "shell": 1, "definition": "id/20"},
        {"execution_sequence": 1, "shell": 2, "definition": "id/10"},
    ]

    def ref(shell, local=0):
        return TaskId.make_sub_task(shell, local).raw

    def kernel(token, worker) -> dict[str, Any]:
        return dict(
            pid=4, tid=worker, cat="event", ph="X", name="kernel", args={"execution_sequence": 1, "taskId": token}
        )

    cohort = [kernel(ref(0), lane) for lane in range(3)]
    replay, other, second, global_task = (kernel(t, 0) for t in (ref(2), ref(1), ref(0, 1), 5))
    handoff: dict[str, Any] = dict(
        pid=3,
        tid=0,
        cat="calendar_handoff",
        ph="X",
        name="handoff",
        args=dict(execution_sequence=1, from_task=ref(0), from_block=0, to_task=ref(1), to_block=1),
    )
    wait = dict(pid=3, tid=0, cat="calendar_handoff_function", ph="X", name="wait", args={})
    apply_graph_colors([*cohort, replay, other, second, global_task, handoff, wait], instances)
    assert len({s["args"]["correlation_id"] for s in cohort}) == 1
    a, b = cohort[0]["args"], replay["args"]
    assert (a["graph_hue"], a["graph_lightness"]) == (b["graph_hue"], b["graph_lightness"])
    assert a["correlation_id"] != b["correlation_id"]
    assert (a["graph_instance"], b["graph_instance"]) == ("G0#0", "G0#1")
    assert a["graph_hue"] != other["args"]["graph_hue"]
    assert a["graph_lightness"] != second["args"]["graph_lightness"]
    assert handoff["name"] == "G0#0/t0 [0] → G1#0/t0 [1]"
    assert handoff["args"]["graph_definition"] == other["args"]["graph_definition"]
    assert handoff["args"]["graph_lightness"] > other["args"]["graph_lightness"]
    assert global_task["args"] == {"execution_sequence": 1, "taskId": 5}
    assert wait["args"] == {}


def test_instance_colors_group_members_and_handoffs_across_128_graph_invocations():
    instances = [{"execution_sequence": 1, "shell": i, "definition": "body/128"} for i in range(128)]
    first = TaskId.make_sub_task(0, 0).raw
    kernels: list[dict[str, Any]] = [
        dict(
            pid=4,
            tid=32,
            cat="event",
            ph="X",
            name="vector",
            args={"execution_sequence": 1, "taskId": TaskId.make_sub_task(i, 0).raw},
        )
        for i in range(128)
    ]
    other_member: dict[str, Any] = dict(
        pid=4,
        tid=0,
        cat="event",
        ph="X",
        name="cube",
        args={"execution_sequence": 1, "taskId": TaskId.make_sub_task(1, 2).raw},
    )
    handoff: dict[str, Any] = dict(
        pid=3,
        cat="calendar_handoff",
        ph="X",
        name="handoff",
        args=dict(
            execution_sequence=1, from_task=first, from_block=0, to_task=other_member["args"]["taskId"], to_block=0
        ),
    )
    wait = dict(pid=3, cat="calendar_handoff_function", ph="X", name="wait", args={})
    apply_graph_colors([*kernels, other_member, handoff, wait], instances, color_by="instance")
    assert len({k["args"]["graph_hue"] for k in kernels}) == len(instances)
    for field in ("correlation_id", "graph_hue", "graph_lightness"):
        assert kernels[1]["args"][field] == other_member["args"][field] == handoff["args"][field]
    assert handoff["name"] == "G0#0/t0 [0] → G0#1/t2 [0]"
    assert wait["args"] == {}


def test_invocations_with_reused_shells_in_different_sequences():
    token = TaskId.make_sub_task(4, 0).raw
    rows = [{"execution_sequence": sequence, "shell": 4, "definition": "callable/42/body/12"} for sequence in (7, 8)]
    workers: list[dict[str, Any]] = [
        dict(pid=4, cat="event", ph="X", name="kernel", args=dict(taskId=token, execution_sequence=sequence))
        for sequence in (7, 8, 9)
    ]
    apply_graph_colors(workers, rows, color_by="instance")
    first, second, unknown = (event["args"] for event in workers)
    assert first["graph_definition"] == second["graph_definition"]
    assert first["correlation_id"] != second["correlation_id"]
    assert "graph_instance" not in unknown


@pytest.mark.parametrize("boundary", [0, 2])
def test_l2_calendar_exit_wait_reports_one_call_with_its_completion_targets(boundary):
    lane = dict(worker_id=0, cluster_index=0, cluster_lane=0)
    targets = [{"task_id": 6, "target": 32}, {"task_id": 15, "target": 96}]
    exit_wait = dict(lane, kind="calendar_exit_wait", cycles=12, end_cycles=18, boundary=boundary, wait_targets=targets)
    capture = dict(
        records=[],
        boundary_records=[exit_wait],
        dropped=0,
        unmatched_deferred_updates=0,
        folded_task_ids=[],
        inline_completed_task_ids=[],
    )
    decoded = scheduler_view.decode_capture(scheduler_view.parse_capture(capture), float, sequence=1)
    spans = [e for e in scheduler_view.trace_events(decoded, 3, str) if e["cat"] != "__metadata"]
    (wait,) = spans
    assert (wait["ph"], wait["ts"], wait["dur"], wait["name"]) == (
        "X",
        12,
        6,
        "Calendar boundary · percounter_calendar_wait_exit",
    )
    assert wait["args"]["function"] == "percounter_calendar_wait_exit"
    assert wait["args"]["boundary"] == boundary
    assert wait["args"]["wait_targets"] == targets
    # A measured exit call belongs to the previous range, inside the same worker handoff.
    previous = dict(
        lane,
        execution_sequence=1,
        kind="kernel_end",
        task_id=15,
        block_index=0,
        block_count=1,
        row_index=1,
        dispatch_us=2,
        kernel_start_us=3,
        time_us=10,
    )
    current = dict(previous, task_id=16, row_index=2, row_begin_us=22, dispatch_us=22, kernel_start_us=22, time_us=25)
    handoffs = scheduler_view.handoff_events(
        {**decoded, "records": [previous, current], "boundary_records": decoded["boundary_records"]},
        {},
        {},
        {},
        [wait],
        3,
        str,
    )
    (handoff,) = [event for event in handoffs if event["cat"] == "calendar_handoff"]
    assert handoff["args"]["function_inclusive_us"] == {"percounter_calendar_wait_exit": 6}
    assert handoff["args"]["unbracketed_code_regions_us"] == {"advance to next row": 6}
    assert handoff["args"]["outside_measured_slices_us"] == 6
    with pytest.raises(ValueError, match="exit wait"):
        scheduler_view.parse_capture({**capture, "boundary_records": [{**exit_wait, "end_cycles": 11}]})
    with pytest.raises(ValueError, match="boundary index"):
        scheduler_view.parse_capture({**capture, "boundary_records": [{**exit_wait, "boundary": -1}]})
