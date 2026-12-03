# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host log export connects recorded execution, actors and submit identities."""

import copy

import pytest

from simpler_setup.tools.host_trace import build_host_trace, main
from simpler_setup.tools.strace_timing import Span


def captured_spans():
    spans = []

    def add(pid, tid, inv, name, start, duration, attrs=""):
        spans.append(Span(pid=pid, tid=tid, inv=inv, name=name, ts=start, dur=duration, attrs=attrs, depth=0, hid="0"))

    for run, dispatch, start, graph, cycle in [(7, 70, 2000000, 1000000, 10000), (8, 80, 5000000, 3000000, 13000)]:
        identity = f"run_id={run} dispatch_id={dispatch} slot_id={run - 7} generation=1 run_epoch={run}"
        parent = (
            f"run_id={run} dispatch_id={dispatch} slot_id={run - 7} generation=1 "
            f"task_slot={run} worker_id=0 group_index=0"
        )
        add(100, 101, run, "node.graph_build", graph, 100000, f"run_id={run}")
        add(100, 102, run, "node.dispatch", graph + 100000, 1000, parent)
        add(100, 102, run, "node.activate", start - 10000, 1000, parent)
        add(100, 102, run, "node.complete", start + 2600000, 10000, parent)
        add(200, 200, run, "chip.run", start, 2550000, identity)
        add(200, 200, run, "chip.run.bind", start + 10000, 100000)
        add(200, 200, run, "chip.run.runner_run", start + 120000, 2400000)
        add(200, 200, run, "chip.run.runner_run.aicpu_launch", start + 200000, 0)
        add(
            200,
            200,
            run,
            "chip.run.runner_run.device_wall",
            0,
            2000000,
            f"clk=dev dev_id=0 dev_start_cycle={cycle} dev_end_cycle={cycle + 2000} dev_cnt_hz=1000000",
        )
    return spans


def submit_records():
    return [
        record
        for step, run in [(685, 7), (686, 8)]
        for record in (
            dict(record_kind="engine_step", session_id="capture", engine_pid=50, step_id=step),
            dict(
                record_kind="step_run_submit",
                session_id="capture",
                l3_pid=100,
                step_id=step,
                run_id=run,
                native_worker_namespace=123,
                pypto_dispatch_id=run + 900,
            ),
        )
    ]


def supply_records():
    return [
        dict(name="engine.await_apply", pid=50, tid=50, start_ns=1200000, end_ns=4700000, step=685),
        dict(name="engine.await_apply", pid=50, tid=50, start_ns=4800000, end_ns=7700000, step=686),
    ]


def test_host_log_export_builds_the_three_process_views_with_recorded_step_labels():
    spans = captured_spans()
    original = copy.deepcopy(spans)
    trace = build_host_trace(
        spans, runtime="tensormap_and_ringbuffer", supply_records=supply_records(), step_records=submit_records()
    )
    assert spans == original
    processes = trace["metadata"]["host_views"]["processes"]
    assert [(p["os_pid"], p["role"]) for p in processes] == [
        (50, "Engine"),
        (100, "L3 Worker"),
        (200, "L2 Chip Worker / Host"),
    ]
    chip = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"]
    assert [e["name"] for e in chip] == ["step685 / run7 Chip Execution", "step686 / run8 Chip Execution"]
    assert [e["dur"] for e in chip] == [2000, 2000]
    assert chip[1]["ts"] - chip[0]["ts"] == 3000
    states = [e for e in trace["traceEvents"] if e.get("cat") == "host_inflight"]
    assert len(states) == 2 and {e["args"]["completion_pid"] for e in states} == {100}
    assert all(e["tid"] > 0 for e in trace["traceEvents"] if e.get("ph") == "X")
    assert trace["metadata"]["host_flows"]["rendered_edges"] > 0


def test_native_selection_keeps_the_recorded_timestamps_and_only_the_requested_run():
    trace = build_host_trace(captured_spans(), run_ids=[8], native_pid=200)
    chip = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"]
    assert len(chip) == 1 and chip[0]["args"]["run_id"] == 8
    bind = next(e for e in trace["traceEvents"] if e["name"] == "run8 Native Prepare")
    assert trace["metadata"]["timeline_origin_ns"] + round(bind["ts"] * 1000) == 5010000
    assert bind["dur"] == 100
    assert not any(e.get("args", {}).get("step_id") is not None for e in trace["traceEvents"])


def test_ambiguous_parent_process_does_not_create_a_call_lifetime():
    spans = captured_spans()
    duplicate = copy.deepcopy(next(s for s in spans if s.name == "node.dispatch" and s.inv == 7))
    duplicate.pid = 1010
    spans.append(duplicate)
    trace = build_host_trace(spans, run_ids=[7])
    assert not trace["metadata"]["host_async"]["runs"]
    assert not any(e.get("cat") == "host_inflight" for e in trace["traceEvents"])


def test_incomplete_selected_host_buffer_cannot_look_like_complete_detail():
    with pytest.raises(ValueError, match="incomplete"):
        build_host_trace(captured_spans(), phase_records=[dict(pid=200, inv=7, dropped=1, records=[])])


def test_cli_converts_recorded_logs_and_preserves_existing_output(tmp_path):
    log = tmp_path / "host.log"
    log.write_text(
        "\n".join(
            f"[STRACE] v=1 pid={s.pid} tid={s.tid} inv={s.inv} hid={s.hid} depth={s.depth} "
            f"name={s.name} ts={s.ts} dur={s.dur} {s.attrs}"
            for s in captured_spans()
        )
    )
    target = tmp_path / "HostTrace.json"
    main([str(log), "--run-id", "8", "-o", str(target)])
    original = target.read_bytes()
    assert b"Chip Execution" in original and b"Call Outstanding" in original
    with pytest.raises(FileExistsError):
        main([str(log), "--run-id", "8", "-o", str(target)])
    assert target.read_bytes() == original


def test_run_selection_bounds_external_supply_and_excludes_other_capture_periods():
    spans = captured_spans()
    spans.append(
        Span(pid=50, tid=50, inv=999, name="ext.serving.idle", ts=99000000, dur=1000000, attrs="", depth=0, hid="0")
    )
    trace = build_host_trace(
        spans,
        run_ids=[8],
        supply_records=[dict(name="engine.await_apply", pid=50, tid=50, start_ns=99000000, end_ns=100000000, step=999)],
    )
    assert trace["metadata"]["host_async"]["window_end_ns"] == 7610000
    assert not any("idle" in e.get("name", "") or e.get("args", {}).get("step") == 999 for e in trace["traceEvents"])


def test_native_process_selection_excludes_foreign_parent_events_with_reused_run_ids():
    spans = captured_spans()
    foreign = copy.deepcopy(spans)
    for span in foreign:
        span.pid += 1000
        span.tid += 1000
        span.attrs = span.attrs.replace("dispatch_id=70", "dispatch_id=700").replace(
            "dispatch_id=80", "dispatch_id=800"
        )
    trace = build_host_trace(spans + foreign, run_ids=[7], native_pid=200)
    assert {e["args"]["os_pid"] for e in trace["traceEvents"] if e.get("ph") == "X"} == {100, 200}


def test_missing_launch_omits_only_the_ineligible_chip_observation():
    spans = [s for s in captured_spans() if not (s.inv == 7 and s.name.endswith("aicpu_launch"))]
    trace = build_host_trace(spans)
    assert [e["args"]["run_id"] for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"] == [8]
    assert any(e.get("name") == "run7 Native Prepare" for e in trace["traceEvents"])


def test_compact_export_omits_restored_collector_detail_and_keeps_native_prepare():
    passes = [dict(pid=200, inv=7, records=[dict(phase="graph_submit", start_ns=2020000, end_ns=2030000)])]
    detailed = build_host_trace(captured_spans(), run_ids=[7], phase_records=passes)
    compact = build_host_trace(captured_spans(), run_ids=[7], phase_records=passes, buffer_detail=False)
    assert any(e.get("args", {}).get("src") == "host_phase_records" for e in detailed["traceEvents"])
    assert not any(e.get("args", {}).get("src") == "host_phase_records" for e in compact["traceEvents"])
    assert any(e.get("name") == "run7 Native Prepare" for e in compact["traceEvents"])


@pytest.mark.parametrize("selected", [False, True])
def test_unscoped_scheduler_work_keeps_its_measured_thread_and_interval(selected):
    spans = captured_spans() + [
        Span(pid=100, tid=102, inv=999, name="node.scheduler_loop", ts=3000000, dur=100000, attrs="", depth=0, hid="0")
    ]
    trace = build_host_trace(spans, run_ids=[7] if selected else (), native_pid=200 if selected else None)
    event = next(e for e in trace["traceEvents"] if e.get("args", {}).get("source_event_name") == "node.scheduler_loop")
    assert event["pid"] == 100 and event["args"]["os_tid"] == 102 and "run_id" not in event["args"]
    assert trace["metadata"]["timeline_origin_ns"] + round(event["ts"] * 1000) == 3000000
    assert event["dur"] == 100


def test_unscoped_scheduler_intervals_do_not_expand_the_selected_capture_window():
    spans = captured_spans() + [
        Span(pid=100, tid=102, inv=999, name="node.scheduler_loop", ts=99000000, dur=1000, attrs="", depth=0, hid="0")
    ]
    trace = build_host_trace(spans, run_ids=[7], native_pid=200)
    assert trace["metadata"]["host_async"]["window_end_ns"] == 4610000
    assert not any(e.get("args", {}).get("host_invocation") == 999 for e in trace["traceEvents"])
