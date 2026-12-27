# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host process layout preserves physical actors and elapsed intervals."""

import copy
from typing import Any

import pytest

from simpler_setup.tools.host_views import organize_host_trace


def event(pid, tid, name, start, duration, **fields):
    return dict(
        ph="X",
        pid=1,
        tid=tid,
        ts=start,
        dur=duration,
        name=name,
        cat="host_operation",
        args=dict(os_pid=pid, os_tid=tid, host_invocation=7, **fields),
    )


def source() -> dict[str, Any]:
    return dict(
        metadata=dict(timeline_origin_ns=1000000),
        traceEvents=[
            event(10, 11, "engine.await_apply", 0, 150000, step=3),
            event(20, 21, "node.graph_build", 10, 10, run_id=7),
            event(20, 22, "node.dispatch", 21, 1, run_id=7),
            event(30, 31, "chip.run.host_phase.host_orch", 23, 15, phase="host_orch", run_id=7),
            event(30, 31, "chip.run.host_phase.graph_submit", 25, 1, phase="graph_submit", run_id=7),
            event(30, 32, "chip.run.host_phase.build_graph_image", 26, 4, phase="build_graph_image", run_id=7),
        ],
    )


def test_actual_processes_contain_their_own_physical_threads():
    original = source()
    saved = copy.deepcopy(original)
    trace = organize_host_trace(original)
    blocks = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert {e["pid"] for e in blocks} == {10, 20, 30}
    assert {(e["pid"], e["tid"]) for e in blocks} == {(10, 11), (20, 21), (20, 22), (30, 31), (30, 32)}
    assert [(e["ts"], e["dur"]) for e in blocks] == [(0, 150000), (10, 10), (21, 1), (23, 15), (25, 1), (26, 4)]
    assert original == saved
    assert next(e for e in blocks if e["pid"] == 10)["name"] == "step3 Wait Result"


def test_missing_os_actor_is_not_replaced_by_a_display_group():
    original = source()
    del original["traceEvents"][0]["args"]["os_pid"]
    with pytest.raises(ValueError, match="OS"):
        organize_host_trace(original)


def test_slot_ids_are_attributes_on_the_emitting_thread():
    original = source()
    original["traceEvents"] = [event(30, 31, "chip.run.bind", i * 10, 5, slot_id=i) for i in range(2)]
    trace = organize_host_trace(original)
    bars = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert [(e["tid"], e["args"]["slot_id"]) for e in bars] == [(31, 0), (31, 1)]
    assert not trace["metadata"]["host_views"]["processes"][0]["logical_state_tracks"]


def test_supply_restores_step_and_missing_final_wait_from_exact_intervals():
    original = source()
    original["metadata"]["host_async"] = dict(window_start_ns=1000000, window_end_ns=301000000)
    wait = original["traceEvents"][0]
    wait["name"] = "Wait Result"
    wait["args"]["source_event_name"] = "engine.await_apply"
    del wait["args"]["step"]
    records = [
        dict(name="engine.await_apply", pid=10, tid=11, start_ns=1000000, end_ns=151000000, step=3),
        dict(name="engine.await_apply", pid=10, tid=11, start_ns=151000000, end_ns=301000000, step=4),
        dict(name="worker.command_received", pid=20, tid=21, start_ns=2000000, end_ns=2000000, step=4),
    ]
    trace = organize_host_trace(original, supply_records=records)
    waits = [e for e in trace["traceEvents"] if "Wait Result" in e.get("name", "")]
    assert [(e["name"], e["ts"], e["dur"]) for e in waits] == [
        ("step3 Wait Result", 0, 150000),
        ("step4 Wait Result", 150000, 150000),
    ]
    assert all(e["args"].get("run_id") is None for e in waits)
    assert trace["metadata"]["host_views"]["supply_records"]["point_timestamps"][0]["ts_ns"] == 2000000
    assert all(e.get("ph") in {"X", "M"} for e in trace["traceEvents"])
    assert len([e for e in trace["traceEvents"] if e.get("pid") == 10 and e["ph"] == "X"]) == 2


def test_conflicting_supply_identity_fails_without_mutating_input():
    original = source()
    saved = copy.deepcopy(original)
    records = [dict(name="engine.await_apply", pid=10, tid=11, start_ns=1000000, end_ns=151000000, step=99)]
    with pytest.raises(ValueError, match="contradicts"):
        organize_host_trace(original, supply_records=records)
    assert original == saved


def test_buffer_detail_toggle_preserves_waits_and_l3_work():
    detailed = organize_host_trace(source())
    light = organize_host_trace(source(), buffer_detail=False)
    assert not any(e.get("args", {}).get("phase") for e in light["traceEvents"])
    assert [e for e in light["traceEvents"] if e.get("ph") == "X"] == [
        e for e in detailed["traceEvents"] if e.get("ph") == "X" and not e["args"].get("phase")
    ]


def test_reorganizing_retains_supply_point_evidence():
    original = source()
    points = [dict(name="worker.command_received", pid=20, tid=21, start_ns=1005000, end_ns=1005000, step=4)]
    first = organize_host_trace(original, supply_records=points)
    second = organize_host_trace(first)
    assert second["metadata"]["host_views"]["supply_records"] == first["metadata"]["host_views"]["supply_records"]
    assert second["traceEvents"] == first["traceEvents"]


def test_buffer_omission_keeps_provenance_after_supply_enrichment():
    original = source()
    buffer = original["traceEvents"][3]
    buffer["name"] = "host_orch"
    buffer["args"]["evidence"] = "host_phase_records"
    restored = dict(name="host_orch", pid=30, tid=31, start_ns=1023000, end_ns=1038000, step=5)
    trace = organize_host_trace(original, supply_records=[restored], buffer_detail=False)
    assert not any(e.get("args", {}).get("phase") for e in trace["traceEvents"])


def test_duplicate_exact_intervals_both_receive_supply_fields():
    original = source()
    del original["traceEvents"][0]["args"]["step"]
    original["traceEvents"].append(copy.deepcopy(original["traceEvents"][0]))
    record = dict(name="engine.await_apply", pid=10, tid=11, start_ns=1000000, end_ns=151000000, step=8)
    trace = organize_host_trace(original, supply_records=[record])
    waits = [e for e in trace["traceEvents"] if e.get("pid") == 10 and e["ph"] == "X"]
    assert len(waits) == 2 and all(e["args"]["step"] == 8 for e in waits)


def test_host_points_and_flow_evidence_stay_in_metadata():
    original = source()
    original["traceEvents"].extend(
        [
            event(20, 21, "dispatch", 40, 0),
            dict(ph="s", pid=1, tid=21, ts=20, id=1, name="handoff"),
            dict(ph="f", pid=1, tid=22, ts=21, id=1, name="handoff"),
        ]
    )
    trace = organize_host_trace(
        original,
        supply_records=[dict(name="worker.command_received", pid=20, tid=21, start_ns=1050000, end_ns=1050000, step=4)],
    )
    assert all(e["ph"] in {"X", "M"} and e.get("dur", 1) > 0 for e in trace["traceEvents"])
    view = trace["metadata"]["host_views"]
    assert view["source_points"][0]["ts_ns"] == 1040000
    assert len(view["source_flows"]) == 2
    assert organize_host_trace(trace)["metadata"]["host_views"]["source_points"] == view["source_points"]


def test_supply_window_uses_original_split_origin():
    original = source()
    original["metadata"].update(timeline_origin_ns=2000000, split_view=dict(source_timeline_origin_ns=1000000))
    record = dict(name="engine.command_build", pid=10, tid=11, start_ns=1500000, end_ns=1600000, step=3)
    trace = organize_host_trace(original, supply_records=[record])
    build = next(e for e in trace["traceEvents"] if e.get("name") == "step3 Build Command")
    assert build["ts"] == -500 and build["dur"] == 100


def test_standalone_logical_tracks_have_distinct_positive_display_ids():
    original = source()
    for device in (1, 2):
        original["traceEvents"].append(
            dict(
                ph="X",
                pid=30,
                tid=0,
                ts=40,
                dur=10,
                name="device",
                cat="host_device_execution",
                args=dict(os_pid=30, run_id=7, device_id=device, ht=f"dev_{device}", hs=1),
            )
        )
    original["traceEvents"].append(
        dict(
            ph="X",
            pid=30,
            tid=0,
            ts=40,
            dur=10,
            name="device",
            cat="host_device_execution",
            args=dict(os_pid=30, run_id=7, device_id=0, ht="dev_0", hs=1),
        )
    )
    trace = organize_host_trace(original)
    tracks = {(e["pid"], e["tid"]) for e in trace["traceEvents"] if e.get("ph") == "X" and e["pid"] == 30}
    assert len(tracks) == 5 and all(tid > 0 for _, tid in tracks)
    assert organize_host_trace(trace) == trace


def test_collector_src_marks_buffer_detail_and_preserves_native_log_intervals():
    original = source()
    original["traceEvents"] += [
        event(30, 31, "chip.run.bind.host_orch.graph_submit", 30, 1, src="host_phase_records", phase="graph_submit"),
        event(30, 31, "chip.run.bind.args", 31, 1, phase="args"),
    ]
    light = organize_host_trace(original, buffer_detail=False)
    names = {e.get("args", {}).get("source_event_name") for e in light["traceEvents"]}
    assert "chip.run.bind.host_orch.graph_submit" not in names
    assert "chip.run.bind.args" in names


def test_supply_fallback_window_is_stable_after_restored_intervals_extend_past_it():
    original = dict(
        metadata=dict(timeline_origin_ns=0, split_view=dict(source_timeline_origin_ns=0)),
        traceEvents=[event(10, 11, "original", 0, 0.1)],
    )
    records = [
        dict(name="engine.dispatch", pid=10, tid=12, start_ns=90, end_ns=120, step=3),
        dict(name="engine.command_build", pid=10, tid=11, start_ns=110, end_ns=115, step=4),
    ]
    first = organize_host_trace(original, supply_records=records)
    second = organize_host_trace(first, supply_records=records)
    assert first == second
    assert not any(e.get("args", {}).get("step") == 4 for e in second["traceEvents"])


def test_reorganizing_keeps_correlated_labels_for_physical_and_chip_blocks():
    original = source()
    events: list[dict[str, Any]] = [event(30, 31, "chip.run.bind", 0, 10, run_id=7, step_id=685)]
    original["traceEvents"] = events
    events.append(
        dict(
            ph="X",
            pid=30,
            tid=0,
            ts=0,
            dur=10,
            name="device",
            cat="host_device_execution",
            args=dict(os_pid=30, run_id=7, step_id=685, device_id=0, ht="dev_0", hs=1),
        )
    )
    first = organize_host_trace(original)
    for block in first["traceEvents"]:
        if block.get("ph") != "X":
            continue
        block["name"] = "step685 / " + block["name"]
        block["args"].update(correlated_run_ids=[7], correlated_run_id=7, correlation_session_id="a")
    second = organize_host_trace(first)
    assert [e["name"] for e in second["traceEvents"] if e.get("ph") == "X"] == [
        e["name"] for e in first["traceEvents"] if e.get("ph") == "X"
    ]


def test_inline_graph_recording_preserves_main_role_and_dedicated_worker_attribution():
    original = dict(
        metadata=dict(timeline_origin_ns=0, runtime="host_build_graph"),
        traceEvents=[
            event(30, 31, "chip.run.bind", 0, 10, run_id=7),
            event(
                30,
                31,
                "chip.run.bind.host_orch.build_graph_image",
                2,
                1,
                phase="build_graph_image",
                hn="L2_Orch_Main",
                host_phase_thread="host_main",
            ),
            event(
                30,
                32,
                "chip.run.bind.host_orch.build_graph_image",
                4,
                1,
                phase="build_graph_image",
                hn="Graph_Recorder",
                host_phase_thread="graph_record_worker",
            ),
        ],
    )
    trace = organize_host_trace(original)
    names = {e["tid"]: e["args"]["name"] for e in trace["traceEvents"] if e.get("name") == "thread_name"}
    assert names[31].startswith("L2 Orch Main") and names[32].startswith("Graph Recorder")


def test_execution_streams_follow_device_across_overlapping_host_calls():
    calls = []
    for invocation, start in ((1, 0), (2, 10), (3, 20)):
        identity = dict(
            os_pid=30, run_id=7, slot_id=invocation % 2, host_invocation=invocation, dispatch_id=invocation + 9
        )
        calls.append(
            dict(
                ph="X",
                ts=start,
                dur=19,
                name="chip.run",
                cat="host_lifetime",
                args=dict(identity, os_tid=31, ht="History"),
            )
        )
        for device in (0, 1):
            for category, marker, offset, length in [
                ("host_device_execution", "device_wall", 8, 10),
                ("host_aicore_execution", "aicore_wall", 9, 8),
            ]:
                calls.append(
                    dict(
                        ph="X",
                        ts=start + offset,
                        dur=length,
                        name=f"chip.run.runner_run.{marker}",
                        cat=category,
                        args=dict(
                            identity,
                            device_id=device,
                            ht=f"{('AICPU' if marker == 'device_wall' else 'AICore')}_Stream_/_device_{device}",
                            hs=1,
                        ),
                    )
                )
    original = dict(traceEvents=list(reversed(calls)))
    trace = organize_host_trace(original)
    assert trace == organize_host_trace(trace)
    names = {e["tid"]: e["args"]["name"] for e in trace["traceEvents"] if e["name"] == "thread_name"}
    assert len(names) == 6  # Two overlapping Host lifetimes plus four streams.
    for device in (0, 1):
        for role, first, length in [("AICPU", 8, 10), ("AICore", 9, 8)]:
            lane = f"{role} Stream / device {device}"
            [tid] = [t for t, name in names.items() if name == lane]
            bars = [e for e in trace["traceEvents"] if e["ph"] == "X" and e["tid"] == tid]
            assert [(e["ts"], e["dur"]) for e in bars] == [(first + n * 10, length) for n in range(3)]
            assert [e["args"]["slot_id"] for e in bars] == [1, 0, 1]
            assert all(e["name"].startswith(f"run7 / dispatch{i} ") for i, e in enumerate(bars, 10))
            assert all(e["pid"] == 30 and "os_tid" not in e["args"] and role in e["name"] for e in bars)


def test_overlapping_serial_stream_envelopes_are_diagnosed():
    events = [
        dict(
            ph="X",
            name="chip.run.runner_run.aicore_wall",
            cat="host_aicore_execution",
            ts=start,
            dur=10,
            args=dict(os_pid=30, device_id=2, host_invocation=invocation, ht="serial", hs=1),
        )
        for invocation, start in enumerate((1, 2, 11), 1)
    ]
    with pytest.raises(ValueError, match="overlap on serial track"):
        organize_host_trace(dict(traceEvents=events))


def test_one_process_can_host_workers_at_different_levels():
    original = source()
    original["traceEvents"][1]["args"]["hz"] = "L3_Worker"
    original["traceEvents"][2]["args"]["hz"] = "L4_Worker"
    exported = organize_host_trace(original)
    names = [e["args"]["name"] for e in exported["traceEvents"] if e["name"] == "process_name" and e["pid"] == 20]
    assert len(names) == 1 and "L3 Worker" in names[0] and "L4 Worker" in names[0]
