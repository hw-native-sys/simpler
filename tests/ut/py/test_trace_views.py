# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Standalone Host and device views preserve event identity and relative timing."""

from typing import Any

import pytest

from simpler_setup.tools.trace_views import split_trace_views


def document() -> dict[str, Any]:
    return dict(
        metadata=dict(
            runtime="host_build_graph",
            timeline_origin_ns=1000000,
            graph_scheduler=dict(instances=[dict(first_start_us=205, preparation_to_execution_us=3)]),
            host_async=dict(runs=[dict(os_pid=9, host_invocation=70, start_ns=1100000, end_ns=1400000)]),
        ),
        traceEvents=[
            dict(ph="M", pid=1, tid=10, name="thread_name", args=dict(name="host")),
            dict(ph="M", pid=2, tid=20, name="thread_name", args=dict(name="sched")),
            dict(ph="X", pid=1, tid=10, ts=100, dur=10, name="node.graph_build", args=dict(run_id=7)),
            dict(ph="X", pid=1, tid=10, ts=112, dur=3, name="chip.run.host_phase.graph_submit", args=dict(run_id=7)),
            dict(
                ph="X",
                pid=2,
                tid=20,
                ts=200,
                dur=10,
                name="Graph Init",
                args=dict(first_start_us=205, preparation_to_execution_us=3),
            ),
            dict(ph="i", s="t", pid=2, tid=21, ts=205, name="First Start", args=dict(execution_sequence=2)),
            dict(ph="s", pid=1, tid=10, ts=110, id=1, name="cross"),
            dict(ph="f", pid=2, tid=20, ts=201, id=1, name="cross"),
            dict(ph="s", pid=3, tid=30, ts=202, id=2, name="device"),
            dict(ph="f", pid=4, tid=40, ts=206, id=2, name="device"),
        ],
    )


def test_split_rebases_each_view_and_removes_only_cross_view_flow():
    source = document()
    host, device = split_trace_views(source)
    assert {e["pid"] for e in host["traceEvents"]} == {1}
    assert {e["pid"] for e in device["traceEvents"]} == {2, 3, 4}
    assert not any(e.get("name") == "cross" for doc in [host, device] for e in doc["traceEvents"])
    assert [e["ph"] for e in device["traceEvents"] if e.get("id") == 2] == ["s", "f"]
    h = next(e for e in host["traceEvents"] if e.get("name") == "node.graph_build")
    d = next(e for e in device["traceEvents"] if e.get("ph") == "X")
    assert h["ts"] == 0 and h["dur"] == 10 and h["args"]["run_id"] == 7
    assert d["ts"] == 0 and d["args"]["first_start_us"] == 5 and d["args"]["preparation_to_execution_us"] == 3
    assert device["metadata"]["graph_scheduler"]["instances"][0]["first_start_us"] == 5
    assert source["traceEvents"][4]["ts"] == 200
    assert host["metadata"]["host_async"]["runs"][0]["start_ns"] == 1100000
    assert host["metadata"]["timeline_origin_ns"] == 1100000
    assert "graph_scheduler" not in host["metadata"] and "host_async" not in device["metadata"]
    assert host["metadata"]["split_view"]["pair_id"] == device["metadata"]["split_view"]["pair_id"]


def test_device_lifecycle_track_is_not_classified_as_host():
    source = document()
    source["traceEvents"].append(dict(ph="i", pid=6, tid=6000, ts=202, name="scheduler entry"))
    host, device = split_trace_views(source)
    assert not any(e.get("pid") == 6 for e in host["traceEvents"])
    assert any(e.get("pid") == 6 and e["ts"] == 2 for e in device["traceEvents"])


def test_host_view_uses_recorded_operations_and_real_thread_identity():
    source = document()
    source["metadata"]["host_orch"] = dict(
        passes=[
            dict(
                pid=9,
                inv=70,
                threads=[dict(tid=11, name="main"), dict(tid=12, name="hbg-recorder")],
                identity=dict(run_id=7),
                records=[
                    dict(phase="alloc_tensors", start_ns=1100000, end_ns=1102000, tid=11, detail=0),
                    dict(phase="graph_submit", start_ns=1110000, end_ns=1113000, tid=11, detail=24),
                    dict(phase="record_sub_task", start_ns=1111000, end_ns=1112000, tid=12, detail=3),
                ],
            )
        ]
    )
    host, chip = split_trace_views(source)
    work = [e for e in host["traceEvents"] if e.get("ph") == "X"]
    assert [e["name"] for e in work] == [
        "node.graph_build",
        "chip.run.host_phase.graph_submit",
        "alloc_tensors",
        "graph_submit",
        "record_sub_task",
    ]
    work = work[2:]
    assert [(e["ts"], e["dur"]) for e in work] == [(0, 2), (10, 3), (11, 1)]
    assert [e["args"]["os_tid"] for e in work] == [11, 11, 12]
    assert all(e["args"]["os_pid"] == 9 and e["args"]["host_invocation"] == 70 for e in work)
    assert not any(e.get("args", {}).get("os_pid") == 9 for e in chip["traceEvents"])
    assert any(e.get("name") == "device" and e.get("ph") == "f" for e in chip["traceEvents"])


@pytest.mark.parametrize("runtime,model", [("tensormap_and_ringbuffer", None), ("host_build_graph", "calendar")])
def test_split_rejects_other_process_role_contracts(runtime, model):
    source = document()
    source["metadata"].update(runtime=runtime, scheduler_model=model)
    with pytest.raises(ValueError, match="A3 HBG"):
        split_trace_views(source)


def test_host_pass_without_clock_origin_preserves_input_views():
    source = document()
    source["metadata"].pop("timeline_origin_ns")
    source["metadata"]["host_orch"] = dict(
        passes=[
            dict(
                pid=9, inv=70, records=[dict(phase="alloc_tensors", start_ns=1100000, end_ns=1102000, tid=11, detail=0)]
            )
        ]
    )
    host, chip = split_trace_views(source)
    assert any(e.get("name") == "node.graph_build" for e in host["traceEvents"])
    assert min(e["ts"] for e in chip["traceEvents"] if "ts" in e) == 0


def test_matching_host_projection_is_replaced_once_and_unmatched_flows_survive():
    source = document()
    source["metadata"]["host_orch"] = dict(
        passes=[
            dict(
                pid=9,
                inv=70,
                identity=dict(run_id=7),
                records=[dict(phase="graph_submit", start_ns=1112000, end_ns=1115000, tid=11, detail=24)],
            )
        ]
    )
    source["traceEvents"].extend(
        [
            dict(ph="s", pid=1, tid=10, ts=105, id=90, name="host flow"),
            dict(ph="f", pid=1, tid=10, ts=114, id=90, name="host flow"),
            dict(ph="X", pid=1, tid=41, ts=120, dur=2, name="upload", args=dict(run_id=8)),
            dict(ph="M", pid=1, tid=41, name="thread_name", args=dict(name="upload thread")),
        ]
    )
    host, _ = split_trace_views(source)
    work = [e for e in host["traceEvents"] if e.get("ph") == "X"]
    assert [e["name"] for e in work] == ["node.graph_build", "graph_submit", "upload"]
    assert work[1]["args"]["os_tid"] == 11
    assert [e["ph"] for e in host["traceEvents"] if e.get("id") == 90] == ["s", "f"]
    assert any(e.get("tid") == 41 and e.get("name") == "thread_name" for e in host["traceEvents"])


def test_host_detail_does_not_replace_foreign_identity_or_reuse_an_input_track():
    source = document()
    source["traceEvents"][3]["args"].update(os_pid=99, run_id=8)
    source["traceEvents"].append(dict(ph="X", pid=1, tid=100000, ts=120, dur=2, name="other", args={}))
    source["metadata"]["host_orch"] = dict(
        passes=[
            dict(
                pid=9,
                inv=70,
                identity=dict(run_id=7),
                records=[dict(phase="graph_submit", start_ns=1112000, end_ns=1115000, tid=11, detail=24)],
            )
        ]
    )
    host, _ = split_trace_views(source)
    work = [e for e in host["traceEvents"] if e.get("ph") == "X"]
    original = next(e for e in work if e["name"] == "chip.run.host_phase.graph_submit")
    detail = next(e for e in work if e["name"] == "graph_submit")
    assert original["args"]["os_pid"] == 99 and original["args"]["run_id"] == 8
    assert detail["args"]["os_pid"] == 9 and detail["tid"] != 100000
    assert source["traceEvents"][3]["name"] == "chip.run.host_phase.graph_submit"


def _graph_submit_source():
    source = document()
    source["metadata"]["host_orch"] = dict(
        passes=[
            dict(
                pid=9,
                inv=70,
                identity=dict(run_id=7, slot_id=5),
                records=[dict(phase="graph_submit", start_ns=1112000, end_ns=1115000, tid=11, detail=24)],
            )
        ]
    )
    return source


def test_conflicting_slot_keeps_both_host_operations():
    source = _graph_submit_source()
    source["traceEvents"][3]["args"]["slot_id"] = 0
    host, _ = split_trace_views(source)
    assert {(e["name"], e["args"]["slot_id"]) for e in host["traceEvents"] if "slot_id" in e.get("args", {})} == {
        ("chip.run.host_phase.graph_submit", 0),
        ("graph_submit", 5),
    }


@pytest.mark.parametrize("tracks", [(10, 11), (11, 10)])
def test_two_compatible_projections_keep_the_measured_actor_separate(tracks):
    source = _graph_submit_source()
    projection = source["traceEvents"][3]
    projection["tid"] = tracks[0]
    source["traceEvents"].append(dict(projection, tid=tracks[1]))
    host, _ = split_trace_views(source)
    work = [e for e in host["traceEvents"] if e.get("name") == projection["name"]]
    assert {e["tid"] for e in work} == {10, 11}
    assert all("os_tid" not in e["args"] for e in work)
    (measured,) = [e for e in host["traceEvents"] if e["name"] == "graph_submit"]
    assert measured["args"]["os_tid"] == 11 and measured["tid"] not in tracks


def test_host_merge_preserves_annotations_and_fills_unknown_identity():
    source = _graph_submit_source()
    source["traceEvents"][3]["args"].update(os_tid=None, step_id=42, buffer_slot=0, breakdown=False)
    host, _ = split_trace_views(source)
    (event,) = [e for e in host["traceEvents"] if e["name"] == "graph_submit"]
    assert event["tid"] == 10
    assert tuple(event["args"][k] for k in ("os_tid", "step_id", "buffer_slot", "breakdown")) == (11, 42, 0, False)


def test_only_recorded_slot_launches_get_tracks_per_process():
    source = document()
    points = [
        dict(name="dispatch", ts_ns=1100000 + 1000 * i, args=dict(os_pid=pid, slot_id=slot, run_id=i))
        for i, (pid, slot) in enumerate([(2, 7), (2, 0), (2, 7), (3, 7)])
    ]
    source["metadata"]["host_orch"] = dict(point_timestamps=points)
    host, chip = split_trace_views(source)
    marks = [e for e in host["traceEvents"] if e.get("cat") == "host_slot"]
    assert [(e["ph"], e["ts"], e["args"]["run_id"]) for e in marks] == [("i", i, i) for i in range(4)]
    assert len({e["tid"] for e in marks}) == 3 and marks[0]["tid"] == marks[2]["tid"]
    assert {e["args"]["name"] for e in host["traceEvents"] if e["name"] == "thread_name"} == {
        "host",
        "Host PID 2 / Slot 0",
        "Host PID 2 / Slot 7",
        "Host PID 3 / Slot 7",
    }
    assert all(e["pid"] == 1 and e["tid"] != 10 and "dur" not in e for e in marks)
    assert all(e.get("cat") != "host_slot" for e in chip["traceEvents"])
