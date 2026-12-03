# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph details share scheduler tracks and preserve other device views."""

from _capture_builder import sched_record
from _task_ids import hbg_sub_task

from simpler_setup.tools import swimlane_converter as sc


def test_initialization_details_share_graph_identity_and_enclose_recorded_intervals():
    phases = [
        [],
        [],
        [],
        [],
        [
            sched_record(phase="graph_shell_init", task_id=24, start=10, end=10.5, tasks_processed=0, run_epoch=7),
            sched_record(phase="graph_topology_init", task_id=24, start=10.6, end=14, tasks_processed=229, run_epoch=7),
            sched_record(phase="graph_localize", task_id=24, start=10, end=13.9, tasks_processed=229, run_epoch=7),
            sched_record(phase="graph_prepare", task_id=24, start=15, end=20, tasks_processed=4, run_epoch=7),
        ],
    ]
    trace = sc.generate_chrome_trace_json([], None, scheduler_phases=phases, runtime_name="host_build_graph")
    init = [
        e for e in trace["traceEvents"] if e.get("args", {}).get("stage") in {"localize", "shell_init", "topology_init"}
    ]
    assert {e["name"] for e in init} == {
        "G0 / t24 Graph Init",
        "G0 / t24 Shell Init",
        "G0 / t24 Topology Init",
    }
    assert all(e["tid"] == 30040 and e["args"]["run_epoch"] == 7 and e["args"]["outer_task_id"] == 24 for e in init)
    parent = next(e for e in init if e["args"]["stage"] == "localize")
    assert parent["ts"] == 10 and parent["dur"] == 4
    assert parent["args"]["recorded_localize_duration_us"] == 3.9000000000000004
    assert "not additive" in parent["args"]["interval_meaning"]
    children = {e["args"]["phase"]: (e["ts"], e["dur"]) for e in init if e["args"]["stage"] != "localize"}
    assert children == {"graph_shell_init": (10, 0.5), "graph_topology_init": (10.6, 3.4000000000000004)}
    assert not any(e.get("name", "").startswith("graph_shell_init(") for e in trace["traceEvents"])
    assert any(e.get("args", {}).get("name") == "Sched_4 / M: Graph preparation" for e in trace["traceEvents"])


def test_converter_places_lifecycle_on_existing_scheduler_with_or_without_host():
    phases = [
        [],
        [],
        [],
        [sched_record(phase="graph_complete", task_id=3, start=12, end=13)],
        [
            sched_record(phase="graph_prepare", task_id=3, start=1, end=3, tasks_processed=1),
            sched_record(phase="graph_publish", task_id=3, start=2, end=2.5, tasks_processed=1),
        ],
    ]
    task = dict(
        task_id=hbg_sub_task(3, 0),
        run_epoch=0,
        func_id=1,
        core_id=0,
        core_type="aic",
        start_time_us=4,
        end_time_us=10,
        duration_us=6,
        dispatch_time_us=3.5,
        finish_time_us=11,
    )
    for host in [None, dict(passes=[])]:
        trace = sc.generate_chrome_trace_json(
            [task], None, scheduler_phases=phases, runtime_name="host_build_graph", host_context=host
        )
        assert not any(e.get("pid") == 5 for e in trace["traceEvents"])
        graph = [e for e in trace["traceEvents"] if e.get("args", {}).get("stage")]
        assert any(e["tid"] == 30040 and e["args"]["stage"] == "prepare_context" for e in graph)
        assert not any(e["args"]["stage"] in ["prepare_batch", "publish"] for e in graph)
        assert any(e["tid"] == 30042 and e["args"]["stage"] == "completion" for e in graph)
        assert len([e for e in trace["traceEvents"] if e.get("pid") == 4 and e.get("ph") == "X"]) == 1


def test_graph_execution_boundaries_use_physical_kernel_times_and_actual_core_tracks():
    phases = [
        [
            sched_record(phase="graph_external_ready", task_id=3, start=2, end=2.1),
            sched_record(phase="graph_complete", task_id=3, start=14, end=15),
        ]
    ]
    tasks = [
        dict(
            task_id=hbg_sub_task(3, i),
            run_epoch=0,
            func_id=1,
            core_id=i,
            core_type="aic",
            start_time_us=start,
            end_time_us=end,
            duration_us=end - start,
            dispatch_time_us=start - 1,
            finish_time_us=end + 1,
        )
        for i, start, end in [(0, 5, 8), (1, 6, 13)]
    ]
    trace = sc.generate_chrome_trace_json(tasks, None, scheduler_phases=phases, runtime_name="host_build_graph")
    milestones = [e for e in trace["traceEvents"] if e.get("cat") == "graph_milestone"]
    assert [(e["args"]["milestone"], e["ts"]) for e in milestones] == [("first_start", 5), ("last_end", 13)]
    worker_lanes = {
        e["args"]["taskId"]: e["tid"] for e in trace["traceEvents"] if e.get("pid") == 4 and e.get("ph") == "X"
    }
    assert {e["pid"] for e in milestones} == {2}
    assert {e["tid"] for e in milestones} == {30001}
    assert milestones[0]["args"]["source_track"] == worker_lanes[tasks[0]["task_id"]]
    assert milestones[1]["args"]["source_track"] == worker_lanes[tasks[1]["task_id"]]
    boundary = {
        e["args"]["stage"]: e
        for e in trace["traceEvents"]
        if e.get("args", {}).get("stage") in ["release", "completion"]
    }
    assert boundary["release"]["ph"] == "i" and boundary["release"]["s"] == "t"
    assert "dur" not in boundary["release"]
    assert abs(boundary["release"]["args"]["recorded_marker_duration_us"] - 0.1) < 1e-9
    assert boundary["release"]["ts"] == 2
    assert boundary["release"]["tid"] == 30001 and boundary["release"]["args"]["scheduler_thread"] == 0
    assert boundary["completion"]["tid"] == 30002 and boundary["completion"]["args"]["scheduler_thread"] == 0
    assert (
        len(
            [
                e
                for e in trace["traceEvents"]
                if e.get("name") == "thread_name" and "logical summary" in e["args"].get("name", "")
            ]
        )
        == 2
    )
    assert not any(e.get("cat") == "graph_milestone" and e.get("pid") == 4 for e in trace["traceEvents"])
    instance = trace["metadata"]["graph_scheduler"]["instances"][0]
    assert instance["dependencies_ready_us"] == 2
    assert instance["first_start_us"] == 5 and instance["last_end_us"] == 13
    assert instance["graph_finish_start_us"] == 14 and instance["graph_finish_end_us"] == 15
    assert instance["first_runnable_us"] is None
    assert instance["ready_to_first_start_us"] == 3
    assert instance["last_end_to_finish_us"] == 1
    assert not any(e.get("pid") == 5 or e.get("ph") in ["s", "t", "f"] for e in milestones)
