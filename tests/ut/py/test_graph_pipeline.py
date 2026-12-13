# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph lifecycle intervals belong to their physical scheduler actor."""

from simpler_setup.tools.hbg.graph_scheduler import integrate_graph_scheduler
from simpler_setup.tools.hbg.task_id import TaskId


def phase(name, outer, start, end, count=0, sequence=1):
    return dict(
        phase=name,
        task_id=outer,
        execution_sequence=sequence,
        start_time_us=start,
        end_time_us=end,
        tasks_processed=count,
    )


def integrate(phases, tasks=(), events=()):
    trace = dict(traceEvents=list(events))
    return integrate_graph_scheduler(trace, phases, tasks, tid_for_thread=lambda t: 30000 + t * 10)


def test_preparation_context_keeps_batch_statistics_without_detailed_rows():
    phases = [
        [],
        [],
        [],
        [phase("graph_complete", 24, 12, 13), phase("graph_external_ready", 27, 12.5, 12.6)],
        [
            phase("graph_prepare", 24, 2, 5, 4),
            phase("graph_publish", 24, 3, 4, 4),
            phase("graph_prepare", 24, 6, 8, 4),
            phase("graph_publish", 24, 7, 7.5, 4),
        ],
    ]
    old = [
        dict(
            ph="X",
            pid=2,
            tid=30040,
            ts=2,
            dur=3,
            name="graph_prepare(4)",
            args=dict(phase="graph_prepare", execution_sequence=1),
        )
    ]
    trace = integrate(phases, events=old)
    events = trace["traceEvents"]
    by_stage = {}
    for e in events:
        if e.get("ph") in ["X", "i"]:
            by_stage.setdefault(e["args"]["stage"], []).append(e)
    assert "prepare_batch" not in by_stage and "publish" not in by_stage
    assert [(e["ts"], e["dur"]) for e in by_stage["prepare_context"]] == [(2, 6)]
    assert by_stage["prepare_context"][0]["tid"] == 30040
    assert by_stage["completion"][0]["tid"] == 30042
    assert by_stage["release"][0]["tid"] == 30041
    assert by_stage["completion"][0]["args"]["scheduler_thread"] == 3
    args = by_stage["prepare_context"][0]["args"]
    assert args["preparation_slice_count"] == 2
    assert args["recorded_prepare_phase_sum_us"] == 5
    assert args["publication_slice_count"] == 2
    assert args["recorded_publish_phase_sum_us"] == 1.5
    assert not any(e.get("pid") == 5 for e in events)
    assert sum(e.get("name") == "thread_name" for e in events) == 2


def test_initialization_uses_recorded_thread_and_control_only_graph_retains_identity():
    trace = integrate([[phase("graph_localize", 7, 1, 2, 3)], [], [phase("graph_complete", 7, 3, 4, 3)]])
    stages = {e["args"]["stage"]: e for e in trace["traceEvents"] if e.get("ph") == "X"}
    assert stages["localize"]["tid"] == 30000
    assert stages["completion"]["tid"] == 30002
    assert stages["completion"]["args"]["outer_task_id"] == 7
    assert stages["completion"]["args"]["physical_record_count"] == 0


def test_initialization_precedes_preparation_and_has_no_queue_wait():
    trace = integrate([[phase("graph_localize", 7, 1, 2, 3), phase("graph_prepare", 7, 5, 6, 3)]])
    instance = trace["metadata"]["graph_scheduler"]["instances"][0]
    assert instance["initialization_start_us"] == 1
    assert instance["initialization_end_us"] == 2
    assert instance["first_preparation_us"] == 1
    assert instance["first_prepare_us"] == 5
    assert "queue_wait_start_us" not in instance and "queue_wait_us" not in instance


def test_cross_sequence_identity_and_execution_order_are_preserved_in_details():
    tasks = [
        dict(
            task_id=TaskId.make_sub_task(3, 0).raw,
            execution_sequence=sequence,
            start_time_us=start,
            end_time_us=start + 1,
        )
        for sequence, start in [(1, 3), (2, 13)]
    ]
    trace = integrate([[phase("graph_prepare", 3, 1, 2, 1), phase("graph_prepare", 3, 11, 12, 1, sequence=2)]], tasks)
    instances = trace["metadata"]["graph_scheduler"]["instances"]
    assert [e["execution_sequence"] for e in instances] == [1, 2]
    assert [e["preparation_to_execution_us"] for e in instances] == [1, 1]
    assert all(e["pid"] == 2 for e in trace["traceEvents"])


def test_thread_handoffs_do_not_make_a_single_envelope_across_actors():
    trace = integrate([[phase("graph_prepare", 3, 1, 2, 1)], [phase("graph_prepare", 3, 3, 4, 1)]])
    context = [e for e in trace["traceEvents"] if e["args"]["stage"] == "prepare_context"]
    assert {(e["tid"], e["ts"], e["dur"]) for e in context} == {(30000, 1, 1), (30010, 3, 1)}


def test_zero_duration_release_is_a_detail_and_foreign_ids_do_not_alias_graphs():
    trace = integrate([[phase("graph_external_ready", 3, 1, 1), phase("graph_prepare", (1 << 32) | 3, 2, 3)]])
    release = [e for e in trace["traceEvents"] if e.get("ph") == "i"]
    assert len(release) == 1 and release[0]["ts"] == 1
    assert release[0]["args"]["recorded_marker_duration_us"] == 0
    assert trace["metadata"]["graph_scheduler"]["instances"][0]["external_ready_us"] == 1


def test_interleaved_graphs_split_context_at_owner_changes_on_one_thread():
    trace = integrate(
        [[phase("graph_prepare", 3, 1, 2), phase("graph_prepare", 7, 3, 4), phase("graph_prepare", 3, 5, 6)]]
    )
    contexts = [e for e in trace["traceEvents"] if e["args"]["stage"] == "prepare_context"]
    assert [(e["args"]["outer_task_id"], e["ts"], e["dur"]) for e in contexts] == [(3, 1, 1), (7, 3, 1), (3, 5, 1)]


def test_summary_follows_materializer_and_preserves_existing_scheduler_sublanes():
    old = [dict(ph="M", pid=2, tid=30021, name="thread_name", args=dict(name="Resolve_2"))]
    trace = integrate([[], [phase("graph_complete", 3, 4, 5)], [phase("graph_prepare", 3, 1, 2)], []], events=old)
    display = trace["metadata"]["graph_scheduler"]["lifecycle_display"]
    assert display["parent_track"] == 30020
    assert display["tracks"] == [30022, 30023]
    assert any(e.get("tid") == 30021 and e.get("args", {}).get("name") == "Resolve_2" for e in trace["traceEvents"])


def test_publication_statistics_respect_burst_boundaries_threads_and_sequences():
    trace = integrate(
        [
            [
                phase("graph_prepare", 3, 1, 3),
                phase("graph_prepare", 7, 3, 4),
                phase("graph_prepare", 3, 5, 7),
                phase("graph_publish", 3, 0.5, 0.75),
                phase("graph_publish", 3, 1, 1.25),
                phase("graph_publish", 3, 1, 1.5),
                phase("graph_publish", 3, 3, 3.5),
                phase("graph_publish", 3, 5, 5.25),
                phase("graph_publish", 3, 7, 7.5),
                phase("graph_publish", 3, 1, 2, sequence=2),
            ],
            [phase("graph_publish", 3, 1, 2)],
        ]
    )
    contexts = [
        e
        for e in trace["traceEvents"]
        if e.get("args", {}).get("stage") == "prepare_context" and e["args"]["outer_task_id"] == 3
    ]
    assert [
        (e["ts"], e["dur"], e["args"]["publication_slice_count"], e["args"]["recorded_publish_phase_sum_us"])
        for e in contexts
    ] == [(1, 2, 2, 0.75), (5, 2, 1, 0.25)]
