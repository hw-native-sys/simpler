# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving step/run associations require explicit submit evidence."""

import copy

import pytest

from simpler_setup.tools.host_correlation import correlate_host_steps
from simpler_setup.tools.host_flows import add_host_flows


def block(pid, tid, name, start, dur, **args):
    return dict(
        ph="X",
        pid=pid,
        tid=tid,
        ts=start,
        dur=dur,
        name=name,
        cat="host_operation",
        args=dict(os_pid=pid, os_tid=tid, source_event_name=name, track_kind="OS thread", **args),
    )


def records():
    return [
        dict(record_kind="engine_step", session_id="a", engine_pid=10, step_id=685),
        dict(
            record_kind="step_run_submit",
            session_id="a",
            l3_pid=20,
            submit_tid=21,
            step_id=685,
            run_id=718,
            native_worker_namespace=99,
            pypto_dispatch_id=712,
            submit_start_ns=0,
            submit_end_ns=1,
            evidence="returned handle",
        ),
    ]


def test_identity_link_does_not_depend_on_timing_or_numeric_offsets():
    source = dict(
        metadata=dict(
            host_async=dict(
                runs=[
                    dict(
                        os_pid=30,
                        host_invocation=7,
                        run_id=718,
                        dispatch_id=9,
                        slot_id=0,
                        generation=1,
                        completion_pid=20,
                    )
                ]
            )
        ),
        traceEvents=[
            block(10, 11, "engine.command_build", 1, 1, step=685),
            block(10, 11, "engine.await_apply", 50, 20, step=685),
            block(20, 21, "node.graph_build", 100, 2, run_id=718),
            block(
                30,
                31,
                "chip.run.bind",
                200,
                2,
                run_id=718,
                dispatch_id=9,
                slot_id=0,
                generation=1,
                host_invocation=7,
            ),
        ],
    )
    original = copy.deepcopy(source)
    trace = correlate_host_steps(source, records())
    assert all("step685 / run718" in e["name"] for e in trace["traceEvents"])
    assert [e["ts"] for e in trace["traceEvents"]] == [1, 50, 100, 200]
    assert source == original


def test_conflicting_native_worker_identity_is_rejected():
    duplicate = copy.deepcopy(records()[1])
    duplicate["native_worker_namespace"] = 100
    with pytest.raises(ValueError, match="ambiguous"):
        correlate_host_steps(dict(traceEvents=[], metadata={}), records() + [duplicate])


def test_missing_submit_mapping_never_uses_nearby_event_time():
    source = dict(
        metadata={},
        traceEvents=[
            block(10, 11, "engine.await_apply", 1, 100, step=685),
            block(20, 21, "node.graph_build", 2, 1, run_id=718),
        ],
    )
    trace = correlate_host_steps(source, [])
    assert all(" / " not in e["name"] for e in trace["traceEvents"])


def test_one_step_can_record_multiple_runs_without_numeric_guessing():
    other = copy.deepcopy(records()[1])
    other.update(run_id=990, pypto_dispatch_id=800)
    source = dict(traceEvents=[block(10, 11, "engine.await_apply", 1, 100, step=685)], metadata={})
    trace = correlate_host_steps(source, records() + [other])
    assert trace["traceEvents"][0]["name"] == "step685 / run718,run990 engine.await_apply"
    assert correlate_host_steps(trace, records() + [other]) == trace


def test_engine_origins_in_different_sessions_cannot_share_an_event():
    other = copy.deepcopy(records())
    for record in other:
        record["session_id"] = "b"
    with pytest.raises(ValueError, match="ambiguous"):
        correlate_host_steps(
            dict(traceEvents=[block(10, 11, "wait", 1, 100, step=685)], metadata={}), records() + other
        )


def test_expanding_an_explicit_mapping_clears_the_singleton_run_attribute():
    source = dict(traceEvents=[block(10, 11, "wait", 1, 100, step=685)], metadata={})
    trace = correlate_host_steps(source, records())
    other = dict(records()[1], run_id=990, pypto_dispatch_id=800)
    expanded = correlate_host_steps(trace, records() + [other])
    assert expanded["traceEvents"][0]["args"]["correlated_run_ids"] == [718, 990]
    assert "correlated_run_id" not in expanded["traceEvents"][0]["args"]


@pytest.mark.parametrize("producer_step", [False, True])
def test_withdrawn_mapping_restores_labels_and_only_removes_added_step_identity(producer_step):
    attrs = dict(step_id=685) if producer_step else dict(run_id=718)
    event = block(10 if producer_step else 20, 21, "operation", 1, 10, **attrs)
    source = dict(traceEvents=[event], metadata={})
    correlated = correlate_host_steps(source, records())
    assert "step685 / run718" in correlated["traceEvents"][0]["name"]
    assert correlate_host_steps(correlated, records()) == correlated
    withdrawn = correlate_host_steps(correlated, [])
    assert withdrawn["traceEvents"] == source["traceEvents"]
    assert not withdrawn["metadata"]["step_run_correlation"]["mappings"]


def test_withdrawn_mapping_cannot_regenerate_step_to_runtime_flows():
    source = dict(
        traceEvents=[
            block(10, 11, "engine.dispatch", 1, 1, step=685),
            block(20, 21, "node.graph_build", 3, 1, run_id=718),
        ],
        metadata={},
    )
    correlated = correlate_host_steps(source, records())
    # A recorded step-to-run mapping supplies labels but does not imply a causal flow.
    assert not add_host_flows(correlated)["metadata"]["host_flows"]["edges"]
    withdrawn = correlate_host_steps(correlated, [])
    assert not add_host_flows(withdrawn)["metadata"]["host_flows"]["edges"]


def test_recorrelation_withdraws_all_derived_navigation():
    source = dict(
        traceEvents=[
            block(10, 11, "engine.dispatch", 1, 1, step=685),
            block(20, 21, "node.graph_build", 3, 1, run_id=718),
            block(10, 11, "engine.await_apply", 4, 100, step=685),
            block(20, 21, "node.complete", 90, 1, run_id=718),
        ],
        metadata={},
    )
    trace = add_host_flows(correlate_host_steps(source, records()))
    result = correlate_host_steps(trace, [])
    assert not any(e.get("cat") in ("host_flow", "host_result_observation") for e in result["traceEvents"])
    assert "host_flows" not in result["metadata"]
    assert all(
        not e.get("args", {}).get(field)
        for e in result["traceEvents"]
        for field in ("incoming_dependencies", "outgoing_dependencies", "correlated_run_ids")
    )


def test_external_producer_run_number_collision_is_not_a_native_identity():
    source = dict(
        traceEvents=[
            block(20, 21, "ext.other.cache", 1, 1, run_id=718),
            block(20, 21, "node.graph_build", 3, 1, run_id=718),
        ],
        metadata={},
    )
    trace = correlate_host_steps(source, records())
    assert trace["traceEvents"][0] == source["traceEvents"][0]
    assert trace["traceEvents"][1]["name"].startswith("step685 / run718")
