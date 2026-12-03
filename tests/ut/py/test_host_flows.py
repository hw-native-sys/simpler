# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host links use recorded identity and bind to existing blocks."""

import copy

from simpler_setup.tools.host_flows import add_host_flows


def bar(pid, tid, name, start, dur, **args):
    return dict(
        ph="X",
        pid=pid,
        tid=tid,
        cat="host_operation",
        name=name,
        ts=start,
        dur=dur,
        args=dict(os_pid=pid, os_tid=tid, source_event_name=name, run_id=7, **args),
    )


def test_same_dispatch_links_across_processes_and_keeps_input_immutable():
    source = dict(
        traceEvents=[
            bar(10, 11, "node.submit", 1, 1, dispatch_id=8),
            bar(10, 12, "node.dispatch", 3, 1, dispatch_id=8, slot_id=0, generation=2),
            bar(10, 12, "node.activate", 5, 1, dispatch_id=8, slot_id=0, generation=2),
            bar(20, 21, "chip.run.bind", 7, 2, dispatch_id=8, slot_id=0, generation=2, run_epoch=9, host_invocation=9),
        ],
        metadata={},
    )
    saved = copy.deepcopy(source)
    trace = add_host_flows(source)
    flows = [e for e in trace["traceEvents"] if e["ph"] in {"s", "f"}]
    assert len(flows) >= 4
    pairs = {}
    for e in flows:
        pairs.setdefault(e["id"], []).append(e)
    assert all([e["ph"] for e in pair] == ["s", "f"] for pair in pairs.values())
    assert source == saved
    native = next(e for e in trace["traceEvents"] if e.get("name") == "chip.run.bind")
    assert native["args"]["incoming_dependencies"]


def test_same_run_number_in_another_process_is_not_a_dispatch_match():
    source = dict(
        traceEvents=[
            bar(10, 11, "node.activate", 1, 1, dispatch_id=8, slot_id=0, generation=2),
            bar(20, 21, "chip.run.bind", 3, 1, dispatch_id=9, slot_id=0, generation=2, run_epoch=9, host_invocation=9),
        ],
        metadata={},
    )
    trace = add_host_flows(source)
    assert not any(e["ph"] in {"s", "f"} for e in trace["traceEvents"])


def test_each_flow_endpoint_is_inside_its_named_block():
    source = dict(
        traceEvents=[
            bar(10, 11, "parent", 0, 10, track_kind="OS thread"),
            bar(10, 11, "child", 2, 3, track_kind="OS thread"),
            bar(10, 11, "next", 11, 2, track_kind="OS thread"),
        ],
        metadata={},
    )
    trace = add_host_flows(source)
    blocks = {e["id"]: e for e in trace["traceEvents"] if e["ph"] == "X"}
    endpoints = [e for e in trace["traceEvents"] if e["ph"] in {"s", "f"}]
    assert endpoints
    for event in endpoints:
        block = blocks[event["bind_id"]]
        assert block["ts"] <= event["ts"] < block["ts"] + block["dur"]
        assert event["pid"] == block["pid"] and event["tid"] == block["tid"]
    assert [(e["ts"], e["dur"]) for e in blocks.values()] == [(0, 10), (2, 3), (11, 2)]


def test_duplicate_parent_dispatch_is_not_guessed():
    source = dict(
        traceEvents=[
            bar(10, 11, "node.dispatch", 1, 1, dispatch_id=8, slot_id=0, generation=2),
            bar(11, 12, "node.dispatch", 1, 1, dispatch_id=8, slot_id=0, generation=2),
            bar(10, 11, "node.activate", 3, 1, dispatch_id=8, slot_id=0, generation=2),
            bar(20, 21, "chip.run.bind", 5, 1, dispatch_id=8, slot_id=0, generation=2, run_epoch=9, host_invocation=9),
        ],
        metadata={},
    )
    trace = add_host_flows(source)
    assert not trace["metadata"]["host_flows"]["edges"]


def test_explicit_step_mapping_connects_engine_submit_and_completion_wait_tail():
    def correlated(event):
        event["args"].update(step_id=685, correlated_run_id=718, correlation_session_id="a")
        return event

    source = dict(
        traceEvents=[
            correlated(bar(10, 11, "engine.dispatch", 1, 1)),
            correlated(bar(20, 21, "node.graph_build", 3, 1)),
            correlated(bar(10, 11, "engine.await_apply", 4, 100)),
            correlated(bar(20, 22, "node.complete", 90, 1)),
        ],
        metadata={},
    )
    trace = add_host_flows(source)
    relations = {edge["relation"] for edge in trace["metadata"]["host_flows"]["edges"]}
    assert "Serving step to runtime submit" in relations
    assert "runtime completion to Engine result" in relations
    tail = next(
        e for e in trace["traceEvents"] if e["ph"] == "f" and e["name"] == "runtime completion to Engine result"
    )
    assert 90 < tail["ts"] < 104
    observation = next(e for e in trace["traceEvents"] if e.get("cat") == "host_result_observation")
    assert observation["ts"] == 91 and observation["dur"] == 13
    assert observation["args"]["track_kind"] == "elapsed observation"
    assert add_host_flows(trace) == trace
    timed = [e["ts"] for e in trace["traceEvents"] if "ts" in e]
    assert timed == sorted(timed)


def test_equal_start_dependencies_serialize_source_before_target():
    def correlated(event):
        event["args"].update(step_id=685, correlated_run_id=718, correlation_session_id="a")
        return event

    trace = add_host_flows(
        dict(
            traceEvents=[
                correlated(bar(10, 11, "engine.dispatch", 1, 1)),
                correlated(bar(20, 21, "node.graph_build", 1, 100)),
            ],
            metadata={},
        )
    )
    endpoints = [e["ph"] for e in trace["traceEvents"] if e.get("cat") == "host_flow"]
    assert endpoints == ["s", "f"]


def test_crossing_physical_intervals_keep_blocks_and_omit_ambiguous_flow_bindings():
    events = [
        bar(10, 11, "outer", 0, 10, track_kind="OS thread"),
        bar(10, 11, "crossing", 5, 10, track_kind="OS thread"),
    ]
    trace = add_host_flows(dict(traceEvents=events, metadata={}))
    assert len([e for e in trace["traceEvents"] if e.get("ph") == "X"]) == 2
    assert trace["metadata"]["host_flows"]["ambiguous_tracks"] == [[10, 11]]
    assert not trace["metadata"]["host_flows"]["edges"]


def test_reused_native_dispatch_identity_in_two_children_is_not_guessed():
    identity = dict(dispatch_id=8, slot_id=0, generation=2, run_epoch=9, host_invocation=9)
    trace = add_host_flows(
        dict(
            traceEvents=[
                bar(10, 11, "node.dispatch", 1, 1, dispatch_id=8, slot_id=0, generation=2),
                bar(10, 11, "node.activate", 3, 1, dispatch_id=8, slot_id=0, generation=2),
                bar(20, 21, "chip.run.bind", 5, 1, **identity),
                bar(30, 31, "chip.run.bind", 5, 1, **identity),
            ],
            metadata={},
        )
    )
    assert not trace["metadata"]["host_flows"]["edges"]


def test_thread_order_and_context_are_scoped_to_complete_native_identity():
    identity = dict(dispatch_id=8, slot_id=0, generation=2, run_epoch=9, host_invocation=9, track_kind="OS thread")
    other = dict(identity, run_epoch=10, host_invocation=10)
    trace = add_host_flows(
        dict(
            traceEvents=[
                bar(20, 21, "prepare", 1, 4, **identity),
                bar(20, 21, "child", 2, 1, **identity),
                bar(20, 21, "next", 6, 1, **identity),
                bar(20, 21, "other invocation", 8, 1, **other),
            ],
            metadata={},
        )
    )
    blocks = {e["id"]: e["name"] for e in trace["traceEvents"] if e.get("ph") == "X"}
    edges = trace["metadata"]["host_flows"]["edges"]
    assert {(blocks[e["source"]], blocks[e["target"]]) for e in edges} == {("prepare", "child"), ("prepare", "next")}


def test_external_producer_identity_cannot_join_native_thread_order():
    trace = add_host_flows(
        dict(
            traceEvents=[
                bar(20, 21, "ext.other.cache", 1, 1, track_kind="OS thread"),
                bar(20, 21, "node.graph_build", 3, 1, track_kind="OS thread"),
            ],
            metadata={},
        )
    )
    assert not trace["metadata"]["host_flows"]["edges"]


def test_equal_intervals_do_not_imply_call_nesting_in_either_input_order():
    blocks = [bar(20, 21, "one", 1, 3, track_kind="OS thread"), bar(20, 21, "two", 1, 3, track_kind="OS thread")]
    for events in (blocks, list(reversed(blocks))):
        trace = add_host_flows(dict(traceEvents=events, metadata={}))
        assert not trace["metadata"]["host_flows"]["edges"]


def test_multi_dispatch_run_matches_each_activation_before_requiring_uniqueness():
    events = []
    for dispatch, start in [(8, 1), (9, 10)]:
        shared = dict(
            dispatch_id=dispatch, slot_id=0, generation=dispatch, task_slot=dispatch, group_index=0, worker_id=0
        )
        events += [
            bar(10, 11, "node.submit", start, 1, task_slot=dispatch, group_index=0),
            bar(10, 12, "node.dispatch", start + 2, 1, **shared),
            bar(10, 12, "node.activate", start + 4, 1, **shared),
            bar(20, 21, "chip.run.bind", start + 6, 1, run_epoch=dispatch, host_invocation=dispatch, **shared),
        ]
    trace = add_host_flows(dict(traceEvents=events, metadata={}))
    edges = trace["metadata"]["host_flows"]["edges"]
    assert sum(e["relation"] == "activation to native prepare" for e in edges) == 2
    assert sum(e["relation"] == "submit to dispatch" for e in edges) == 2
