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
import importlib
import json
import sys

import pytest

from simpler_setup.tools.host_correlation import correlate_host_steps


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
                        run_epoch=7,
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
                run_epoch=7,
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


@pytest.mark.parametrize("module_name", ["host_correlation", "host_flows", "host_trace"])
@pytest.mark.parametrize("failure", ["write", "close"])
def test_output_failure_removes_only_the_new_file(tmp_path, monkeypatch, module_name, failure):
    module = importlib.import_module("simpler_setup.tools." + module_name)
    source = tmp_path / "input.json"
    source.write_text(json.dumps(dict(traceEvents=[], metadata={})))
    if module_name == "host_trace":
        source.write_text("[STRACE] v=1 pid=10 tid=11 inv=1 hid=0 depth=0 name=engine.dispatch ts=1 dur=10\n")
    evidence = tmp_path / "records.jsonl"
    evidence.write_text("")
    target = tmp_path / "output.json"
    argv = [module_name, str(source), "-o", str(target)]
    if module_name == "host_correlation":
        argv += ["--records", str(evidence)]
    monkeypatch.setattr(sys, "argv", argv)
    original_open = type(target).open

    class FailingFile:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def write(self, text):
            self.stream.write(text)
            if failure == "write":
                raise OSError("injected write failure")

        def __exit__(self, *args):
            self.stream.close()
            if failure == "close":
                raise OSError("injected close failure")

    def open_output(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return FailingFile(stream) if path == target and args == ("x",) else stream

    monkeypatch.setattr(type(target), "open", open_output)
    with pytest.raises(OSError, match="injected"):
        module.main()
    assert not target.exists()
    target.write_text("existing output")
    with pytest.raises(FileExistsError):
        module.main()
    assert target.read_text() == "existing output"


def test_withdrawn_mapping_cannot_regenerate_step_to_runtime_flows():
    source = dict(
        traceEvents=[
            block(10, 11, "engine.dispatch", 1, 1, step=685),
            block(20, 21, "node.graph_build", 3, 1, run_id=718),
        ],
        metadata={},
    )
    flows = importlib.import_module("simpler_setup.tools.host_flows")
    correlated = correlate_host_steps(source, records())
    assert any(
        e["relation"] == "Serving step to runtime submit"
        for e in flows.add_host_flows(correlated)["metadata"]["host_flows"]["edges"]
    )
    withdrawn = correlate_host_steps(correlated, [])
    assert not flows.add_host_flows(withdrawn)["metadata"]["host_flows"]["edges"]


def test_standalone_recorrelation_withdraws_all_derived_navigation(tmp_path, monkeypatch):
    flows = importlib.import_module("simpler_setup.tools.host_flows")
    module = importlib.import_module("simpler_setup.tools.host_correlation")
    source = dict(
        traceEvents=[
            block(10, 11, "engine.dispatch", 1, 1, step=685),
            block(20, 21, "node.graph_build", 3, 1, run_id=718),
            block(10, 11, "engine.await_apply", 4, 100, step=685),
            block(20, 21, "node.complete", 90, 1, run_id=718),
        ],
        metadata={},
    )
    trace = flows.add_host_flows(correlate_host_steps(source, records()))
    path = tmp_path / "input.json"
    path.write_text(json.dumps(trace))
    evidence = tmp_path / "empty.jsonl"
    evidence.write_text("")
    target = tmp_path / "output.json"
    monkeypatch.setattr(sys, "argv", ["correlate", str(path), "--records", str(evidence), "-o", str(target)])
    module.main()
    result = json.loads(target.read_text())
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
