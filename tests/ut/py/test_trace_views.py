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
            host_async=dict(runs=[dict(run_epoch=7, start_ns=1100000, end_ns=1400000)]),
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
            dict(ph="i", s="t", pid=2, tid=21, ts=205, name="First Start", args=dict(run_epoch=7)),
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


@pytest.mark.parametrize("runtime,model", [("tensormap_and_ringbuffer", None), ("host_build_graph", "calendar")])
def test_split_rejects_other_process_role_contracts(runtime, model):
    source = document()
    source["metadata"].update(runtime=runtime, scheduler_model=model)
    with pytest.raises(ValueError, match="A3 HBG"):
        split_trace_views(source)
