# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Producer declarations determine placement, nesting, and navigation."""

import copy

import pytest

from simpler_setup.tools.host_flows import add_host_flows
from simpler_setup.tools.host_trace import build_host_trace
from simpler_setup.tools.strace_timing import Span


def span(start, duration, attrs="", *, pid=12, tid=13, name="ext.example.unit"):
    return Span(pid, tid, 1, "0", 0, name, start, duration, attrs)


def blocks(trace):
    return [e for e in trace["traceEvents"] if e["ph"] in {"X", "i"}]


def test_declarations_are_independent_of_name_and_log_order():
    rows = [
        span(100, 10, "hb=Device_0:g1 ho=f1 hn=Submitter hz=Producer"),
        span(120, 20, "hb=Device_0:g2 ho=f2"),
        span(111, 150, "hf=f1 ho=x1", pid=23, tid=27),
        span(164, 30, "hf=f2 ho=x2", pid=23, tid=26),
        span(270, 5, "he=Device_0:g1 hf=x1", tid=14),
        span(210, 5, "he=Device_0:g2 hf=x2", tid=14),
    ]
    trace = build_host_trace(rows)
    assert build_host_trace(reversed(rows)) == trace
    bars = blocks(trace)
    flights = [b for b in bars if b["cat"] == "host_async_span"]
    assert len(flights) == 2
    assert {b["args"]["hi"]: b["dur"] for b in flights} == {"g1": 0.17, "g2": 0.09}
    assert len({b["tid"] for b in flights}) == 2
    assert all(b["tid"] > 27 and b["args"]["os_tid"] == 13 and b["args"]["end_tid"] == 14 for b in flights)
    assert {b["tid"] for b in bars if b not in flights} == {13, 14, 26, 27}
    assert {e["args"]["name"] for e in trace["traceEvents"] if e["name"] == "thread_name"} >= {
        "Device 0",
        "Device 0 / lane 2",
        "Submitter / TID 13",
    }
    edges = trace["metadata"]["host_flows"]
    assert {e["evidence"] for e in edges["edges"]} == {"x1", "x2", "f1", "f2"}
    assert not edges["omitted_edges"]
    renamed = build_host_trace(
        [span(s.ts, s.dur, s.attrs, pid=s.pid, tid=s.tid, name="some.renamed.operation") for s in rows]
    )
    assert [(b["pid"], b["tid"], b["ts"], b["dur"]) for b in blocks(renamed)] == [
        (b["pid"], b["tid"], b["ts"], b["dur"]) for b in bars
    ]


def test_reused_tokens_scoped_to_process_and_track():
    rows = []
    for pid in (1, 2):
        for op, track in enumerate(("copy", "work")):
            rows += [span(10, 0, f"hb={track}:1 hk=m", pid=pid), span(20 + op, 0, f"he={track}:1 hk=m", pid=pid)]
    trace = build_host_trace(rows)
    assert len(blocks(trace)) == 4
    assert {b["tid"] for b in blocks(trace)} == {14, 15, 16, 17}
    assert {b["args"]["ht"] for b in blocks(trace)} == {"work", "copy"}
    assert not trace["metadata"]["host_views"]["omitted_intervals"]


@pytest.mark.parametrize(
    "markers",
    [
        [(1, "hb=jobs:a")],
        [(1, "he=jobs:a")],
        [(1, "he=jobs:a"), (2, "hb=jobs:a")],
        [(1, "hb=jobs:a"), (2, "hb=jobs:a"), (3, "he=jobs:a")],
    ],
)
def test_missing_or_ambiguous_anchors_do_not_fabricate_intervals(markers):
    trace = build_host_trace([span(ts, 0, token + " hk=m") for ts, token in markers])
    assert not blocks(trace)
    assert len(trace["metadata"]["host_views"]["omitted_intervals"]) == 1


def test_physical_nested_scopes_keep_one_thread():
    trace = build_host_trace([span(10, 90), span(11, 11), span(12, 8), span(25, 12)])
    assert len(blocks(trace)) == 4
    assert {b["tid"] for b in blocks(trace)} == {13}
    assert trace["metadata"]["host_views"]["processes"][0]["logical_state_tracks"] == []
    with pytest.raises(ValueError, match="crossing scopes"):
        build_host_trace([span(10, 90), span(11, 95)])


def test_parent_and_descendants_stay_together_independent_roots_use_peak_rows():
    rows = [
        span(100, 100, "ht=bus hi=a"),
        span(110, 50, "ht=bus hi=b hp=a", tid=23),
        span(110, 50, "ht=bus hi=c hp=b"),
        span(115, 10, "ht=bus hi=d"),
        span(125, 25, "ht=bus hi=e"),
        span(101, 19, "ht=bus hi=f"),
        span(200, 10, "ht=bus hi=g"),
    ]
    trace = build_host_trace(reversed(rows))
    lanes = {b["args"]["hi"]: b["tid"] for b in blocks(trace)}
    assert lanes["a"] == lanes["b"] == lanes["c"] == lanes["g"]
    assert lanes["a"] != lanes["d"] and lanes["e"] == lanes["f"]
    assert len(set(lanes.values())) == 3
    assert not trace["metadata"]["host_flows"]["edges"]
    assert all(b["tid"] > 23 for b in blocks(trace))


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([span(0, 10, "ht=a hi=1"), span(1, 17, "ht=a hp=1")], "outside"),
        ([span(0, 10, "ht=a hi=1"), span(0, 11, "ht=a hi=1")], "duplicate"),
        ([span(0, 10, "ht=a hi=1 hp=2"), span(0, 10, "ht=a hi=2 hp=1")], "cyclic"),
        ([span(0, 10, "ht=a hi=1"), span(1, 2, "ht=a hp=1"), span(2, 5, "ht=a hp=1")], "overlapping child"),
        ([span(0, 10, "ht=a hs=1"), span(11, 2, "ht=a")], "inconsistent layout"),
        ([span(0, 10, "hb=a")], "invalid async anchor"),
    ],
)
def test_malformed_tracks_are_diagnosed(rows, reason):
    with pytest.raises(ValueError, match=reason):
        build_host_trace(rows)


def test_instant_and_explicit_links_on_real_threads():
    trace = build_host_trace(
        [span(1, 0, "hk=i ho=a,b"), span(4, 0, "hk=i hf=a", tid=14), span(6, 2, "hf=b", pid=20, tid=21)]
    )
    assert [b["ph"] for b in blocks(trace)] == ["i", "i", "X"]
    assert all(b.get("s") == "t" and "dur" not in b for b in blocks(trace) if b["ph"] == "i")
    for endpoint in (e for e in trace["traceEvents"] if e["ph"] in {"s", "f"}):
        [target] = [b for b in blocks(trace) if b["id"] == endpoint["bind_id"]]
        assert endpoint["tid"] == target["tid"] and endpoint["ts"] == target["ts"]
    assert trace["metadata"]["host_flows"]["rendered_edges"] == 2


def test_only_explicit_links_and_source_immutable():
    source = dict(
        traceEvents=[
            dict(ph="X", name="node.submit", pid=1, tid=1, ts=0, dur=1, args=dict(run_id=2, task_slot=3)),
            dict(ph="X", name="node.dispatch", pid=1, tid=2, ts=2, dur=1, args=dict(run_id=2, task_slot=3)),
        ]
    )
    original = copy.deepcopy(source)
    assert not add_host_flows(source)["metadata"]["host_flows"]["edges"]
    assert source == original


def test_stable_endpoint_order_at_same_timestamp_and_cycle_handling():
    trace = build_host_trace([span(10, 20, "hf=ok", tid=1), span(10, 1, "ho=ok", tid=2)])
    assert [b["tid"] for b in blocks(trace)] == [2, 1]
    cyclic = build_host_trace([span(10, 20, "hf=b ho=a", tid=1), span(10, 1, "ho=b hf=a", tid=2)])
    assert not cyclic["metadata"]["host_flows"]["edges"]
    assert len(cyclic["metadata"]["host_flows"]["omitted_edges"]) == 2


@pytest.mark.parametrize("attrs", [("ho=a", "hf=b"), ("hf=a", "ho=a"), ("ho=a", "ho=a", "hf=a")])
def test_ambiguous_or_missing_flows_stay_disconnected(attrs):
    trace = build_host_trace([span(i * 10, 1, a) for i, a in enumerate(attrs)])
    assert not trace["metadata"]["host_flows"]["edges"]
    assert trace["metadata"]["host_flows"]["omitted_edges"]


def test_equal_time_handoff_preserves_slice_stack_and_zero_duration_endpoint():
    trace = build_host_trace(
        [
            span(10, 20, "hf=first"),
            span(10, 6, "ho=second"),
            span(10, 0, "ho=first", tid=2),
            span(20, 0, "hf=second", tid=3),
        ]
    )
    assert [(b["tid"], b.get("dur")) for b in blocks(trace)] == [(2, None), (13, 0.020), (13, 0.006), (3, None)]
    assert trace["metadata"]["host_flows"]["rendered_edges"] == 2


def test_track_and_flow_tokens_are_opaque_even_when_numeric():
    trace = build_host_trace(
        [
            span(1, 8, "ht=bus hi=001 ho=01"),
            span(2, 5, "ht=bus hi=1 ho=1"),
            span(2, 2, "ht=bus hp=001 hf=01"),
            span(3, 1, "ht=bus hp=1 hf=1"),
        ]
    )
    lanes = {b["args"].get("hi") or b["args"]["hp"]: b["tid"] for b in blocks(trace)}
    assert set(lanes) == {"001", "1"} and len(set(lanes.values())) == 2
    assert {e["evidence"] for e in trace["metadata"]["host_flows"]["edges"]} == {"01", "1"}
