#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
from io import StringIO

import pytest
from simpler.worker_level import WorkerLevel

from simpler_setup.tools.host_trace import build_host_trace
from simpler_setup.tools.host_trace import main as export_host_trace
from simpler_setup.tools.strace_timing import (
    _CHIP_WORD,
    _CORE_WORD,
    _NODE_WORDS,
    NativeOverlapError,
    assert_native_overlap,
    bucket_by_hid,
    count_record_heads,
    external_producer,
    group_invocations,
    host_record_spans,
    invocation_spans,
    load_host_phase_records,
    main,
    node_span_leaf,
    parse_drop_summaries,
    parse_spans,
    print_rounds_table,
    print_tpot_table,
    print_tree,
    read_log_spans,
    span_family,
)


def _metadata(trace, kind):
    """The `args.name` of every `kind` metadata event, in lane order."""
    return [event["args"]["name"] for event in trace["traceEvents"] if event["ph"] == "M" and event["name"] == kind]


def _lanes(trace):
    """Lane tid -> lane name."""
    return {
        event["tid"]: event["args"]["name"]
        for event in trace["traceEvents"]
        if event["ph"] == "M" and event["name"] == "thread_name"
    }


def _record(pid, inv, name, attrs="", *, depth=0, ts=100, dur=20):
    """One current host-log record in the shape `HostLogger::emit` writes it."""
    return (
        f"[mono_ns={1_000_000 + pid}][T0x{pid}][TIMING] emit_host_span: "
        f"[STRACE] v=1 pid={pid} tid={pid} inv={inv} hid=abc depth={depth} "
        f"name={name} ts={ts} dur={dur} {attrs}"
    )


def _span_record(
    *,
    pid: int,
    tid: int,
    inv: int,
    name: str,
    ts: int,
    dur: int,
    attrs: str = "",
    hid: str = "abc",
    depth: int = 0,
) -> str:
    return f"[STRACE] v=1 pid={pid} tid={tid} inv={inv} hid={hid} depth={depth} name={name} ts={ts} dur={dur} {attrs}\n"


def test_parse_spans_finds_adjacent_records_on_one_physical_line():
    line = (
        _record(1, 1, "chip.run", "rank=0") + _record(2, 2, "chip.run.runner_run.device_wall", "clk=dev rank=1") + "\n"
    )

    spans = list(parse_spans([line]))

    assert [(span.pid, span.inv, span.name) for span in spans] == [
        (1, 1, "chip.run"),
        (2, 2, "chip.run.runner_run.device_wall"),
    ]
    assert spans[0].attrs == "rank=0"
    assert spans[1].attrs == "clk=dev rank=1"


def test_parse_spans_keeps_every_record_of_a_multi_line_blob():
    blob = _record(1, 1, "chip.run", "rank=0") + "\n" + _record(2, 2, "chip.run.bind", "rank=1") + "\n"

    spans = list(parse_spans([blob]))

    assert [(span.pid, span.inv, span.name) for span in spans] == [
        (1, 1, "chip.run"),
        (2, 2, "chip.run.bind"),
    ]
    assert spans[0].attrs == "rank=0"
    assert spans[1].attrs == "rank=1"


def test_parse_spans_splits_two_records_sharing_one_physical_line():
    """The log prefix has to bound a record, not just precede one.

    Ranks forked by an L3 share the capture fd, so two complete records land on
    one physical line often enough that pypto's reader re-splits on ``[STRACE]``
    before parsing. A record's attribute list runs to the end of the line, so
    what stops it is the lookahead for the *next* record's log prefix — remove
    that lookahead and the first record's ``attrs`` silently absorbs the
    second's whole prefix rather than failing to match.
    """
    blob = _record(1, 1, "chip.run", "rank=0") + _record(2, 2, "chip.run.bind", "rank=1")

    spans = list(parse_spans([blob]))

    assert [(span.pid, span.inv, span.name) for span in spans] == [
        (1, 1, "chip.run"),
        (2, 2, "chip.run.bind"),
    ]
    assert spans[0].attrs == "rank=0"
    assert spans[1].attrs == "rank=1"


def test_parse_spans_preserves_64_bit_invocation_id():
    invocation_id = 2**32 + 7

    spans = list(parse_spans([_record(41, invocation_id, "chip.run")]))

    assert len(spans) == 1
    assert spans[0].inv == invocation_id


def test_count_record_heads_sees_a_torn_record_that_parse_spans_drops():
    intact = _record(1, 1, "chip.run", "rank=0")
    torn = intact[: intact.index(" ts=")]
    lines = [intact + "\n", torn + "\n"]

    assert count_record_heads(lines) == 2
    assert len(list(parse_spans(lines))) == 1


def _drop_summary(pid, new, total, queue_full=0, claim_exhausted=0, output_failed=0, not_admitted=0):
    return (
        f"[mono_ns=1000][T0xabc][ERROR] host_log_drops: [HOSTLOG_DROPS] v=1 pid={pid} new={new} "
        f"total={total} queue_full={queue_full} claim_exhausted={claim_exhausted} "
        f"output_failed={output_failed} not_admitted={not_admitted}\n"
    )


def test_parse_drop_summaries_keeps_the_running_total_per_process():
    # A process reports a growth at every quiescent boundary, so the reader must
    # keep the last (largest) figure rather than summing the reports.
    lines = [
        _drop_summary(71, new=2, total=2, queue_full=2),
        _drop_summary(72, new=1, total=1, output_failed=1),
        _drop_summary(71, new=3, total=5, queue_full=5),
    ]

    summaries = parse_drop_summaries(lines)
    assert summaries[71] == {
        "total": 5,
        "queue_full": 5,
        "claim_exhausted": 0,
        "output_failed": 0,
        "not_admitted": 0,
    }
    assert summaries[72]["total"] == 1
    assert summaries[72]["output_failed"] == 1


def test_parse_drop_summaries_ignores_an_unknown_grammar_version():
    lines = [_drop_summary(71, new=1, total=1).replace("v=1", "v=2")]

    assert parse_drop_summaries(lines) == {}


def test_main_warns_that_dropped_records_make_the_timing_incomplete(tmp_path, capsys):
    log_file = tmp_path / "host.71.log"
    log_file.write_text(_record(1, 1, "chip.run", "rank=0") + "\n" + _drop_summary(71, new=4, total=4, queue_full=4))

    main([str(log_file)])

    stderr = capsys.readouterr().err
    assert "pid 71 dropped 4 host-log record(s)" in stderr
    assert "queue_full=4" in stderr
    assert "incomplete log" in stderr


def test_host_swimlane_keeps_real_host_lanes_and_builds_dispatch_flow():
    lines = [
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="node.graph_build",
            ts=1_000,
            dur=900,
            attrs="run_id=7 role=facade hz=L3_Worker hn=L3_Facade",
        ),
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="node.submit",
            ts=1_100,
            dur=100,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 role=facade ho=task",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.dispatch",
            ts=1_400,
            dur=80,
            attrs=(
                "run_id=7 task_slot=12 group_index=0 worker_id=3 dispatch_id=99 "
                "endpoint_kind=local_mailbox role=scheduler hn=L3_Scheduler hf=task"
            ),
        ),
    ]

    trace = build_host_trace(list(parse_spans(lines)))
    events = trace["traceEvents"]
    slices = [event for event in events if event["ph"] == "X"]
    flows = [event for event in events if event["ph"] in {"s", "f"} and event["name"] == "handoff"]

    assert {(event["pid"], event["args"]["os_tid"]) for event in slices} == {(41, 410), (41, 411)}
    assert [e["tid"] for e in slices] == [410, 410, 411]
    assert [(event["ph"], event["pid"], event["tid"]) for event in flows] == [
        ("s", 41, 410),
        ("f", 41, 411),
    ]
    assert flows[0]["id"] == flows[1]["id"]
    assert isinstance(flows[0]["id"], int)
    assert slices[-1]["args"]["dispatch_id"] == 99
    thread_names = {
        (event["pid"], event["tid"]): event["args"]["name"]
        for event in events
        if event["ph"] == "M" and event["name"] == "thread_name"
    }
    assert thread_names == {
        (41, 410): "L3 Facade / TID 410",
        (41, 411): "L3 Scheduler / TID 411",
    }


def test_host_swimlane_names_the_scheduler_lane_from_the_explicit_thread_label():
    """The scheduler thread emits `role=worker` spans before its first `role=scheduler` one.

    `scheduler.cpp`'s loop is the only caller of both `dispatch_ready()` and
    `manager->progress()`, and inside `submit_dispatch` the `node.frame_submit`
    scope closes within `submit_progress` — before the `node.dispatch` record
    emitted after the admission lock is released. Naming the lane from the
    first span it emitted therefore labels the scheduler `worker 3`.
    """
    lines = [
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.frame_submit",
            ts=1_410,
            dur=40,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 dispatch_id=1 role=worker",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.dispatch",
            ts=1_400,
            dur=80,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 dispatch_id=1 role=scheduler hn=L3_Scheduler",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.complete",
            ts=2_000,
            dur=30,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 dispatch_id=1 role=worker",
        ),
    ]

    trace = build_host_trace(list(parse_spans(lines)))
    thread_names = {
        (event["pid"], event["tid"]): event["args"]["name"]
        for event in trace["traceEvents"]
        if event["ph"] == "M" and event["name"] == "thread_name"
    }

    assert thread_names == {
        (41, 411): "L3 Scheduler / TID 411",
    }


def test_command_only_iteration_links_the_pending_group_to_its_submission():
    lines = [
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="node.submit",
            ts=1000,
            dur=100,
            attrs="run_id=7 task_slot=12 group_index=-1 group_size=2 role=facade ho=sub",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=0,
            name="node.scheduler_loop",
            ts=1200,
            dur=200,
            attrs="hn=L3_Scheduler role=scheduler drained=0 commands=1 dispatched=0 "
            "drain_ns=10 command_ns=165 dispatch_ns=15 spins=0",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.register_dependencies",
            ts=1230,
            dur=135,
            attrs="role=scheduler run_id=7 task_slot=12 state=PENDING live_fanins=1 hf=sub",
        ),
    ]
    trace = build_host_trace(list(parse_spans(lines)))
    slices = {e["args"]["source_event_name"]: e for e in trace["traceEvents"] if e["ph"] == "X"}
    loop = slices["node.scheduler_loop"]["args"]
    assert (loop["drained"], loop["commands"], loop["dispatched"]) == (0, 1, 0)
    assert (loop["drain_ns"], loop["command_ns"], loop["dispatch_ns"]) == (10, 165, 15)
    registered = slices["node.register_dependencies"]
    assert registered["name"] == "run7 Register Dependencies PENDING"
    assert registered["args"]["thread_role"] == "L3 Scheduler"
    assert registered["args"]["live_fanins"] == 1
    assert any(
        dep["event_id"] == slices["node.submit"]["id"] and dep["evidence"] == "sub"
        for dep in registered["args"]["incoming_dependencies"]
    )


def test_a_scheduler_loop_span_lands_on_the_scheduler_lane_and_no_invocation():
    """It is the one host span that belongs to no run, and both views must cope.

    A loop iteration drains completions and dispatches tasks belonging to
    whichever runs happened to be ready, so it carries no `run_id` and its `inv`
    is 0. The swimlane still has to place it — `hn`
    names the lane, which is why the attribute is there and not inferred from the
    name — and the invocation-keyed views still have to leave it out, or every
    one of them gains a forged invocation 0.
    """
    lines = [
        _span_record(
            pid=41,
            tid=411,
            inv=0,
            name="node.scheduler_loop",
            ts=1_400,
            dur=120,
            attrs="hn=L3_Scheduler role=scheduler drained=2 commands=0 dispatched=1 "
            "drain_ns=40 command_ns=0 dispatch_ns=65 spins=917",
        )
    ]
    spans = list(parse_spans(lines))

    assert invocation_spans(spans) == []

    trace = build_host_trace(spans)
    thread_names = {
        (event["pid"], event["tid"]): event["args"]["name"]
        for event in trace["traceEvents"]
        if event["ph"] == "M" and event["name"] == "thread_name"
    }
    assert thread_names == {(41, 411): "L3 Scheduler / TID 411"}

    slices = [event for event in trace["traceEvents"] if event["ph"] == "X"]
    assert [event["name"] for event in slices] == ["node.scheduler_loop"]
    assert slices[0]["args"]["spins"] == 917
    assert slices[0]["args"]["drained"] == 2


def test_parse_spans_decodes_percent_escaped_name_and_attribute_values():
    """`encode_host_span_field` escapes whatever would otherwise be record grammar."""
    lines = [
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="host.odd%20name",
            ts=100,
            dur=10,
            attrs="run_id=7 reason=submit%20failed%3A%20%5Bfatal%5D role=facade",
        )
    ]

    span = next(iter(parse_spans(lines)))
    assert span.name == "host.odd name"

    trace = build_host_trace([span])
    args = next(event["args"] for event in trace["traceEvents"] if event["ph"] == "X")
    assert args["reason"] == "submit failed: [fatal]"
    # The raw field stays verbatim: it is the record as written.
    assert "%5Bfatal%5D" in args["attrs"]


def test_host_swimlane_pairs_reused_task_slots_by_token():
    lines = [
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="node.submit",
            ts=100,
            dur=20,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 role=facade ho=t1",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.dispatch",
            ts=200,
            dur=10,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 dispatch_id=1 role=scheduler hf=t1",
        ),
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="node.submit",
            ts=300,
            dur=20,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 role=facade ho=t2",
        ),
        _span_record(
            pid=41,
            tid=411,
            inv=7,
            name="node.dispatch",
            ts=400,
            dur=10,
            attrs="run_id=7 task_slot=12 group_index=0 worker_id=3 dispatch_id=2 role=scheduler hf=t2",
        ),
    ]

    trace = build_host_trace(list(parse_spans(lines)))
    flows = [event for event in trace["traceEvents"] if event["ph"] in {"s", "f"} and event["name"] == "handoff"]

    assert len(flows) == 4
    assert [event["ts"] for event in flows if event["ph"] == "s"] == [0, 0.2]
    assert [event["ts"] for event in flows if event["ph"] == "f"] == [0.1, 0.3]


def test_host_swimlane_keeps_unaligned_device_clock_out_of_visible_timeline():
    spans = list(
        parse_spans(
            [
                _span_record(
                    pid=41,
                    tid=410,
                    inv=7,
                    name="node.graph_build",
                    ts=1_000_000_000,
                    dur=900,
                    attrs="run_id=7 role=facade hz=L3_Worker hn=L3_Facade",
                ),
                _span_record(
                    pid=52,
                    tid=520,
                    inv=8,
                    name="chip.run.runner_run.device_wall",
                    ts=300,
                    dur=40,
                    attrs="clk=dev rank=1",
                ),
            ]
        )
    )

    trace = build_host_trace(spans)
    visible_slices = [event for event in trace["traceEvents"] if event.get("ph") == "X"]

    assert [(event["name"], event["ts"], event["dur"]) for event in visible_slices] == [("run7 L3 Build", 0.0, 0.9)]
    assert trace["unalignedDeviceSpans"] == [
        {
            "name": "chip.run.runner_run.device_wall",
            "ts_ns": 300,
            "dur_ns": 40,
            "pid": 52,
            "tid": 520,
            "inv": 8,
            "hid": "abc",
            "depth": 0,
            "attrs": {"raw": "clk=dev rank=1", "clk": "dev", "rank": 1},
        }
    ]


def test_invocation_views_ignore_host_swimlane_markers():
    """The current vocabulary: the host family stays out of the invocation views."""
    old = list(
        parse_spans(
            [
                _span_record(pid=61, tid=610, inv=3, name="chip.run", ts=1_000, dur=500),
                _span_record(pid=61, tid=610, inv=3, name="chip.run.bind", ts=1_100, dur=50, depth=1),
                _span_record(pid=61, tid=610, inv=4, name="chip.unknown.stage", ts=1_200, dur=75),
            ]
        )
    )
    mixed = old + list(
        parse_spans(
            [
                _span_record(pid=61, tid=610, inv=3, name="worker.wait_result", ts=1_200, dur=40),
                _span_record(
                    pid=61,
                    tid=611,
                    inv=9,
                    name="node.dispatch",
                    ts=900,
                    dur=20,
                    attrs="run_id=9 task_slot=4 group_index=0 worker_id=0 dispatch_id=1",
                ),
            ]
        )
    )

    old_invocations = group_invocations(invocation_spans(old))
    mixed_invocations = group_invocations(invocation_spans(mixed))

    assert [span.name for span in invocation_spans(mixed)] == [
        "chip.run",
        "chip.run.bind",
        "chip.unknown.stage",
    ]
    assert mixed_invocations == old_invocations


def test_span_family_classifies_the_level_words_and_reserves_ext():
    assert span_family("chip.run") == "chip"
    assert span_family("chip.run.runner_run.device_wall") == "chip"
    assert span_family("core.pipe") == "core"
    # Every level at or above L3 runs the same orchestrator and scheduler code,
    # so they answer as one family whichever word the process resolved to.
    for level in WorkerLevel:
        if level.value >= WorkerLevel.node.value:
            assert span_family(f"{level.name}.dispatch") == "node"
    # A caller cannot land in ours, which is what `ext.` is reserved for.
    assert span_family("ext.pypto.decode_layer") == "external"
    assert span_family("something_else.foo") == "unknown"
    # The leaf is what labels for scheduler operations use, so it resolves for
    # every host level word and for nothing else.
    assert node_span_leaf("node.dispatch") == "dispatch"
    assert node_span_leaf("network1.submit") == "submit"
    assert node_span_leaf("chip.run") is None


def test_every_level_word_the_ladder_names_is_a_word_this_parser_knows():
    """`WorkerLevel` is the source of truth; the parser carries a second copy.

    The parser cannot import the runtime package, so the two lists are written
    twice and only a test can hold them together. Nothing else would: a level
    added to the ladder makes the runtime emit a word the parser does not know,
    `span_family` answers ``unknown``, and — because unknown is deliberately
    kept rather than dropped — those per-task spans enter invocation grouping
    under a forged ``(pid, 0)`` key. No error anywhere, just wrong tables.
    """
    ladder = {level.name for level in WorkerLevel}
    parser = set(_NODE_WORDS) | {_CHIP_WORD, _CORE_WORD}

    assert ladder == parser, (
        f"the ladder and this parser disagree: ladder-only={sorted(ladder - parser)}, "
        f"parser-only={sorted(parser - ladder)}"
    )
    # Each word also has to reach the family the ladder position implies, not
    # merely be present in some list.
    for level in WorkerLevel:
        expected = "node" if level.value >= WorkerLevel.node.value else level.name
        assert span_family(f"{level.name}.something") == expected
        # A level word is never mistaken for the external namespace.
        assert external_producer(f"{level.name}.something") is None


def test_invocation_by_name_uses_earliest_timestamp_not_input_order():
    spans = list(
        parse_spans(
            [
                _span_record(pid=61, tid=610, inv=3, name="chip.run.bind", ts=1_200, dur=20, depth=1),
                _span_record(pid=61, tid=611, inv=3, name="chip.run.bind", ts=1_100, dur=30, depth=1),
            ]
        )
    )

    invocation = group_invocations(spans)[0]

    assert invocation.by_name()["chip.run.bind"].ts == 1_100


def test_swimlane_cli_writes_trace(tmp_path):
    log_path = tmp_path / "run.log"
    output_path = tmp_path / "host_swimlane.json"
    log_path.write_text(
        _span_record(pid=71, tid=710, inv=2, name="node.graph_build", ts=100, dur=25, attrs="run_id=2 role=facade"),
        encoding="utf-8",
    )

    export_host_trace([str(log_path), "-o", str(output_path)])

    trace = json.loads(output_path.read_text(encoding="utf-8"))
    event = next(event for event in trace["traceEvents"] if event.get("name") == "run2 L3 Build")
    assert event["ts"] == 0


def test_cli_reads_every_input_so_a_run_needs_no_manual_merge(tmp_path, capsys):
    """A run's per-process logs, passed together.

    Records carry their own pid, so concatenating inputs is all the merge that
    was ever needed — but the tool used to take one path, which left the merge to
    whoever ran it.
    """
    first = tmp_path / "host.71.log"
    second = tmp_path / "host.72.log"
    first.write_text(
        _span_record(pid=71, tid=710, inv=1, name="node.submit", ts=100, dur=10),
        encoding="utf-8",
    )
    second.write_text(
        _span_record(pid=72, tid=720, inv=1, name="chip.run.bind", ts=200, dur=20),
        encoding="utf-8",
    )
    output_path = tmp_path / "swimlane.json"

    export_host_trace([str(first), str(second), "-o", str(output_path)])

    trace = json.loads(output_path.read_text(encoding="utf-8"))
    assert {event["pid"] for event in trace["traceEvents"] if event.get("ph") == "X"} == {71, 72}
    assert capsys.readouterr().err == ""


def test_cli_expands_a_run_directory_to_its_per_process_log_files(tmp_path):
    """A directory of per-process logs can be passed without shell globbing."""
    prefix = tmp_path / "case_20260824"
    prefix.mkdir()
    (prefix / "host.71.log").write_text(
        _span_record(pid=71, tid=710, inv=1, name="node.submit", ts=100, dur=10), encoding="utf-8"
    )
    (prefix / "host.72.log").write_text(
        _span_record(pid=72, tid=720, inv=1, name="chip.run.bind", ts=200, dur=20), encoding="utf-8"
    )
    # A sibling artifact must not be read as a log.
    (prefix / "pmu.csv").write_text("not,a,log\n", encoding="utf-8")
    output_path = tmp_path / "swimlane.json"

    export_host_trace([str(prefix), "-o", str(output_path)])

    trace = json.loads(output_path.read_text(encoding="utf-8"))
    assert {event["pid"] for event in trace["traceEvents"] if event.get("ph") == "X"} == {71, 72}


def test_cli_rejects_a_directory_with_no_span_files(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(SystemExit, match="holds no host\\."):
        main([str(empty)])


@pytest.mark.parametrize("hid", ["0", "abc"])
def test_callable_summaries_exclude_out_of_invocation_events(hid):
    lines = [
        _span_record(pid=1, tid=1, inv=0, hid="0", name="chip.run.proof.event_wait", ts=20, dur=0),
        _span_record(pid=1, tid=1, inv=1, hid=hid, name="chip.run", ts=100, dur=500_000),
        _span_record(
            pid=1, tid=1, inv=1, hid=hid, name="chip.run.runner_run.device_wall", ts=0, dur=250_000, attrs="clk=dev"
        ),
    ]
    buckets = bucket_by_hid(group_invocations(parse_spans(lines)))
    rounds, tree, tpot = StringIO(), StringIO(), StringIO()
    print_rounds_table(buckets, stream=rounds)
    print_tree(buckets, stream=tree)
    print_tpot_table(buckets, stream=tpot)
    assert "Avg Host: 500.0 us  |  Avg Device: 250.0 us [1/1]" in rounds.getvalue()
    assert f"callable hid={hid} (prefill) — 1 invocation" in tree.getvalue()
    assert f"callable hid={hid} — 1 invocation(s)" in tpot.getvalue()
    for output in (tree, tpot):
        assert output.getvalue().count("callable hid=") == 1
        assert "event_wait" not in output.getvalue()


@pytest.mark.parametrize("missing_runner", [1, 2])
def test_tree_keeps_one_median_when_a_host_ancestor_is_missing(missing_runner):
    runner = "chip.run.runner_run"
    wall = runner + ".device_wall"
    lines = []
    for inv, duration in ((1, 1000), (2, 3000)):
        lines.append(_record(1, inv, "chip.run", dur=5000))
        if inv != missing_runner:
            lines.append(_record(1, inv, runner, dur=4000))
        lines.append(_record(1, inv, runner + ".prepare", dur=duration))
        lines.append(_record(1, inv, wall, "clk=dev di=wall dt=Stream dl=RunWall", ts=0, dur=duration))
        lines.append(
            _record(1, inv, wall + ".execute", "clk=dev di=exec dp=wall dt=Stream dl=Execute", ts=0, dur=duration)
        )

    output = StringIO()
    print_tree(bucket_by_hid(group_invocations(parse_spans(lines))), stream=output)
    rows = [line for line in output.getvalue().splitlines() if line.endswith(" us")]
    assert len(rows) == 5
    for label in ("    prepare", "    RunWall", "      Execute"):
        [row] = [line for line in rows if line.startswith(label)]
        assert row.endswith(" 2.0 us")


def test_tree_never_borrows_missing_device_parent_from_another_invocation():
    wall = "chip.run.runner_run.device_wall"
    records = []
    for inv in (1, 2):
        records.append(_record(1, inv, "chip.run", dur=5000))
        records.append(_record(1, inv, wall, "clk=dev di=wall dt=Stream dl=RunWall", ts=0, dur=4000))
        if inv == 1:
            records.append(
                _record(1, inv, wall + ".execute", "clk=dev di=exec dp=wall dt=Stream dl=Execute", ts=0, dur=4000)
            )
        records.append(
            _record(1, inv, wall + ".sched", "clk=dev di=s dp=exec dt=Worker dl=Sched", ts=0, dur=inv * 1000)
        )
    output = StringIO()
    print_tree(bucket_by_hid(group_invocations(parse_spans(records))), stream=output)
    [sched] = [line for line in output.getvalue().splitlines() if "Sched" in line]
    assert sched.endswith(" 1.0 us")


def test_rounds_table_omits_unmeasured_roles_when_only_host_and_device_exist():
    lines = []
    for inv, host_dur, device_dur in ((1, 100_000, 20_000), (2, 120_000, 24_000)):
        lines.append(
            _record(1, inv, "chip.run", dur=host_dur)
            + _record(
                1,
                inv,
                "chip.run.runner_run.device_wall",
                "clk=dev",
                depth=2,
                dur=device_dur,
            )
            + "\n"
        )
    buckets = bucket_by_hid(group_invocations(parse_spans(lines)))
    output = StringIO()

    print_rounds_table(buckets, stream=output)

    rendered = output.getvalue()
    assert "Host (us)" in rendered
    assert "Device (us)" in rendered
    assert "Effective (us)" not in rendered
    assert "Orch (us)" not in rendered
    assert "Sched (us)" not in rendered
    assert "Avg Host: 110.0 us" in rendered
    assert "Avg Device: 22.0 us [2/2]" in rendered


def test_rounds_table_reports_aicore_wall_separately_from_device_wall():
    lines = [
        _record(1, 1, "chip.run", dur=900_000)
        + _record(1, 1, "chip.run.runner_run.device_wall", "clk=dev", depth=2, dur=750_000)
        + _record(1, 1, "chip.run.runner_run.aicore_wall", "clk=dev", depth=2, dur=480_000)
    ]
    buckets = bucket_by_hid(group_invocations(parse_spans(lines)))
    output = StringIO()
    print_rounds_table(buckets, stream=output)
    assert "Avg AICore: 480.0 us" in output.getvalue()
    assert "Avg Device: 750.0 us [1/1]" in output.getvalue()


@pytest.mark.parametrize("host_graph", [False, True], ids=["tmr", "hbg"])
def test_rounds_and_tree_measure_orch_and_sched_on_their_own_clocks(host_graph):
    wall = "chip.run.runner_run.device_wall"
    records = [
        _record(1, 1, "chip.run", dur=900_000),
        _record(1, 1, wall, "clk=dev di=wall dt=AICPU_Stream dl=AICPU_RunWall", ts=0, dur=750_000),
        _record(1, 1, wall + ".execute", "clk=dev di=exec dp=wall dt=AICPU_Stream dl=AICPU_Execute", ts=0, dur=700_000),
        _record(
            1, 1, wall + ".sched", "clk=dev di=sched dp=exec dt=AICPU_Scheduler dl=AICPU_Sched", ts=100_000, dur=425_000
        ),
    ]
    if host_graph:
        build = _record(1, 1, "chip.run.bind.orch", "part=graph", ts=1_000, dur=250_000)
        records += [
            _record(1, 1, "chip.run.bind", ts=200, dur=850_000),
            _record(1, 1, "chip.run.bind.orch", "part=image", ts=700_000, dur=50_000),
            build,
            build,
            _record(1, 1, "chip.run.bind.host_orch", ts=2_000, dur=90_000),
            _record(1, 1, "chip.run.bind.graph_pack", ts=95_000, dur=30_000),
            _record(1, 1, "chip.run.bind.image_stage", ts=800_000, dur=20_000),
        ]
    else:
        records.append(
            _record(
                1,
                1,
                wall + ".orch",
                "clk=dev di=orch dp=exec dt=AICPU_Orchestrator dl=AICPU_Orch",
                ts=50_000,
                dur=300_000,
            )
        )
    buckets = bucket_by_hid(group_invocations(parse_spans(records)))
    tree, rounds = StringIO(), StringIO()
    print_tree(buckets, stream=tree)
    print_rounds_table(buckets, stream=rounds)
    assert "AICPU Sched" in tree.getvalue()
    label = "Host Orch" if host_graph else "AICPU Orch"
    [line] = [line for line in tree.getvalue().splitlines() if label in line]
    assert line.endswith("300.0 us")
    if host_graph:
        assert "      Graph Build" in tree.getvalue() and "      Graph Pack" in tree.getvalue()
    assert "Avg Orch: 300.0 us" in rounds.getvalue()
    assert "Avg Sched: 425.0 us" in rounds.getvalue()
    for output in (tree, rounds):
        assert "Effective" not in output.getvalue() and "Calendar" not in output.getvalue()


def _retried_prepare_records():
    identity = "run_id=9 dispatch_id=3 slot_id=0 generation=2 ctx=0x42"
    return [
        _record(1, 1, "chip.run", identity + " retry=1", ts=0, dur=200_000),
        _record(1, 1, "chip.run.bind.orch", "part=graph", ts=1_000, dur=100_000),
        _record(1, 2, "chip.run", identity + " retry=1", ts=300_000, dur=30_000),
        _record(1, 2, "chip.run.bind.orch", "part=image", ts=305_000, dur=10_000),
        _record(2, 1, "chip.run", identity + " retry=1", ts=0, dur=100_000),
        _record(2, 1, "chip.run.bind.orch", "part=graph", ts=1_000, dur=60_000),
        _record(1, 3, "chip.run", identity, ts=900_000, dur=400_000),
        _record(1, 3, "chip.run.bind.orch", "part=image", ts=950_000, dur=25_000),
    ]


def test_retried_prepare_contributes_work_to_the_resumed_run_only():
    records = _retried_prepare_records()
    buckets = bucket_by_hid(group_invocations(parse_spans(records)))
    output = StringIO()
    print_rounds_table(buckets, stream=output)
    assert "Avg Orch: 135.0 us" in output.getvalue()
    assert "(1 rounds)" in output.getvalue()


@pytest.mark.parametrize("missing", ["graph", "final_image"])
def test_incomplete_host_orch_is_excluded_from_all_aggregates(missing, capsys):
    records = _retried_prepare_records()
    marker = "inv=1 " if missing == "graph" else "inv=3 "
    records = [r for r in records if not ("pid=1 " in r and marker in r and "name=chip.run.bind.orch " in r)]
    records.extend(
        [
            _record(1, 4, "chip.run", ts=2_000_000, dur=600_000),
            _record(1, 4, "chip.run.bind.orch", "part=graph", ts=2_001_000, dur=200_000),
            _record(1, 4, "chip.run.bind.orch", "part=image", ts=2_400_000, dur=50_000),
        ]
    )
    buckets = bucket_by_hid(group_invocations(parse_spans(records)))
    rounds, tree, tpot = StringIO(), StringIO(), StringIO()
    print_rounds_table(buckets, stream=rounds)
    assert "incomplete Host Orch" in capsys.readouterr().err
    assert rounds.getvalue().splitlines()[2].split() == ["0", "400.0", "-"]
    assert "Avg Host: 500.0 us  |  Avg Orch: 250.0 us" in rounds.getvalue()
    print_tree(buckets, stream=tree)
    [orch] = [line for line in tree.getvalue().splitlines() if "Host Orch" in line]
    assert orch.endswith("250.0 us")
    print_tpot_table(buckets, stream=tpot)
    assert "chip.run.bind.orch: mean=250.0us (n=1)" in tpot.getvalue()


def _run_records(
    *, generation, prepare, device, release, run_id=0, dispatch_id=0, slot_id=0, pid=7, inv=None, ctx="0x42"
):
    """One phased native run's spans, as the `chip.run` tree carries them.

    `prepare` and `device` are (ts, dur). The root span carries the identity and
    spans the whole lifetime, so it must enclose the children.
    """
    invocation = generation if inv is None else inv
    lease = f"slot_id={slot_id} generation={generation} ctx={ctx}"
    identity = f"run_id={run_id} dispatch_id={dispatch_id} {lease} ht=Host_Call hi={invocation}"
    submit = [] if dispatch_id else [_record(pid, 0, "chip.direct_submit", lease, ts=prepare[0] - 1, dur=0)]
    root_end = release + 10
    return submit + [
        _record(pid, invocation, "chip.run.bind", depth=1, ts=prepare[0], dur=prepare[1]),
        _record(
            pid,
            invocation,
            "chip.run.runner_run",
            f"ht=Host_Call hp={invocation}",
            depth=1,
            ts=device[0],
            dur=device[1],
        ),
        _record(pid, invocation, "chip.run.claim_release", depth=1, ts=release, dur=5),
        _record(pid, invocation, "chip.run", identity, depth=0, ts=prepare[0], dur=root_end - prepare[0]),
    ]


def test_native_overlap_reads_identity_from_the_invocation_root():
    """The identity is on the root; the windows are on its children.

    `(pid, inv)` is what joins them — the same grouping the TPOT views use.
    """
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, prepare=(150, 30), device=(240, 100), release=340)

    checks = assert_native_overlap(parse_spans(lines))

    assert len(checks) == 1
    assert (checks[0].predecessor.sequence, checks[0].successor.sequence) == (1, 2)


@pytest.mark.parametrize("first_bind", [(140, 20), (60, 20), None], ids=["overlap", "wait_only", "refused"])
def test_native_overlap_uses_separate_bind_intervals_across_retries(first_bind):
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    identity = "run_id=0 dispatch_id=0 slot_id=0 generation=2 ctx=0x42"
    lines += [
        _record(7, 0, "chip.direct_submit", "slot_id=0 generation=2 ctx=0x42", ts=54, dur=0),
        _record(7, 2, "chip.run", identity + " retry=1", ts=55, dur=110),
    ]
    if first_bind:
        lines.append(_record(7, 2, "chip.run.bind", ts=first_bind[0], dur=first_bind[1]))
    final = _run_records(generation=2, inv=3, prepare=(210, 20), device=(240, 100), release=340)
    lines.extend(final[1:])  # A retry reuses the original direct submission.
    if first_bind == (140, 20):
        assert len(assert_native_overlap(parse_spans(lines))) == 1
        with pytest.raises(NativeOverlapError, match="not fully hidden"):
            assert_native_overlap(parse_spans(lines), require_hidden=True)
    else:
        with pytest.raises(NativeOverlapError, match="did not overlap"):
            assert_native_overlap(parse_spans(lines))


def test_native_overlap_rejects_two_executions_with_the_same_identity():
    lines = _run_records(generation=1, dispatch_id=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=1, dispatch_id=1, inv=2, prepare=(150, 30), device=(240, 100), release=340)
    with pytest.raises(NativeOverlapError, match="duplicate identity"):
        assert_native_overlap(parse_spans(lines))


def test_native_overlap_requires_bind_on_the_final_attempt():
    lines = _run_records(generation=1, dispatch_id=1, prepare=(50, 20), device=(100, 100), release=200)
    identity = "run_id=0 dispatch_id=2 slot_id=0 generation=2 ctx=0x42"
    lines += [
        _record(7, 2, "chip.run", identity + " retry=1", ts=130, dur=30),
        _record(7, 2, "chip.run.bind", ts=135, dur=10),
    ]
    final = _run_records(generation=2, dispatch_id=2, inv=3, prepare=(180, 10), device=(240, 100), release=340)
    lines.extend(line for line in final if "name=chip.run.bind " not in line)
    with pytest.raises(NativeOverlapError, match="missing span.*chip.run.bind"):
        assert_native_overlap(parse_spans(lines))


def test_thread_scopes_do_not_shadow_the_host_call():
    # The direct chip lane writes its physical scopes before the Host Call
    # closes. Both start at depth zero, even on the same thread.
    lines = []
    for generation, start in [(1, 50), (2, 150)]:
        lines.append(_record(7, generation, "chip.run.native_prepare", ts=start, dur=20))
        lines.append(_record(7, generation, "chip.run.launch", ts=start + 30, dur=10))
        lines += _run_records(generation=generation, prepare=(start, 20), device=(start + 50, 100), release=start + 150)
    checks = assert_native_overlap(parse_spans(lines))
    assert len(checks) == 1
    assert (checks[0].predecessor.sequence, checks[0].successor.sequence) == (1, 2)


def test_native_overlap_accepts_a_prepare_that_outlasts_the_device_window():
    """Overlap means the intervals intersect, not that prepare is contained.

    A prepare that starts inside the predecessor's device window and finishes
    after it still ran concurrently with device work, which is the property being
    proved. Demanding containment turns a slow host into a failure whose message
    blames the wrong thing.
    """
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, prepare=(190, 40), device=(240, 100), release=340)

    assert len(assert_native_overlap(parse_spans(lines))) == 1

    with pytest.raises(NativeOverlapError, match="not fully hidden"):
        assert_native_overlap(parse_spans(lines), require_hidden=True)


def test_native_overlap_rejects_a_prepare_after_the_device_window():
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, prepare=(210, 20), device=(240, 100), release=340)

    with pytest.raises(NativeOverlapError, match="did not overlap"):
        assert_native_overlap(parse_spans(lines))


def test_native_overlap_rejects_device_work_before_the_predecessor_release():
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=250)
    lines += _run_records(generation=2, prepare=(150, 30), device=(240, 100), release=400)

    with pytest.raises(NativeOverlapError, match="reordered before the claim release"):
        assert_native_overlap(parse_spans(lines))


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "foreign",
        "wrong_slot",
        "wrong_dispatch",
        "query_failed",
        "unobserved",
        "missing_flag",
        "duplicate_join",
        "duplicate_wall",
        "overlap",
        "missing",
        "clock",
        "host_clock",
        "unbound",
        "cross_device",
        "empty",
        "bad_counter",
    ],
)
def test_native_overlap_checks_joined_device_order(defect):
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 150), release=250)
    lines += _run_records(generation=2, slot_id=1, prepare=(150, 30), device=(190, 100), release=300)
    join = "s_slot=1 s_disp=0 p_inv=1 p_slot=0 p_disp=0 observed=1 unfired=1 rc=0"
    faults = {
        "foreign": ("p_inv=1", "p_inv=3"),
        "wrong_slot": ("s_slot=1", "s_slot=0"),
        "wrong_dispatch": ("p_disp=0", "p_disp=1"),
        "query_failed": ("rc=0", "rc=1"),
        "unobserved": ("observed=1", "observed=0"),
        "missing_flag": ("unfired=1", ""),
    }
    if defect in faults:
        join = join.replace(*faults[defect])
    lines.append(_record(7, 2, "chip.run.joined_launch", join, depth=1, ts=205, dur=0))
    if defect == "duplicate_join":
        lines.append(lines[-1])
    marker = "chip.run.runner_run.device_wall"
    device = -1 if defect == "unbound" else 0
    attrs = f"clk=dev dev_id={device} dev_start_cycle=22 dev_end_cycle=42 dev_cnt_hz=1000000000"
    lines.append(_record(7, 1, marker, attrs, depth=2, ts=0))
    if defect == "duplicate_wall":
        lines.append(lines[-1])
    start = 41 if defect == "overlap" else 42
    end = start if defect == "empty" else start + 20
    hz = 10 if defect == "clock" else 1000000000
    if defect != "missing":
        successor_device = 1 if defect == "cross_device" else device
        clock = "host" if defect == "host_clock" else "dev"
        attrs = f"clk={clock} dev_id={successor_device} dev_start_cycle={start} dev_end_cycle={end} dev_cnt_hz={hz}"
        if defect == "bad_counter":
            attrs = attrs.replace("dev_start_cycle=42", "dev_start_cycle=unknown")
        lines.append(_record(7, 2, marker, attrs, depth=2, ts=0))
    if defect is None:
        assert len(assert_native_overlap(parse_spans(lines))) == 1
        # A completed predecessor at query time still permits ordered execution.
        assert len(assert_native_overlap(parse_spans(line.replace("unfired=1", "unfired=0") for line in lines))) == 1
    else:
        with pytest.raises(NativeOverlapError):
            assert_native_overlap(parse_spans(lines))


def test_native_overlap_checks_direct_submission_order_across_slots():
    lines = _run_records(generation=2, inv=10, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=1, inv=11, slot_id=1, prepare=(150, 30), device=(240, 100), release=340)

    with pytest.raises(NativeOverlapError, match="launch order is not monotonic"):
        assert_native_overlap(parse_spans(lines))


@pytest.mark.parametrize("defect", ["absent", "duplicate", "late", "other worker"])
def test_native_overlap_needs_proof_of_direct_submission(defect):
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    marker, *second = _run_records(generation=2, prepare=(150, 30), device=(240, 100), release=340)
    if defect == "duplicate":
        lines.extend([marker, marker])
    elif defect == "late":
        lines.append(marker.replace("ts=149", "ts=151"))
    elif defect == "other worker":
        lines.append(marker.replace("ctx=0x42", "ctx=0x43"))
    with pytest.raises(NativeOverlapError, match="direct submission"):
        assert_native_overlap(parse_spans(lines + second))


def test_native_overlap_does_not_compare_workers_in_one_process():
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, ctx="0x43", prepare=(150, 30), device=(240, 100), release=340)

    with pytest.raises(NativeOverlapError, match="at least two complete native runs"):
        assert_native_overlap(parse_spans(lines))


def test_native_overlap_does_not_compare_dispatches_with_direct_generations():
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, dispatch_id=10, prepare=(150, 30), device=(240, 100), release=340)

    with pytest.raises(NativeOverlapError, match="mixed"):
        assert_native_overlap(parse_spans(lines))


def test_native_overlap_orders_by_dispatch_id_when_the_scheduler_allocates_one():
    lines = _run_records(generation=8, dispatch_id=10, run_id=5, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, dispatch_id=11, run_id=6, prepare=(150, 30), device=(240, 100), release=340)

    checks = assert_native_overlap(parse_spans(lines))

    assert (checks[0].predecessor.sequence, checks[0].successor.sequence) == (10, 11)


def test_native_overlap_skips_an_invocation_that_is_not_a_phased_run():
    """A lexical `chip.run` carries no identity attrs, so it orders nothing."""
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, prepare=(150, 30), device=(240, 100), release=340)
    lines += [_record(7, 99, "chip.run", "", depth=0, ts=10, dur=5)]

    assert len(assert_native_overlap(parse_spans(lines))) == 1


def test_native_overlap_needs_two_runs_on_one_lane():
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)

    with pytest.raises(NativeOverlapError, match="at least two complete native runs"):
        assert_native_overlap(parse_spans(lines))


def test_claim_release_span_stays_inside_the_invocation_tree():
    """It is a `chip.run` child, so the existing views absorb it.

    A separate family would have to be filtered out of every view; a depth-1
    child of the root is what the tree already knows how to render — and it
    cannot displace the root the way a second depth-0 span would.
    """
    lines = _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)

    invocation = group_invocations(invocation_spans(list(parse_spans(lines))))[0]

    assert invocation.root().name == "chip.run"
    assert invocation.by_name()["chip.run.claim_release"].depth == 1
    # The root still reports the whole lifetime, not a sub-stage's duration.
    assert invocation.root().dur == 210 - 50


@pytest.mark.parametrize(
    "name",
    [
        "chip.run.proof.record",
        "chip.run.proof.consume",
        "chip.run.proof.event_query",
        "chip.run.proof.event_wait",
        "chip.run.proof.stream_wait",
        "chip.run.proof.observe_begin",
        "chip.run.proof.observe_return",
        "chip.run.proof.invalid",
        "chip.run.borrow_release",
        "chip.run.borrow_release.invalid",
    ],
)
def test_instant_proof_before_root_preserves_native_overlap(name):
    lines = [_record(7, 1, name, depth=1, ts=50, dur=0)]
    lines += _run_records(generation=1, prepare=(50, 20), device=(100, 100), release=200)
    lines += [_record(7, 2, name, depth=1, ts=150, dur=0)]
    lines += _run_records(generation=2, prepare=(150, 30), device=(240, 100), release=340)

    checks = assert_native_overlap(parse_spans(lines))
    invocations = group_invocations(invocation_spans(list(parse_spans(lines))))

    assert len(checks) == 1
    assert len(invocations) == 2
    assert all(invocation.root().name == "chip.run" for invocation in invocations)
    assert all(invocation.by_name()[name].depth == 1 for invocation in invocations)


def test_interleaved_runs_share_the_physical_thread():
    lines = _run_records(generation=1, slot_id=0, prepare=(50, 20), device=(100, 100), release=200)
    lines += _run_records(generation=2, slot_id=1, prepare=(150, 30), device=(240, 100), release=340)
    lines += _run_records(generation=3, slot_id=0, prepare=(300, 30), device=(380, 100), release=480)
    trace = build_host_trace(list(parse_spans(lines)))
    assert _lanes(trace)[7] == "Main Thread / TID 7"
    bars = [event for event in trace["traceEvents"] if event["ph"] == "X"]
    assert {event["tid"] for event in bars if event["cat"] == "host_operation"} == {7}
    calls = [event["tid"] for event in bars if event["args"]["source_event_name"] == "chip.run"]
    runners = [event["tid"] for event in bars if event["args"]["source_event_name"] == "chip.run.runner_run"]
    assert calls == runners
    assert calls[0] != calls[1] != calls[2]
    assert calls[0] == calls[2]
    assert set(calls + runners) == set(_lanes(trace)) - {7}
    assert len(_lanes(trace)) == 3
    assert [event["args"]["slot_id"] for event in bars if event["args"]["source_event_name"] == "chip.run.bind"] == [
        0,
        1,
        0,
    ]


def test_host_trace_keeps_an_invocation_without_any_detailed_host_spans(tmp_path):
    log_path = tmp_path / "run.log"
    output_path = tmp_path / "host.json"
    log_path.write_text(
        _span_record(pid=71, tid=710, inv=2, name="chip.run", ts=100, dur=25, attrs="ht=Host_Call")
        + _span_record(pid=71, tid=710, inv=3, name="chip.run", ts=150, dur=60, attrs="ht=Host_Call")
        + _span_record(pid=71, tid=710, inv=3, name="chip.run.bind", ts=160, dur=30, depth=1)
    )
    export_host_trace([str(log_path), "-o", str(output_path)])
    trace = json.loads(output_path.read_text())
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert [(e["args"]["source_event_name"], e["args"]["host_invocation"]) for e in events] == [
        ("chip.run", 2),
        ("chip.run", 3),
        ("chip.run.bind", 3),
    ]
    assert (events[0]["pid"], events[0]["args"]["os_tid"], events[0]["dur"]) == (71, 710, 0.025)
    assert events[0]["tid"] == events[1]["tid"] != events[2]["tid"] == 710


def test_host_phase_records_loader_keeps_only_well_formed_passes(tmp_path):
    """Every line a consumer would choke on is dropped by the loader.

    The artifact is appended to while a run is in flight, so a truncated tail is
    ordinary. A line that parses but is not an object is malformed in the same
    sense — the consumer indexes it as a mapping — so it is dropped here rather
    than left for each consumer to re-check.
    """
    artifact = tmp_path / "host_phase_records.jsonl"
    artifact.write_text(
        "\n".join(
            [
                json.dumps({"pid": 7, "inv": 1, "records": [{"phase": "args", "start_ns": 10, "end_ns": 20}]}),
                "null",
                "[1, 2, 3]",
                "42",
                '"a string"',
                json.dumps({"pid": 7, "inv": 2, "records": "not-a-list"}),
                '{"pid": 7, "inv": 3, "records": [',
                "",
                json.dumps({"pid": 7, "inv": 4, "records": []}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    passes = load_host_phase_records([str(artifact)])

    assert [one_pass["inv"] for one_pass in passes] == [1, 4]


def test_host_record_spans_nest_bind_segments_and_orchestrator_operations(tmp_path):
    """A record's kind decides its depth: a bind segment sits under the stage, an
    orchestrator operation one level further in, under the segment it ran inside."""
    spans = list(parse_spans([_span_record(pid=9, tid=9, inv=5, name="chip.run.bind", ts=1_000, dur=500)]))
    passes = [
        {
            "pid": 9,
            "inv": 5,
            "records": [
                {"phase": "args", "start_ns": 1_000, "end_ns": 1_100, "detail": 4096, "tid": 9},
                {"phase": "record_sub_task", "start_ns": 1_150, "end_ns": 1_230, "detail": 4, "tid": 42},
                {"phase": "graph_submit", "start_ns": 1_200, "end_ns": 1_250, "detail": 77, "tid": 9},
            ],
        }
    ]

    out, orphaned, skipped = host_record_spans(spans, passes)

    assert orphaned == 0
    assert skipped == 0
    by_name = {span.name: span for span in out}
    bind_depth = spans[0].depth
    assert by_name["chip.run.bind.args"].depth == bind_depth + 1
    assert by_name["chip.run.bind.host_orch.graph_submit"].depth == bind_depth + 2
    assert by_name["chip.run.bind.args"].ts == 1_000
    assert by_name["chip.run.bind.args"].dur == 100
    assert by_name["chip.run.bind.host_orch.record_sub_task"].tid == 42
    assert by_name["chip.run.bind.host_orch.graph_submit"].tid == 9

    trace = build_host_trace(spans + out)
    lane_names = {
        event["tid"]: event["args"]["name"]
        for event in trace["traceEvents"]
        if event["ph"] == "M" and event["name"] == "thread_name"
    }
    assert lane_names[9] == "Main Thread / TID 9"
    assert lane_names[42] == "Graph Recorder / TID 42"


def test_host_record_spans_do_not_accept_a_pre_rename_record_phase():
    """A log from before the rename draws its recorder work on the main lane.

    The record phase has also been called `record_node` and `record_in_graph_task`;
    this tool accepts neither. An unrecognised phase name is attributed to host_main
    rather than rejected, so an old log renders without an error — re-capture rather
    than read one through this tool. Pinned so the behaviour is a stated consequence
    of dropping the aliases, not an accident.
    """
    spans = list(parse_spans([_span_record(pid=9, tid=9, inv=5, name="chip.run.bind", ts=900, dur=500)]))
    for legacy_phase in ("record_node", "record_in_graph_task"):
        passes = [
            {
                "pid": 9,
                "inv": 5,
                "records": [
                    {"phase": legacy_phase, "start_ns": 1_000, "end_ns": 1_080, "detail": 4, "tid": 42},
                ],
            }
        ]

        out, orphaned, _ = host_record_spans(spans, passes)

        assert orphaned == 0, legacy_phase
        by_name = {span.name: span for span in out}
        # Recorded under host_main, not the recorder lane its own tid would have earned.
        assert f"chip.run.bind.host_orch.{legacy_phase}" in by_name, legacy_phase
        trace = build_host_trace(spans + out)
        lane_names = {
            event["tid"]: event["args"]["name"]
            for event in trace["traceEvents"]
            if event["ph"] == "M" and event["name"] == "thread_name"
        }
        assert lane_names.get(42) != "Graph Recorder / TID 42", legacy_phase


def test_host_record_spans_keep_legacy_recording_on_main_lane():
    spans = list(parse_spans([_span_record(pid=9, tid=9, inv=5, name="chip.run.bind", ts=900, dur=500)]))
    passes = [
        {
            "pid": 9,
            "inv": 5,
            "records": [
                {"phase": "record_sub_task", "start_ns": 1_000, "end_ns": 1_080, "detail": 4},
                {"phase": "build_graph_image", "start_ns": 1_100, "end_ns": 1_180, "detail": 4},
                {"phase": "graph_submit", "start_ns": 1_200, "end_ns": 1_250, "detail": 77},
            ],
        }
    ]

    out, dropped, _ = host_record_spans(spans, passes)

    assert dropped == 0
    assert {span.tid for span in out} == {9}
    trace = build_host_trace(spans + out)
    lane_names = {
        event["tid"]: event["args"]["name"]
        for event in trace["traceEvents"]
        if event["ph"] == "M" and event["name"] == "thread_name"
    }
    assert lane_names[9] == "Main Thread / TID 9"


def test_host_record_spans_drop_passes_with_no_matching_bind(tmp_path):
    spans = list(parse_spans([_span_record(pid=9, tid=9, inv=5, name="chip.run.bind", ts=1_000, dur=500)]))
    passes = [{"pid": 9, "inv": 999, "records": [{"phase": "args", "start_ns": 1_000, "end_ns": 1_100}]}]

    out, orphaned, skipped = host_record_spans(spans, passes)

    assert out == []
    assert orphaned == 1
    assert skipped == 0


def test_a_bind_segment_the_log_already_carries_is_not_drawn_twice(tmp_path):
    """Both channels describe the same segment, and the log's copy is the one kept.

    The runtime emits each bind segment as a span, and that span carries the
    segment's own attributes — byte counts, fault and CPU counters — where the
    artifact record carries only `detail`. Drawing both would put two bars on one
    interval, and keeping the artifact's would lose the attributes.
    """
    spans = list(
        parse_spans(
            [
                _span_record(pid=9, tid=9, inv=5, name="chip.run.bind", ts=1_000, dur=500),
                _span_record(
                    pid=9, tid=9, inv=5, name="chip.run.bind.args", ts=1_000, dur=100, depth=2, attrs="bytes=4096"
                ),
            ]
        )
    )
    passes = [
        {
            "pid": 9,
            "inv": 5,
            "records": [
                {"phase": "args", "start_ns": 1_000, "end_ns": 1_100, "detail": 4096, "tid": 9},
                {"phase": "graph_submit", "start_ns": 1_200, "end_ns": 1_250, "detail": 77, "tid": 9},
            ],
        }
    ]

    out, orphaned, skipped = host_record_spans(spans, passes)

    assert orphaned == 0
    assert skipped == 1
    assert [span.name for span in out] == ["chip.run.bind.host_orch.graph_submit"]

    drawn = [span for span in spans + out if span.name == "chip.run.bind.args"]
    assert len(drawn) == 1
    assert "bytes=4096" in drawn[0].attrs


def test_a_bind_segment_only_the_artifact_has_is_still_drawn():
    """A run may collect records without emitting the segments' spans.

    The breakdown switch and the record pool are separate conditions, so a
    chip-swimlane capture arms the pool with the switch off. Then the artifact is
    the only source for the segments and must still be admitted.
    """
    spans = list(parse_spans([_span_record(pid=9, tid=9, inv=5, name="chip.run.bind", ts=1_000, dur=500)]))
    passes = [{"pid": 9, "inv": 5, "records": [{"phase": "args", "start_ns": 1_000, "end_ns": 1_100, "tid": 9}]}]

    out, orphaned, skipped = host_record_spans(spans, passes)

    assert (orphaned, skipped) == (0, 0)
    assert [span.name for span in out] == ["chip.run.bind.args"]


# ---------------------------------------------------------------------------
# The `ext.` reserved namespace — the contract an external producer codes to.
#
# Every level word belongs to simpler, so a producer outside this repo emits
# under `ext.<producer>.<span>`. The tests below are the executable form of that
# contract: what a well-formed name looks like, which views the spans reach, and
# what a producer provably cannot do to our views. A repository adapting to it
# (pypto, pypto-serving, a user script) can read these as the specification and
# mirror the assertions against its own emitter.
# ---------------------------------------------------------------------------


def test_ext_name_attributes_a_producer_and_refuses_a_malformed_one():
    """``ext.<producer>.<span>`` — three present, non-empty segments to attribute.

    Family and attribution answer different questions. A name under ``ext.`` is
    never ours whatever follows it, so a malformed one still classifies as
    external; it simply lands in an unattributed lane rather than another
    producer's. A present-but-empty segment counts as malformed either side of
    the producer: ``ext..foo`` names nobody, and ``ext.pypto.`` names a producer
    with no span of its own.
    """
    assert external_producer("ext.pypto.decode_layer") == "pypto"
    assert external_producer("ext.pypto.attention.qk") == "pypto"

    for malformed in ("ext.pypto", "ext.", "ext..decode_layer", "ext.pypto.", "ext.pypto..detail"):
        assert span_family(malformed) == "external"
        assert external_producer(malformed) is None

    # Not external at all, so no producer.
    assert external_producer("node.dispatch") is None
    assert external_producer("chip.run") is None


def test_ext_name_cannot_impersonate_one_of_our_level_words():
    """The reason the namespace exists: a caller's ``node.foo`` must not parse as ours.

    Every level word is reachable as a producer segment, and none of them
    promotes the span into our family. ``host`` is included precisely because it
    is *not* a level word — it names a processor, so a producer may legitimately
    be called that, and it must be treated as any other producer name.
    """
    for word in [level.name for level in WorkerLevel] + ["host"]:
        assert span_family(f"ext.{word}.foo") == "external"
        assert external_producer(f"ext.{word}.foo") == word
        assert node_span_leaf(f"ext.{word}.foo") is None


def test_ext_spans_stay_out_of_the_invocation_keyed_views():
    """A producer has no ``inv``, so admitting its spans would forge one lane for all of them.

    ``inv`` is our correlation key (a process-local invocation ID) and the public surface
    does not expose it, so every external record carries 0. Grouping on
    ``(pid, inv)`` would collapse unrelated producer spans into a single
    invocation and contaminate the rounds and TPOT tables computed from it.
    """
    lines = [
        _span_record(pid=41, tid=410, inv=7, name="chip.run", ts=100, dur=500, attrs="run_id=7 slot_id=0"),
        _span_record(pid=41, tid=410, inv=0, name="ext.pypto.decode_layer", ts=120, dur=80),
        _span_record(pid=41, tid=410, inv=0, name="ext.pypto.attention", ts=140, dur=20),
    ]
    spans = list(parse_spans(lines))

    assert [span.name for span in invocation_spans(spans)] == ["chip.run"]
    invocations = group_invocations(invocation_spans(spans))
    assert [(inv.pid, inv.inv) for inv in invocations] == [(41, 7)]


def test_ext_spans_appear_on_the_swimlane_attributed_to_their_producer():
    """The swimlane is where an external span is visible, and the only such view.

    A process that emitted nothing but external spans is not ours, so its label
    carries no ``simpler`` prefix.
    """
    lines = [
        _span_record(pid=90, tid=900, inv=0, name="ext.pypto.decode_layer", ts=100, dur=80),
        _span_record(pid=90, tid=900, inv=0, name="ext.pypto.attention", ts=110, dur=20),
    ]

    trace = build_host_trace(list(parse_spans(lines)))

    assert {event["name"] for event in trace["traceEvents"] if event["ph"] == "X"} == {
        "ext.pypto.decode_layer",
        "ext.pypto.attention",
    }
    assert _metadata(trace, "process_name") == ["External pypto / PID 90"]
    assert _metadata(trace, "thread_name") == ["External pypto / TID 900"]
    assert {e["args"]["os_tid"] for e in trace["traceEvents"] if e["ph"] == "X"} == {900}


def test_a_shared_process_stays_ours_when_a_producer_emits_into_it():
    """The common case: a producer calls the public API from inside our host process.

    Sharing therefore says nothing about whose process it is, so any span of ours
    keeps the process labelled as ours.
    """
    lines = [
        _span_record(
            pid=41,
            tid=410,
            inv=7,
            name="node.graph_build",
            ts=100,
            dur=200,
            attrs="run_id=7 role=facade hz=L3_Worker hn=L3_Facade",
        ),
        _span_record(pid=41, tid=411, inv=0, name="ext.pypto.decode_layer", ts=120, dur=60),
    ]

    trace = build_host_trace(list(parse_spans(lines)))

    assert _metadata(trace, "process_name") == ["L3 Worker / PID 41"]
    assert _lanes(trace) == {410: "L3 Facade / TID 410", 411: "External pypto / TID 411"}


def test_a_device_clock_span_still_proves_the_process_is_ours():
    """A `clk=dev` span never reaches the visible timeline, but it is still ours.

    So it is evidence about whose process this is. Classifying from the visible
    spans alone would label a process that emitted one of our device spans and
    one external host span as the producer's.
    """
    lines = [
        _span_record(pid=41, tid=410, inv=0, name="ext.pypto.decode_layer", ts=120, dur=60),
        _span_record(
            pid=41, tid=410, inv=7, name="chip.run.runner_run.device_wall", ts=300, dur=40, attrs="clk=dev", depth=1
        ),
    ]

    trace = build_host_trace(list(parse_spans(lines)))

    assert _metadata(trace, "process_name") == ["L2 Worker / PID 41"]
    # The device span stays off the visible timeline all the same.
    assert {event["name"] for event in trace["traceEvents"] if event["ph"] == "X"} == {"ext.pypto.decode_layer"}


def test_ext_attributes_cannot_take_over_one_of_our_lane_names():
    """``role`` is an ordinary attribute key, so a producer may use it for its own meaning.

    A producer writing ``role=facade`` must not rename its thread to one of ours.
    """
    lines = [
        _span_record(pid=90, tid=900, inv=0, name="ext.pypto.decode_layer", ts=100, dur=80, attrs="role=facade"),
        _span_record(pid=90, tid=901, inv=0, name="ext.pypto.step", ts=100, dur=80, attrs="role=scheduler worker_id=3"),
    ]

    trace = build_host_trace(list(parse_spans(lines)))

    assert _lanes(trace) == {900: "External pypto / TID 900", 901: "External pypto / TID 901"}


def test_ext_spans_reach_the_swimlane_but_not_the_tables_through_the_cli(tmp_path):
    """The same input feeds both the physical timeline and the per-callable table."""
    log_path = tmp_path / "run.log"
    swimlane_path = tmp_path / "host_swimlane.json"
    log_path.write_text(
        _span_record(pid=41, tid=410, inv=7, name="chip.run", ts=100, dur=500, attrs="run_id=7 slot_id=0")
        + _span_record(pid=41, tid=411, inv=0, name="ext.pypto.decode_layer", ts=120, dur=80),
        encoding="utf-8",
    )

    export_host_trace([str(log_path), "-o", str(swimlane_path)])
    swimlane = json.loads(swimlane_path.read_text(encoding="utf-8"))
    assert "ext.pypto.decode_layer" in {event.get("name") for event in swimlane["traceEvents"]}

    table = StringIO()
    print_tpot_table(bucket_by_hid(group_invocations(invocation_spans(read_log_spans([log_path])))), stream=table)
    assert "1 invocation(s)" in table.getvalue()
    assert "ext.pypto" not in table.getvalue()


def test_host_trace_stdin_ignores_external_submit_with_matching_task_identity(monkeypatch, tmp_path):
    attrs = "run_id=7 task_slot=3 group_index=0"
    lines = [
        _span_record(pid=41, tid=410, inv=7, name="node.submit", ts=100, dur=20, attrs=attrs + " ho=t hn=L3_Facade"),
        _span_record(pid=41, tid=410, inv=0, name="ext.pypto.submit", ts=130, dur=20, attrs=attrs),
        _span_record(
            pid=41, tid=411, inv=7, name="node.dispatch", ts=200, dur=20, attrs=attrs + " hf=t hn=L3_Scheduler"
        ),
    ]
    monkeypatch.setattr("sys.stdin", StringIO("".join(lines)))
    target = tmp_path / "host.json"
    export_host_trace(["-", "-o", str(target)])
    trace = json.loads(target.read_text())
    events = trace["traceEvents"]
    assert _lanes(trace) == {410: "L3 Facade / TID 410", 411: "L3 Scheduler / TID 411"}
    starts = [e for e in events if e["ph"] == "s" and e["name"] == "handoff"]
    assert [e["ts"] for e in starts] == [0]
