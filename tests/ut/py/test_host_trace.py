# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host log export connects recorded execution, actors and submit identities."""

import copy
import json
from io import StringIO

import pytest

from simpler_setup.tools.host_trace import build_host_trace, main
from simpler_setup.tools.strace_timing import Span, bucket_by_hid, group_invocations, print_rounds_table, print_tree


def captured_spans():
    spans = []

    def add(pid, tid, inv, name, start, duration, attrs=""):
        spans.append(Span(pid=pid, tid=tid, inv=inv, name=name, ts=start, dur=duration, attrs=attrs, depth=0, hid="0"))

    for run, dispatch, start, graph, cycle in [(7, 70, 2000000, 1000000, 10000), (8, 80, 5000000, 3000000, 13000)]:
        identity = (
            f"run_id={run} dispatch_id={dispatch} slot_id={run - 7} generation=1 ctx=0x42 "
            f"ht=Host_Call hi={run} hz=L2_Chip_Worker_/_Host"
        )
        parent = f"run_id={run} dispatch_id={dispatch} task_slot={run} worker_id=0 group_index=0"
        add(100, 101, run, "node.graph_build", graph, 100000, f"run_id={run} hz=L3_Worker")
        add(
            100, 102, run, "node.dispatch", graph + 100000, 1000, f"{parent} slot_id={run - 7} generation=1 ho=cmd{run}"
        )
        add(100, 102, run, "node.activate", start - 10000, 1000, parent)
        add(100, 102, run, "node.complete", start + 2600000, 10000, parent)
        add(200, 200, run, "chip.run", start, 2550000, identity)
        add(200, 200, run, "chip.run.bind", start + 10000, 100000, f"hf=cmd{run}")
        add(200, 200, run, "chip.run.runner_run", start + 120000, 2400000, f"ht=Host_Call hp={run}")
        add(200, 200, run, "chip.run.runner_run.aicpu_launch", start + 200000, 0)
        add(
            200,
            200,
            run,
            "chip.run.runner_run.device_wall",
            0,
            2000000,
            "clk=dev di=wall dt=AICPU_Stream dl=AICPU_RunWall "
            f"dev_id=0 dev_start_cycle={cycle} dev_end_cycle={cycle + 2000} dev_cnt_hz=1000000",
        )
    return spans


def submit_records():
    return [
        record
        for step, run in [(685, 7), (686, 8)]
        for record in (
            dict(record_kind="engine_step", session_id="capture", engine_pid=50, step_id=step),
            dict(
                record_kind="step_run_submit",
                session_id="capture",
                l3_pid=100,
                step_id=step,
                run_id=run,
                native_worker_namespace=123,
                pypto_dispatch_id=run + 900,
            ),
        )
    ]


def supply_records():
    return [
        dict(name="engine.await_apply", hz="Engine", pid=50, tid=50, start_ns=1200000, end_ns=4700000, step=685),
        dict(name="engine.await_apply", hz="Engine", pid=50, tid=50, start_ns=4800000, end_ns=7700000, step=686),
    ]


def test_host_log_export_builds_the_three_process_views_with_recorded_step_labels():
    spans = captured_spans()
    original = copy.deepcopy(spans)
    trace = build_host_trace(
        spans, runtime="tensormap_and_ringbuffer", supply_records=supply_records(), step_records=submit_records()
    )
    assert spans == original
    processes = trace["metadata"]["host_views"]["processes"]
    assert [(p["os_pid"], p["role"]) for p in processes] == [
        (50, "Engine"),
        (100, "L3 Worker"),
        (200, "L2 Chip Worker / Host"),
    ]
    chip = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"]
    assert [e["name"] for e in chip] == ["step685 / run7 AICPU RunWall", "step686 / run8 AICPU RunWall"]
    assert [e["dur"] for e in chip] == [2000, 2000]
    assert chip[1]["ts"] - chip[0]["ts"] == 3000
    states = trace["metadata"]["host_async"]["runs"]
    assert len(states) == 2 and {e["completion_pid"] for e in states} == {100}
    assert all(e["tid"] > 0 for e in trace["traceEvents"] if e.get("ph") == "X")
    assert trace["metadata"]["host_flows"]["rendered_edges"] > 0


def test_native_selection_keeps_the_recorded_timestamps_and_only_the_requested_run():
    trace = build_host_trace(captured_spans(), run_ids=[8], native_pid=200)
    chip = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"]
    assert len(chip) == 1 and chip[0]["args"]["run_id"] == 8
    bind = next(e for e in trace["traceEvents"] if e["name"] == "run8 Native Prepare")
    assert trace["metadata"]["timeline_origin_ns"] + round(bind["ts"] * 1000) == 5010000
    assert bind["dur"] == 100
    assert not any(e.get("args", {}).get("step_id") is not None for e in trace["traceEvents"])


def test_elapsed_stack_keeps_host_bounds_and_chip_flow_endpoints():
    spans = captured_spans()
    next(s for s in spans if s.inv == 7 and s.name == "chip.run.runner_run").tid = 201
    trace = build_host_trace(reversed(spans), run_ids=[7], step_records=submit_records())
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    stack = [e for e in events if e["cat"] in {"host_lifetime", "host_device_execution"}]
    assert [e["name"] for e in stack] == [
        "step685 / run7 Host call",
        "step685 / run7 Host runner",
        "step685 / run7 AICPU RunWall",
    ]
    assert [(e["ts"], e["dur"]) for e in stack] == [(1000, 2550), (1120, 2400), (1200, 2000)]
    assert [e["args"].get("os_tid") for e in stack] == [200, 201, None]
    assert all(e["args"]["cpu_utilization_available"] is False for e in stack[:2])
    lanes = trace["metadata"]["host_views"]["processes"][-1]["logical_state_tracks"]
    assert not any(e["cat"] == "host_feedback" for e in events)
    assert len(lanes) == 2 and min(lanes) > 201 and {e["tid"] for e in stack} == set(lanes)
    assert stack[0]["tid"] == stack[1]["tid"] != stack[2]["tid"]
    assert [e["evidence"] for e in trace["metadata"]["host_flows"]["edges"]] == ["cmd7"]
    assert not trace["metadata"]["host_flows"]["omitted_edges"]


def _phase(marker, start, dur, attrs=None, *, inv=7, hid="0"):
    if attrs is None:
        attrs = {
            "entry": "di=entry dp=wall dt=AICPU_Stream dl=AICPU_Entry",
            "execute": "di=execute dp=wall dt=AICPU_Stream dl=AICPU_Execute",
            "exit": "di=exit dp=wall dt=AICPU_Stream dl=AICPU_Exit",
            "sched": "di=sched dp=execute dt=AICPU_Scheduler dl=AICPU_Sched",
        }[marker]
    return Span(200, 200, inv, hid, 3, f"chip.run.runner_run.device_wall.{marker}", start, dur, f"clk=dev {attrs}")


def test_declared_device_phases_share_parentage_across_tracks_and_tree():
    spans = captured_spans() + [
        _phase("foo", 250_000, 200_000, "di=007 dp=7 dt=First_Track dl=Foo_Loop"),
        _phase("bar", 300_000, 650_000, "di=b dp=body dt=Second_Track dl=Bar"),
        _phase("alpha", 200_000, 500_000, "di=7 dp=body dt=First_Track dl=Alpha"),
        _phase("body", 100_000, 1_800_000, "di=body dp=wall dt=AICPU_Stream dl=Body"),
    ]
    trace = build_host_trace(spans)
    phases = {e["name"]: e for e in trace["traceEvents"] if e.get("cat") == "host_device_phase"}
    assert set(phases) == {"run7 Body", "run7 Alpha", "run7 Foo Loop", "run7 Bar"}
    body, alpha, foo, bar = (phases[f"run7 {name}"] for name in ("Body", "Alpha", "Foo Loop", "Bar"))
    assert len({body["tid"], alpha["tid"], bar["tid"]}) == 3
    assert alpha["args"]["thread_role"] == "First Track / device 0"
    assert alpha["args"]["dp"] == bar["args"]["dp"] == body["args"]["di"]
    assert "hp" not in alpha["args"] and "hp" not in bar["args"]
    assert foo["args"]["di"] == "007" and foo["args"]["dp"] == "7"
    assert foo["tid"] == alpha["tid"] and foo["args"]["hp"] == alpha["args"]["hi"]
    assert (foo["ts"] - body["ts"], foo["dur"]) == (150, 200)
    assert not trace["unalignedDeviceSpans"]

    # Invocation 8 omits every child and still contributes to the RunWall median.
    next(s for s in spans if s.inv == 8 and s.is_device).dur = 1_000_000
    output = StringIO()
    print_tree(bucket_by_hid(group_invocations([s for s in spans if s.pid == 200])), stream=output)
    lines = [line.split("[dev]")[0].rstrip() for line in output.getvalue().splitlines() if "[dev]" in line]
    assert lines == [
        "    AICPU RunWall",
        "      Body",
        "        Alpha",
        "          Foo Loop",
        "        Bar",
    ]
    assert "200.0 us" in output.getvalue() and "1500.0 us" in output.getvalue()


def test_repeated_log_records_show_one_copy_of_each_phase_in_both_views():
    spans = [s for s in captured_spans() if s.pid == 200 and s.inv == 7]
    spans += [_phase("execute", 100_000, 1_800_000), _phase("sched", 200_000, 1_500_000)]
    repeated = spans + copy.deepcopy(spans)
    trace = build_host_trace(repeated)
    assert [e["name"] for e in trace["traceEvents"] if e.get("cat") == "host_device_phase"] == [
        "run7 AICPU Execute",
        "run7 AICPU Sched",
    ]
    assert not trace["unalignedDeviceSpans"]
    output = StringIO()
    print_tree(bucket_by_hid(group_invocations(repeated)), stream=output)
    for label in ("AICPU RunWall", "AICPU Execute", "AICPU Sched"):
        assert output.getvalue().count(label) == 1


@pytest.mark.parametrize(
    "bad",
    [
        [_phase("a", 0, 10, "di=a dp=wall dt=Lane")],
        [
            _phase("a", 0, 10, "di=a dp=wall dt=Lane dl=Lost", hid="1"),
            _phase("a", 0, 10, "di=a dp=wall dt=Lane dl=Lost"),
        ],
        [_phase("a", 0, 10, "di=a dp=missing dp=wall dt=Lane dl=Lost")],
        [_phase("a", 0, 10, "di=a dt=Lane dl=Lost")],
        [_phase("a", 0, 10, "di=a dp=absent dt=Lane dl=Lost")],
        [_phase("a", 0, 10, "di=a dp=b dt=Lane dl=Lost"), _phase("b", 0, 10, "di=b dp=a dt=Lane dl=Lost")],
        [_phase("a", 0, 10, "di=a dp=wall dt=Lane dl=Lost"), _phase("b", 10, 10, "di=a dp=wall dt=Lane dl=Lost")],
        [_phase("a", 0, 10, "di=a dp=wall dt=Lane dl=Lost"), _phase("a", 10, 10, "di=b dp=wall dt=Lane dl=Lost")],
    ],
)
def test_broken_phase_chains_remain_unplaced_without_affecting_an_independent_phase(bad):
    phases = [*bad, _phase("child", 1, 8, "di=c dp=a dt=Other dl=Lost")]
    spans = captured_spans() + phases + [_phase("entry", 0, 1000)]
    trace = build_host_trace(spans, run_ids=[7])
    assert [e["name"] for e in trace["traceEvents"] if e.get("cat") == "host_device_phase"] == ["run7 AICPU Entry"]
    assert [s["name"] for s in trace["unalignedDeviceSpans"]] == [s.name for s in phases]
    output = StringIO()
    print_tree(bucket_by_hid(group_invocations([s for s in spans if s.pid == 200])), stream=output)
    assert "Lost" not in output.getvalue() and "AICPU Entry" in output.getvalue()


def test_return_to_an_ancestor_track_keeps_the_declared_cross_track_parent():
    spans = captured_spans() + [
        _phase("middle", 10, 1500, "di=m dp=wall dt=Other dl=Middle"),
        _phase("child", 15, 200, "di=c dp=m dt=AICPU_Stream dl=Child"),
    ]
    trace = build_host_trace(spans, run_ids=[7])
    by_id = {e["args"]["di"]: e for e in trace["traceEvents"] if "di" in e.get("args", {})}
    child = by_id["c"]
    assert child["args"]["dp"] == "m"
    assert child["args"]["hp"] == by_id["wall"]["args"]["hi"]
    assert child["tid"] == by_id["wall"]["tid"] != by_id["m"]["tid"]
    assert "missing_parent" not in child["args"]


def test_relative_only_device_phases_keep_the_tree_without_inventing_host_placement():
    spans = [s for s in captured_spans() if s.inv == 7]
    wall = next(s for s in spans if s.is_device)
    wall.attrs = "clk=dev di=wall dt=AICPU_Stream dl=AICPU_RunWall"
    spans.append(_phase("sched", 100_000, 400_000, "di=sched dp=wall dt=AICPU_Scheduler dl=AICPU_Sched"))
    trace = build_host_trace(spans)
    assert not any(e.get("cat") in {"host_device_execution", "host_device_phase"} for e in trace["traceEvents"])
    assert [s["ts_ns"] for s in trace["unalignedDeviceSpans"]] == [0, 100_000]
    output = StringIO()
    print_tree(bucket_by_hid(group_invocations([s for s in spans if s.pid == 200])), stream=output)
    lines = [line.split("[dev]")[0].rstrip() for line in output.getvalue().splitlines() if "[dev]" in line]
    assert lines == ["    AICPU RunWall", "      AICPU Sched"]
    assert "400.0 us" in output.getvalue()


def test_run_wall_boundaries_nest_on_the_device_stream_without_changing_the_gap():
    spans = captured_spans()
    wall = "chip.run.runner_run.device_wall"
    spans += [
        _phase("exit", 1992500, 7500),
        _phase("entry", 0, 12345),
        _phase("sched", 50000, 100000),
    ]
    trace = build_host_trace(spans, step_records=submit_records())
    first, entry, exit_, second = [
        e for e in trace["traceEvents"] if e.get("cat") in {"host_device_execution", "host_device_phase"}
    ]
    assert [entry["name"], exit_["name"]] == ["step685 / run7 AICPU Entry", "step685 / run7 AICPU Exit"]
    assert entry["tid"] == first["tid"] == exit_["tid"] == second["tid"]
    assert entry["args"]["hp"] == first["args"]["hi"] == exit_["args"]["hp"]
    assert (entry["ts"], entry["dur"]) == (first["ts"], 12.345)
    assert (exit_["ts"] + exit_["dur"], exit_["dur"]) == (first["ts"] + first["dur"], 7.5)
    assert second["args"]["previous_device_gap_ns"] == 1000000
    assert [s["name"] for s in trace["unalignedDeviceSpans"]] == [wall + ".sched"]


@pytest.mark.parametrize("runtime", ["tensormap_and_ringbuffer", "host_build_graph"])
def test_run_wall_shows_entry_execute_and_exit_with_schedule_inside_execute(runtime):
    spans = captured_spans() + [
        _phase("exit", 1_900_000, 100_000),
        _phase("sched", 200_000, 1_500_000),
        _phase("entry", 0, 100_000),
        _phase("execute", 100_000, 1_800_000),
    ]
    if runtime == "host_build_graph":
        spans += [
            Span(200, 200, 7, "0", 2, "chip.run.bind.orch", 2020000, 30000, "part=graph"),
            Span(200, 200, 7, "0", 2, "chip.run.bind.orch", 2090000, 10000, "part=image"),
        ]
    else:
        spans.append(_phase("orch", 150_000, 1_600_000, "di=orch dp=execute dt=AICPU_Orchestrator dl=AICPU_Orch"))
    trace = build_host_trace(spans, runtime=runtime)
    first, second = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"]
    phases = {e["args"]["di"]: e for e in trace["traceEvents"] if e.get("cat") == "host_device_phase"}
    entry, execute, sched, exit_ = (phases[key] for key in ("entry", "execute", "sched", "exit"))
    assert [event["name"] for event in (entry, execute, sched, exit_)] == [
        "run7 AICPU Entry",
        "run7 AICPU Execute",
        "run7 AICPU Sched",
        "run7 AICPU Exit",
    ]
    assert {event["tid"] for event in (first, entry, execute, exit_, second)} == {first["tid"]}
    assert sched["tid"] != first["tid"]
    if runtime == "host_build_graph":
        assert "orch" not in phases
        orch = [e for e in trace["traceEvents"] if e["name"] == "run7 Host Orch"]
        assert [(e["args"]["part"], e["dur"]) for e in orch] == [("graph", 30), ("image", 10)]
        assert orch[1]["ts"] - orch[0]["ts"] == 70
        assert all(e["tid"] not in {first["tid"], sched["tid"]} for e in orch)
    else:
        role = phases["orch"]
        assert role["args"]["dp"] == "execute"
        assert role["tid"] not in {first["tid"], sched["tid"]} and "hp" not in role["args"]
    assert entry["args"]["hp"] == execute["args"]["hp"] == exit_["args"]["hp"] == first["args"]["hi"]
    assert sched["args"]["dp"] == execute["args"]["di"] and "hp" not in sched["args"]
    assert [(event["ts"] - first["ts"], event["dur"]) for event in (entry, execute, sched, exit_)] == [
        (0, 100),
        (100, 1_800),
        (200, 1_500),
        (1_900, 100),
    ]
    assert second["args"]["previous_device_gap_ns"] == 1_000_000
    assert not trace["unalignedDeviceSpans"]


def test_direct_host_orch_uses_the_same_invocation_label_as_run_wall():
    spans = [s for s in captured_spans() if s.pid == 200 and s.inv == 7]
    spans[0].attrs = spans[0].attrs.replace("run_id=7 dispatch_id=70", "run_id=0 dispatch_id=0")
    spans.append(Span(200, 200, 7, "0", 2, "chip.run.bind.orch", 2020000, 30000, "part=graph"))
    names = {e["name"] for e in build_host_trace(spans)["traceEvents"]}
    assert {"inv7 Host Orch", "inv7 AICPU RunWall"} <= names


def test_calendar_plan_is_one_part_of_scheduler_state_build():
    spans = [s for s in captured_spans() if s.pid == 200 and s.inv == 7]
    spans += [
        Span(200, 200, 7, "0", 2, "chip.run.bind.orch", 2_020_000, 30_000, "part=graph"),
        Span(200, 200, 7, "0", 2, "chip.run.bind.orch", 2_060_000, 40_000, "part=image"),
        Span(200, 200, 7, "0", 3, "chip.run.bind.calendar", 2_061_000, 35_000, ""),
        Span(200, 200, 7, "0", 4, "chip.run.bind.calendar.plan", 2_062_000, 15_000, ""),
    ]
    trace = build_host_trace(spans, runtime="host_build_graph")
    events = {e["name"]: e for e in trace["traceEvents"]}
    build = events["run7 Scheduler State Build"]
    plan = events["run7 Calendar Plan"]
    assert build["tid"] == plan["tid"]
    assert (build["dur"], plan["dur"]) == (35, 15)

    output = StringIO()
    print_tree(bucket_by_hid(group_invocations(spans)), stream=output)
    lines = [line.rsplit(None, 2) for line in output.getvalue().splitlines() if line.endswith(" us")]
    assert lines[2:5] == [
        ["    Host Orch", "70.0", "us"],
        ["      Scheduler State Build", "35.0", "us"],
        ["        Calendar Plan", "15.0", "us"],
    ]


def test_run_wall_identifies_unplaced_records_without_guessing_undeclared_phases():
    spans = captured_spans()
    wall = next(s for s in spans if s.inv == 7 and s.is_device)
    wall.attrs = wall.attrs.replace("di=wall dt=AICPU_Stream dl=AICPU_RunWall ", "")
    spans += [_phase("entry", 0, 1000, ""), _phase("exit", 1_999_000, 1000, "")]
    trace = build_host_trace(spans)
    walls = {e["args"]["run_id"]: e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"}
    assert walls[7]["args"]["unplaced_device_spans"] == "entry, exit"
    assert "unplaced_device_spans" not in walls[8]["args"]
    assert not any(e.get("cat") == "host_device_phase" for e in trace["traceEvents"])
    assert [s["name"] for s in trace["unalignedDeviceSpans"]] == [wall.name + ".entry", wall.name + ".exit"]


def test_invalid_schedule_and_entry_leave_other_run_wall_phases_visible():
    wall = "chip.run.runner_run.device_wall"
    spans = captured_spans() + [
        _phase("entry", 0, 2_000_001),
        _phase("execute", 100_000, 1_800_000),
        _phase("sched", 0, 20_000),
        _phase("exit", 1_900_000, 100_000),
    ]
    trace = build_host_trace(spans, run_ids=[7])
    phases = [event["name"] for event in trace["traceEvents"] if event.get("cat") == "host_device_phase"]
    assert phases == ["run7 AICPU Execute", "run7 AICPU Exit"]
    [event] = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"]
    assert event["args"]["unplaced_device_spans"] == "entry, sched"
    assert [span["name"] for span in trace["unalignedDeviceSpans"]] == [wall + ".entry", wall + ".sched"]


@pytest.mark.parametrize(
    "invalid",
    [
        [_phase("sched", 0, 20_000)],
        [_phase("sched", 200_000, 20_000, "di=sched dp=missing dt=Scheduler dl=Sched")],
        [_phase("sched", 200_000, 20_000), _phase("sched", 300_000, 20_000)],
    ],
    ids=["outside-execute", "missing-parent", "duplicate-declaration"],
)
def test_rounds_and_swimlane_reject_the_same_invalid_scheduler_window(invalid):
    orch = _phase("orch", 200_000, 300_000, "di=orch dp=execute dt=Orchestrator dl=Orch")
    spans = [s for s in captured_spans() if s.inv == 7 and s.pid == 200]
    spans += [_phase("execute", 100_000, 1_800_000), orch, copy.deepcopy(orch), *invalid]
    trace = build_host_trace(spans)
    assert [e["args"]["di"] for e in trace["traceEvents"] if e.get("cat") == "host_device_phase"] == [
        "execute",
        "orch",
    ]
    assert [s["name"] for s in trace["unalignedDeviceSpans"]] == [s.name for s in invalid]

    output = StringIO()
    print_rounds_table(bucket_by_hid(group_invocations(spans)), stream=output)
    rendered = output.getvalue()
    assert "Avg Orch: 300.0 us" in rendered
    assert "Sched" not in rendered
    assert "Effective" not in rendered


def test_execute_can_cover_run_wall_with_no_entry_or_exit_records():
    spans = captured_spans() + [_phase("execute", 0, 2_000_000)]
    trace = build_host_trace(spans, run_ids=[7])
    first, execute = [
        event for event in trace["traceEvents"] if event.get("cat") in {"host_device_execution", "host_device_phase"}
    ]
    assert execute["name"] == "run7 AICPU Execute"
    assert execute["args"]["hp"] == first["args"]["hi"]
    assert (execute["ts"], execute["dur"]) == (first["ts"], first["dur"])
    assert not trace["unalignedDeviceSpans"]


def test_partial_run_wall_boundaries_stay_with_their_own_record():
    wall = "chip.run.runner_run.device_wall"
    spans = captured_spans() + [
        _phase("entry", 0, 1000),
        _phase("exit", 1999001, 1000),
        _phase("entry", 0, 1000, inv=8, hid="1"),
    ]
    trace = build_host_trace(spans)
    [entry] = [e for e in trace["traceEvents"] if e.get("cat") == "host_device_phase"]
    assert entry["name"] == "run7 AICPU Entry"
    assert [(s["inv"], s["name"]) for s in trace["unalignedDeviceSpans"]] == [(7, wall + ".exit"), (8, wall + ".entry")]


def test_overlapping_edges_do_not_replace_the_measured_run_wall():
    trace = build_host_trace(
        captured_spans()
        + [
            _phase("entry", 0, 2000),
            _phase("exit", 1000, 1999000),
        ],
        run_ids=[7],
    )
    assert not any(e.get("cat") == "host_device_phase" for e in trace["traceEvents"])
    assert [e["dur"] for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"] == [2000]
    assert len(trace["unalignedDeviceSpans"]) == 2


@pytest.mark.parametrize("missing", ["chip.run", "chip.run.runner_run", "chip.run.runner_run.device_wall"])
def test_partial_capture_keeps_only_recorded_host_lifetimes(missing):
    spans = [s for s in captured_spans() if s.inv == 7 and s.name != missing]
    trace = build_host_trace(spans)
    lifetimes = [e for e in trace["traceEvents"] if e.get("cat") == "host_lifetime"]
    assert [e["args"]["source_event_name"] for e in lifetimes] == [
        name for name in ("chip.run", "chip.run.runner_run") if name != missing
    ]
    assert not any(e.get("cat") == "host_device_execution" for e in trace["traceEvents"])
    assert len(trace["unalignedDeviceSpans"]) == (0 if missing.endswith("device_wall") else 1)


def test_equal_boundaries_preserve_order_and_reuse_lanes_after_all_overlaps():
    # Physical events put the first pair of lifetime blocks on opposite sides of ID 10.
    spans = [Span(20, 21, 0, "0", 1, "node.scheduler_loop", n, 1, "") for n in range(9)]
    for inv, start, dur in [(1, 10, 50), (2, 15, 35), (3, 60, 10)]:
        spans += [
            Span(
                20,
                21,
                inv,
                "0",
                0,
                "chip.run",
                start,
                dur,
                f"run_id=0 dispatch_id=0 slot_id=0 generation=1 ht=Host_Call hi={inv}",
            ),
            Span(20, 21, inv, "0", 1, "chip.run.runner_run", start, dur, f"ht=Host_Call hp={inv}"),
        ]
    trace = build_host_trace(reversed(spans))
    bars = [e for e in trace["traceEvents"] if e.get("cat") == "host_lifetime"]
    assert [e["name"] for e in bars] == [f"inv{i} Host {label}" for i in (1, 2, 3) for label in ("call", "runner")]
    tids = [e["tid"] for e in bars]
    assert len(set(tids[:4])) == 2
    assert tids[0] == tids[1] and tids[2] == tids[3]
    assert tids[:2] == tids[4:]
    assert not trace["metadata"]["host_flows"]["edges"]


def test_host_runner_outside_its_call_cannot_create_false_nesting():
    spans = captured_spans()
    next(s for s in spans if s.name == "chip.run").dur = 1
    with pytest.raises(ValueError, match="outside its parent"):
        build_host_trace(spans)


def test_ambiguous_parent_process_does_not_create_a_call_lifetime():
    spans = captured_spans()
    duplicate = copy.deepcopy(next(s for s in spans if s.name == "node.dispatch" and s.inv == 7))
    duplicate.pid = 1010
    spans.append(duplicate)
    trace = build_host_trace(spans, run_ids=[7])
    assert not trace["metadata"]["host_async"]["runs"]


def test_incomplete_selected_host_buffer_cannot_look_like_complete_detail():
    with pytest.raises(ValueError, match="incomplete"):
        build_host_trace(captured_spans(), phase_records=[dict(pid=200, inv=7, dropped=1, records=[])])


@pytest.mark.parametrize("failure", ["write", "close"])
def test_output_failure_removes_only_the_new_file(tmp_path, monkeypatch, failure):
    source = tmp_path / "host.log"
    source.write_text("[STRACE] v=1 pid=10 tid=11 inv=1 hid=0 depth=0 name=engine.dispatch ts=1 dur=10\n")
    target = tmp_path / "output.json"
    argv = [str(source), "-o", str(target)]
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
        main(argv)
    assert not target.exists()
    target.write_text("existing output")
    with pytest.raises(FileExistsError):
        main(argv)
    assert target.read_text() == "existing output"


def test_cli_converts_recorded_logs_and_preserves_existing_output(tmp_path):
    log = tmp_path / "host.log"
    log.write_text(
        "\n".join(
            f"[STRACE] v=1 pid={s.pid} tid={s.tid} inv={s.inv} hid={s.hid} depth={s.depth} "
            f"name={s.name} ts={s.ts} dur={s.dur} {s.attrs}"
            for s in captured_spans()
        )
    )
    target = tmp_path / "HostTrace.json"
    supply = tmp_path / "supply.jsonl"
    supply.write_text("".join(json.dumps(record) + "\n" for record in supply_records()))
    identity = tmp_path / "steps.jsonl"
    identity.write_text("".join(json.dumps(record) + "\n" for record in submit_records()))
    main(
        [
            str(log),
            "--run-id",
            "8",
            "--supply-records",
            str(supply),
            "--step-run-records",
            str(identity),
            "-o",
            str(target),
        ]
    )
    original = target.read_bytes()
    trace = json.loads(original)
    assert any(e["name"] == "step686 / run8 AICPU RunWall" for e in trace["traceEvents"])
    assert any(e.get("args", {}).get("source") == "host_supply_records" for e in trace["traceEvents"])
    assert trace["metadata"]["host_flows"]["rendered_edges"] > 0
    assert b"AICPU RunWall" in original and b"Call Outstanding" not in original
    with pytest.raises(FileExistsError):
        main([str(log), "--run-id", "8", "-o", str(target)])
    assert target.read_bytes() == original


def test_run_selection_bounds_external_supply_and_excludes_other_capture_periods():
    spans = captured_spans()
    spans.append(
        Span(pid=50, tid=50, inv=999, name="ext.serving.idle", ts=99000000, dur=1000000, attrs="", depth=0, hid="0")
    )
    trace = build_host_trace(
        spans,
        run_ids=[8],
        supply_records=[
            dict(name="engine.await_apply", hz="Engine", pid=50, tid=50, start_ns=99000000, end_ns=100000000, step=999)
        ],
    )
    assert trace["metadata"]["host_async"]["window_end_ns"] == 7610000
    assert not any("idle" in e.get("name", "") or e.get("args", {}).get("step") == 999 for e in trace["traceEvents"])


def test_native_process_selection_excludes_foreign_parent_events_with_reused_run_ids():
    spans = captured_spans()
    foreign = copy.deepcopy(spans)
    for span in foreign:
        span.pid += 1000
        span.tid += 1000
        span.attrs = span.attrs.replace("dispatch_id=70", "dispatch_id=700").replace(
            "dispatch_id=80", "dispatch_id=800"
        )
    with pytest.raises(ValueError, match="native-pid"):
        build_host_trace(spans + foreign, run_ids=[7])
    trace = build_host_trace(spans + foreign, run_ids=[7], native_pid=200)
    assert {e["args"]["os_pid"] for e in trace["traceEvents"] if e.get("ph") == "X"} == {100, 200}


@pytest.mark.parametrize("missing", ["launch", "cycles"])
def test_incomplete_timing_omits_only_the_ineligible_chip_observation(missing):
    spans = captured_spans()
    if missing == "launch":
        spans = [s for s in spans if not (s.inv == 7 and s.name.endswith("aicpu_launch"))]
    else:
        next(s for s in spans if s.inv == 7 and s.is_device).attrs = "clk=dev dev_id=0"
    trace = build_host_trace(spans)
    assert [e["args"]["run_id"] for e in trace["traceEvents"] if e.get("cat") == "host_device_execution"] == [8]
    assert [s["inv"] for s in trace["unalignedDeviceSpans"]] == [7]
    assert [e["args"]["run_id"] for e in trace["traceEvents"] if e.get("cat") == "host_lifetime"] == [7, 7, 8, 8]
    assert any(e.get("name") == "run7 Native Prepare" for e in trace["traceEvents"])


def test_compact_export_omits_restored_collector_detail_and_keeps_native_prepare():
    passes = [dict(pid=200, inv=7, records=[dict(phase="graph_submit", start_ns=2020000, end_ns=2030000)])]
    detailed = build_host_trace(captured_spans(), run_ids=[7], phase_records=passes)
    compact = build_host_trace(captured_spans(), run_ids=[7], phase_records=passes, buffer_detail=False)
    assert any(e.get("args", {}).get("src") == "host_phase_records" for e in detailed["traceEvents"])
    assert not any(e.get("args", {}).get("src") == "host_phase_records" for e in compact["traceEvents"])
    assert any(e.get("name") == "run7 Native Prepare" for e in compact["traceEvents"])


@pytest.mark.parametrize("selected", [False, True])
def test_unscoped_scheduler_work_keeps_its_measured_thread_and_interval(selected):
    spans = captured_spans() + [
        Span(pid=100, tid=102, inv=999, name="node.scheduler_loop", ts=3000000, dur=100000, attrs="", depth=0, hid="0")
    ]
    trace = build_host_trace(spans, run_ids=[7] if selected else (), native_pid=200 if selected else None)
    event = next(e for e in trace["traceEvents"] if e.get("args", {}).get("source_event_name") == "node.scheduler_loop")
    assert event["pid"] == 100 and event["args"]["os_tid"] == 102 and "run_id" not in event["args"]
    assert trace["metadata"]["timeline_origin_ns"] + round(event["ts"] * 1000) == 3000000
    assert event["dur"] == 100


def test_unscoped_scheduler_intervals_do_not_expand_the_selected_capture_window():
    spans = captured_spans() + [
        Span(pid=100, tid=102, inv=999, name="node.scheduler_loop", ts=99000000, dur=1000, attrs="", depth=0, hid="0")
    ]
    trace = build_host_trace(spans, run_ids=[7], native_pid=200)
    assert trace["metadata"]["host_async"]["window_end_ns"] == 4610000
    assert not any(e.get("args", {}).get("host_invocation") == 999 for e in trace["traceEvents"])


def test_two_devices_keep_independent_epochs_gaps_and_host_threads():
    first = captured_spans()
    second = copy.deepcopy([s for s in first if s.pid == 200])
    for span in second:
        span.pid = span.tid = 300
        if span.is_device:
            # Independent 2 MHz counter with an unrelated epoch.
            cycle = 99000000 + (span.inv - 7) * 6000
            span.attrs = f"clk=dev dev_id=1 dev_start_cycle={cycle} dev_end_cycle={cycle + 4000} dev_cnt_hz=2000000"
        else:
            span.ts += 100000
    trace = build_host_trace(first + second)
    assert [d["device_id"] for d in trace["metadata"]["chip_execution"]["devices"]] == [0, 1]
    for dev, pid in enumerate([200, 300]):
        events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and e["pid"] == pid]
        host = [e for e in events if e["cat"] == "host_operation"]
        chip = [e for e in events if e["cat"] == "host_device_execution"]
        assert {e["tid"] for e in host} == {pid}
        assert {e["args"]["device_id"] for e in chip} == {dev}
        assert [e["args"]["previous_device_gap_ns"] for e in chip] == [None, 1000000]
        assert [e["ts"] for e in chip] == [1200 + 100 * dev, 4200 + 100 * dev]
        assert all(e["dur"] == 2000 and e["tid"] != pid for e in chip)
    assert not any("Slot " in e.get("args", {}).get("name", "") for e in trace["traceEvents"])


@pytest.mark.parametrize("level", ["node", "network1"])
def test_group_submit_links_each_dispatch_without_child_logs(level):
    def event(name, start, fields, pid=42):
        return Span(
            pid,
            50 if name == "submit" else 51,
            7,
            "abc",
            0,
            f"{level}.{name}",
            start,
            10,
            f"run_id=7 task_slot=3 {fields}",
        )

    spans = [
        event("submit", 100, "group_index=-1 group_size=2 ho=grp0,grp1"),
        event("dispatch", 150, "group_index=0 worker_id=0 hf=grp0"),
        event("dispatch", 180, "group_index=1 worker_id=1 hf=grp1"),
        event("dispatch", 200, "group_index=2 worker_id=2"),
        event("dispatch", 220, "group_index=1 worker_id=1", pid=43),
        event("submit", 250, "group_index=0 worker_id=3 ho=grp3"),
        event("dispatch", 270, "group_index=0 worker_id=0"),
        event("dispatch", 280, "group_index=0 worker_id=3 hf=grp3"),
    ]
    trace = build_host_trace(reversed(spans))
    links = [e for e in trace["traceEvents"] if e["name"] == "handoff"]
    assert [e["ts"] for e in links if e["ph"] == "s"] == [0, 0, 0.15]
    assert [e["ts"] for e in links if e["ph"] == "f"] == [0.05, 0.08, 0.18]
    assert all(e["pid"] == 42 for e in links)


def grouped_run(other_dispatch):
    first = [s for s in captured_spans() if s.inv == 7]
    second = copy.deepcopy([s for s in first if s.name != "node.graph_build"])
    for span in second:
        if span.pid == 200:
            span.pid = span.tid = 300
        span.ts += 100000
        span.attrs = span.attrs.replace("dev_id=0", "dev_id=1").replace(
            "dispatch_id=70", f"dispatch_id={other_dispatch}"
        )
        span.attrs = span.attrs.replace("worker_id=0 group_index=0", "worker_id=1 group_index=1")
    return first + second


@pytest.mark.parametrize("other_dispatch", [70, 71])
def test_grouped_run_preserves_both_dispatches_and_links_only_unique_chip_identities(other_dispatch):
    trace = build_host_trace(grouped_run(other_dispatch), run_ids=[7])
    bars = {e["id"]: e["args"] for e in trace["traceEvents"] if e["ph"] == "X"}
    assert sum(a.get("source_event_name") == "node.dispatch" for a in bars.values()) == 2
    if other_dispatch == 70:
        assert not trace["metadata"]["host_async"]["runs"]
        assert not any(
            e["relation"] == "chip to completion observation" for e in trace["metadata"]["host_flows"]["edges"]
        )
        return
    assert sorted(r["dispatch_id"] for r in trace["metadata"]["host_async"]["runs"]) == [70, 71]
    # Identical explicit flow tokens in different captures must not be linked.
    assert not trace["metadata"]["host_flows"]["edges"]
    assert trace["metadata"]["host_flows"]["omitted_edges"]


def test_image_staging_is_a_single_phase_of_publish_image_when_both_sources_are_present():
    spans = captured_spans()
    spans += [
        Span(200, 200, 7, "0", 1, "chip.run.publish_image", 2110000, 9000, ""),
        Span(200, 200, 7, "0", 2, "chip.run.bind.image_stage", 2111000, 4000, "cpu_ns=3960"),
    ]
    passes = [dict(pid=200, inv=7, records=[dict(phase="image_stage", start_ns=2111000, end_ns=2115000)])]
    trace = build_host_trace(spans, phase_records=passes)
    stages = [e for e in trace["traceEvents"] if e.get("args", {}).get("phase") == "image_stage"]
    assert [e["name"] for e in stages] == ["run7 Image Stage"]
    assert stages[0]["args"]["cpu_ns"] == 3960
    assert trace["metadata"]["host_phase_records"]["skipped_duplicate_segments"] == 1


def completion_edges(trace):
    return [e for e in trace["metadata"]["host_flows"]["edges"] if e["relation"] == "chip to completion observation"]


@pytest.mark.parametrize("extra", ["subtask", "prepare_retry"])
def test_run_selection_keeps_one_parent_with_unequal_dispatch_and_invocation_counts(extra):
    spans = grouped_run(70)
    if extra == "subtask":
        subtask = copy.copy(next(s for s in spans if s.name == "node.dispatch"))
        subtask.ts += 200000
        subtask.attrs = subtask.attrs.replace("worker_id=0", "worker_id=2").replace("task_slot=7", "task_slot=8")
        spans.append(subtask)
    else:
        for s in list(spans):
            if s.pid == 200 and s.name in {"chip.run", "chip.run.bind"}:
                attempt = copy.copy(s)
                attempt.inv = 42
                attempt.attrs = attempt.attrs.replace(" hi=7", " hi=42")
                attempt.ts -= 400000
                attempt.dur = min(s.dur, 200000)
                spans.append(attempt)

    trace = build_host_trace(reversed(spans), run_ids=[7])
    bars = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert {e["pid"] for e in bars} == {100, 200, 300}
    names = [e["args"]["source_event_name"] for e in bars]
    assert names.count("node.dispatch") == (3 if extra == "subtask" else 2)
    assert names.count("chip.run.bind") == (3 if extra == "prepare_retry" else 2)
    assert not trace["metadata"]["host_async"]["runs"]
    assert not completion_edges(trace)


@pytest.mark.parametrize("field", ["worker_id=0", "group_index=0", "task_slot=7"])
@pytest.mark.parametrize("replacement", ["different", "absent"])
@pytest.mark.parametrize("filtered", [False, True])
def test_incomplete_capture_never_borrows_another_dispatch_completion(field, replacement, filtered):
    spans = [s for s in captured_spans() if s.inv == 7]
    complete = next(s for s in spans if s.name == "node.complete")
    complete.attrs = complete.attrs.replace(field, field[:-1] + "9" if replacement == "different" else "")
    trace = build_host_trace(spans, run_ids=[7] if filtered else ())
    assert not trace["metadata"]["host_async"]["runs"]
    assert not completion_edges(trace)


def test_missing_worker_on_both_sides_is_not_a_match():
    spans = [s for s in captured_spans() if s.inv == 7]
    for span in spans:
        span.attrs = span.attrs.replace("worker_id=0", "")
    trace = build_host_trace(spans, run_ids=[7])
    assert not trace["metadata"]["host_async"]["runs"]
    assert not completion_edges(trace)
    assert trace["metadata"]["host_flows"]["rendered_edges"] == 1


def test_exact_worker_completion_survives_an_unrelated_completion_with_the_same_number():
    spans = [s for s in captured_spans() if s.inv == 7]
    complete = next(s for s in spans if s.name == "node.complete")
    other = copy.copy(complete)
    other.attrs = other.attrs.replace("worker_id=0", "worker_id=1")
    other.ts += 50000
    trace = build_host_trace([other, *spans], run_ids=[7])
    assert [r["end_ns"] for r in trace["metadata"]["host_async"]["runs"]] == [complete.ts]
    assert [r["worker_id"] for r in trace["metadata"]["host_async"]["runs"]] == [0]


def test_native_pid_filter_cannot_make_a_shared_dispatch_unique():
    spans = [s for s in grouped_run(70) if "worker_id=1" not in s.attrs]
    trace = build_host_trace(spans, run_ids=[7], native_pid=200)
    assert not trace["metadata"]["host_async"]["runs"]
    assert not completion_edges(trace)


@pytest.mark.parametrize("missing", [False, True])
def test_multi_device_selection_rejects_ambiguous_or_missing_parent_evidence(missing):
    spans = grouped_run(71)
    dispatch = next(s for s in spans if s.name == "node.dispatch" and "worker_id=1" in s.attrs)
    if missing:
        spans.remove(dispatch)
    else:
        duplicate = copy.copy(dispatch)
        duplicate.pid = 1010
        spans.append(duplicate)
    with pytest.raises(ValueError, match="no unique parent"):
        build_host_trace(spans, run_ids=[7])


def test_duplicate_completion_is_not_a_unique_observation():
    spans = [s for s in captured_spans() if s.inv == 7]
    other = copy.copy(next(s for s in spans if s.name == "node.complete"))
    other.ts += 50000
    trace = build_host_trace([*spans, other], run_ids=[7])
    assert not trace["metadata"]["host_async"]["runs"]
    assert not completion_edges(trace)
