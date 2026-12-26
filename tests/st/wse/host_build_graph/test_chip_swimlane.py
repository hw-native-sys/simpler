# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Correlate the offline swimlane with the simulator's actual events and Host calendar."""

import json
import shutil

import pytest
from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from tests.st.wse.host_build_graph.direct_launch.test_sync_start import build, check_outputs, task_args
from tests.st.wse.host_build_graph.scene_helpers import convert_swimlane
from tests.st.wse.host_build_graph.tile_operations.test_execution import load_gate

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.fixture
def worker(st_platform, st_device_ids):
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    worker.init()
    try:
        yield worker
    finally:
        worker.close()


def read_swimlane(path, level):
    header, *raw = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())
    assert (header["clock"], header["timestamp_unit"]) == ("CLOCK_MONOTONIC", "ns")
    debug_by_sequence = {r["seq"]: r for r in raw}
    calendar = json.loads((path / "calendar.json").read_text())
    capture = path / "chip_swimlane_records.json"
    records = json.loads(capture.read_text())
    assert records["chip_swimlane_level"] == level
    assert records["metadata"]["wse_swimlane_version"] == 3
    assert records["metadata"]["pe_start_ns"] == calendar["pe_start_ns"] == header["pe_start_ns"]
    assert [task["waits"] for task in sorted(records["tasks"], key=lambda task: task["task_id"])] == calendar["waits"]

    # The converter gets just the capture, in a fresh directory with no calendar or raw log.
    offline = path / "offline"
    offline.mkdir()
    shutil.copyfile(capture, offline / capture.name)
    converted = convert_swimlane(offline)
    trace = converted["traceEvents"]
    origin = converted["metadata"]["timeline_origin_ns"]
    metadata = {(e["name"], e["pid"], e.get("tid", 0)): e["args"] for e in trace if e["ph"] == "M"}
    cores = records["metadata"]["core_count"]
    pes = records["metadata"]["pes_per_core"]
    processes = {pid: args["name"] for (name, pid, _), args in metadata.items() if name == "process_name"}
    labels = ["L1 · Kernel execution", "L2 · Scheduling and synchronization", "L3 · Scheduler detail"]
    assert processes == dict(enumerate(labels[:level], start=1))
    physical = {}
    for pid in processes:
        lanes = sorted(
            (metadata["thread_sort_index", pid, tid]["sort_index"], tid, args["name"])
            for (name, process, tid), args in metadata.items()
            if name == "thread_name" and process == pid and args["name"] != "WSE Host"
        )
        # These tasks only execute on PEs. Executors are still needed for scheduling and detail.
        slots = list(range(pes)) if pid == 1 else [None, *range(pes)]
        assert len(lanes) == cores * len(slots)
        assert len({order for order, _, _ in lanes}) == len(lanes)
        for index, (_, tid, label) in enumerate(lanes):
            core, slot = divmod(index, len(slots))
            pe = slots[slot]
            assert label == (f"Core {core} / Executor" if pe is None else f"Core {core} / PE {pe}")
            physical[pid, tid] = (core, pe)

    rows = sorted(records["pe_records"], key=lambda r: r["seq"])
    by_seq = {r["seq"]: r for r in rows}
    for row in rows:
        debug = debug_by_sequence[row["seq"]]
        assert (debug["core"], debug["pe"], debug["task"], debug["monotonic_ns"]) == (
            row["core_id"],
            row["pe_id"],
            row["task_id"],
            row["monotonic_ns"],
        )
    sync_by_seq = {r["seq"]: r for r in records.get("calendar_sync", [])}
    kernels, sources, destinations = [], {}, {}
    for event in trace:
        phase = event["ph"]
        if phase == "M":
            continue
        args = event["args"]
        if event["cat"] == "wse.sync.calendar":
            measured = sync_by_seq[args["seq"]]
            assert origin + round(event["ts"] * 1000) == measured["monotonic_ns"]
            assert physical[event["pid"], event["tid"]] == (measured["core_id"], measured["pe_id"])
            assert {key: args[key] for key in ("operation", "value", "target", "offset")} == {
                key: measured[key] for key in ("operation", "value", "target", "offset")
            }
            continue
        row = by_seq[args["seq"]]
        assert origin + round(event["ts"] * 1000) == row["monotonic_ns"]
        lane = event["pid"], event["tid"]
        if phase in ("s", "f"):
            assert event["pid"] == 2 and physical[lane] == (row["core_id"], row["pe_id"])
            endpoints = sources if phase == "s" else destinations
            assert event["id"] not in endpoints
            endpoints[event["id"]] = row["seq"]
        elif event["cat"] == "wse.kernel":
            assert event["pid"] == 1
            assert physical[lane] == (row["core_id"], row["pe_id"]) == (args["core_id"], args["pe_id"])
            end = by_seq[args["end_seq"]]
            assert row["kind"] == "KERNEL_BEGIN" and end["kind"] == "KERNEL_END"
            assert round(event["dur"] * 1000) == end["monotonic_ns"] - row["monotonic_ns"]
            assert (end["core_id"], end["pe_id"], end["block_idx"]) == (*physical[lane], row["block_idx"])
            kernels.append(row)
        elif event["cat"] == "wse.scheduler.detail":
            assert event["pid"] == 3 and physical[lane] == (row["core_id"], row["pe_id"])
            assert round(event["dur"] * 1000) == row["duration_ns"]
        else:
            assert event["cat"] == "wse.scheduler" and event["pid"] == 2
    if level >= 2:
        # A PE reports its return; only the executor can retire the row and publish dependencies.
        assert all(row["pe_id"] is None for row in rows if row["kind"] in {"TASK_DONE", "ROW_RETIRED"})
        running = [e for e in trace if e["name"] == "Kernel running"]
        ended = {e["args"]["end_seq"] for e in trace if e.get("cat") == "wse.kernel"}
        assert sorted(e["args"]["end_seq"] for e in running) == sorted(ended)
        completion = [e for e in trace if e["name"] == "Completion"]
        assert sorted(e["args"]["seq"] for e in completion) == sorted(ended)
        for event in running + completion:
            start = by_seq[event["args"]["seq"]]
            end = by_seq[event["args"]["end_seq"]]
            kinds = (
                ("KERNEL_BEGIN", "KERNEL_END") if event["name"] == "Kernel running" else ("KERNEL_END", "WORKER_RETURN")
            )
            assert (start["kind"], end["kind"]) == kinds
            assert all(start[k] == end[k] for k in ("task_id", "block_idx", "core_id", "pe_id"))
            assert physical[event["pid"], event["tid"]] == (start["core_id"], start["pe_id"])
            assert round(event["dur"] * 1000) == end["monotonic_ns"] - start["monotonic_ns"]
    assert sources.keys() == destinations.keys()
    edges = {(sources[flow], destinations[flow]) for flow in sources}
    assert len(edges) == len(sources)
    assert all(by_seq[start]["monotonic_ns"] <= by_seq[end]["monotonic_ns"] for start, end in edges)
    for core, queue in enumerate(calendar["cores"]):
        for pe in range(pes):
            starts = [r for r in kernels if r["core_id"] == core and r["pe_id"] == pe]
            assert [(r["task_id"], r["block_idx"]) for r in starts] == [
                (r["task"], r["block"]) for r in queue if pe in r["thread_pes"]
            ]
    return rows, edges


@pytest.mark.parametrize(
    "sync", [pytest.param(False, marks=pytest.mark.manual(["wsesim"])), True], ids=["independent", "sync_start"]
)
def test_group_swimlane(tmp_path, worker, st_platform, sync):
    handle = worker.register(build(st_platform))
    gate = load_gate(
        tmp_path, "wse_sync_swimlane_probe" if sync else "wse_independent_swimlane_probe", 0 if sync else 0b11000
    )
    args, buffers = task_args(worker, sync, 2, 6, 3)
    config = CallConfig()
    config.output_prefix = str(tmp_path)
    config.enable_chip_swimlane = 2
    run = worker.submit(handle, args, config)
    try:
        assert gate.wait_probe(), "the busy SS and the expected Group PEs did not enter their kernels"
    finally:
        gate.release_probe()
    run.wait(timeout=15)
    check_outputs(worker, buffers)

    events, edges = read_swimlane(tmp_path, config.enable_chip_swimlane)
    members = [e for e in events if e["task_id"] == 1]
    starts = [e for e in members if e["kind"] == "KERNEL_BEGIN"]
    participants = [(core, block, pe) for core, block in ((2, 0), (6, 1)) for pe in (2, 3)]
    assert sorted((e["core_id"], e["block_idx"], e["pe_id"]) for e in starts) == participants
    (busy_end,) = [e for e in events if e["task_id"] == 0 and e["kind"] == "KERNEL_END"]
    delayed = (busy_end["core_id"], busy_end["pe_id"])
    assert delayed == (2, 3)
    capture = json.loads((tmp_path / "chip_swimlane_records.json").read_text())
    calendar = json.loads((tmp_path / "calendar.json").read_text())
    sync_words = json.loads((tmp_path / "wse_sram.json").read_text())["sync_memory"]["words"]
    assert calendar["sync_words"] == sync_words
    assert all(w["role"] == "completion" for w in sync_words)
    assert all(r["role"] in {"completion", "predecessor"} and r["pe_id"] is None for r in capture["calendar_sync"])
    start_rows = [row for core in calendar["cores"] for row in core if row["task"] == 1]
    assert len(start_rows) == 2 and all(row["sync_start"] == sync and row["thread_pes"] == [2, 3] for row in start_rows)
    inputs = [e for e in members if e["kind"] == "INPUTS_READY"]
    releases = [e for e in members if e["kind"] == "GROUP_START_READY"]
    ready = [e for e in members if e["kind"] == "READY"]
    assert len([e for e in members if e["kind"] == "ROW_BEGIN"]) == 2
    assert len(ready) == (4 if sync else 2)
    if sync:
        assert sorted((e["core_id"], e["block_idx"], e["pe_id"]) for e in inputs) == participants
        (late_input,) = [e for e in inputs if (e["core_id"], e["pe_id"]) == delayed]
        assert busy_end["seq"] < late_input["seq"]
        (release,) = releases
        last_input = max(inputs, key=lambda e: e["seq"])
        assert (release["core_id"], release["pe_id"]) == (last_input["core_id"], last_input["pe_id"])
        assert last_input["seq"] < release["seq"] < min(e["seq"] for e in ready)
        assert {(e["seq"], release["seq"]) for e in inputs} == {edge for edge in edges if edge[1] == release["seq"]}
        assert {(release["seq"], e["seq"]) for e in ready} == {edge for edge in edges if edge[0] == release["seq"]}
    else:
        assert not inputs and not releases
        for start in starts:
            assert (start["seq"] > busy_end["seq"]) == (start["core_id"] == delayed[0])


@pytest.mark.parametrize(
    "sync", [pytest.param(False, marks=pytest.mark.manual(["wsesim"])), True], ids=["independent", "sync_start"]
)
def test_group_predecessor_flows(tmp_path, worker, st_platform, sync):
    handle = worker.register(build(st_platform))
    args, buffers = task_args(worker, sync, 2, 6, False, producer_count=1)
    config = CallConfig()
    config.output_prefix = str(tmp_path)
    config.enable_chip_swimlane = 3
    worker.run(handle, args, config)
    check_outputs(worker, buffers)
    events, edges = read_swimlane(tmp_path, config.enable_chip_swimlane)
    kinds = {event["kind"] for event in events}
    assert {"READ_ROW", "CHECK_PREDECESSORS", "PREPARE_ARGUMENTS", "RETIRE_ROW"} <= kinds
    (producer,) = [e for e in events if e["task_id"] == 0 and e["kind"] == "TASK_DONE"]
    group = [e for e in events if e["task_id"] == 1]
    destinations = [e for e in group if e["kind"] == ("INPUTS_READY" if sync else "READY")]
    expected = [(2, 2), (2, 3), (6, 2), (6, 3)] if sync else [(2, None), (6, None)]
    assert sorted((e["core_id"], e["pe_id"]) for e in destinations) == expected
    group_seqs = {e["seq"] for e in group}
    assert {dst for src, dst in edges if src == producer["seq"] and dst in group_seqs} == {
        e["seq"] for e in destinations
    }
    (tail,) = [e for e in events if e["task_id"] == 2 and e["kind"] == "READY"]
    assert {e["seq"] for e in events if e["task_id"] in (0, 1) and e["kind"] == "TASK_DONE"} == {
        src for src, dst in edges if dst == tail["seq"]
    }


def test_l1_only_measures_kernel_calls(tmp_path, worker, st_platform):
    handle = worker.register(build(st_platform))
    args, buffers = task_args(worker, True, 2, 6, False, producer_count=1)
    config = CallConfig()
    config.output_prefix = str(tmp_path)
    config.enable_chip_swimlane = 1
    worker.run(handle, args, config)
    check_outputs(worker, buffers)
    events, edges = read_swimlane(tmp_path, 1)
    assert {r["kind"] for r in events} == {"KERNEL_BEGIN", "KERNEL_END"}
    assert not edges
