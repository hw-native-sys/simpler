# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise scheduler-owned SRAM and cross-region DMA without a communication kernel."""

import json
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, convert_swimlane

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def _check_transfer_events(out, submits, dest):
    header, *events = map(json.loads, (out / "wse_events.jsonl").read_text().splitlines())
    assert {"dispatch_id", "run_generation", "slot"} <= header.keys()
    sent = [event for event in events if event["kind"] == 29]
    ready = [event for event in events if event["kind"] == 30]
    released = [event for event in events if event["kind"] == 31]
    assert len(sent) == len(released) == len(submits) == 5
    assert {(e["transfer_id"], e["segment"]) for e in sent} == {(2, 0), (3, 0), (3, 1), (3, 2), (3, 3)}
    requests = {(e["core_id"], e["request_id"]) for e in submits}
    for group in (sent, released):
        assert {(e["core"], e["request_id"]) for e in group} == requests
    for task, segments in ((2, 1), (3, 4)):
        # A send consumes its own ticket before issuing another segment or retiring the row.
        timeline = sorted((e["seq"], e["kind"], e["segment"]) for e in sent + released if e["task"] == task)
        assert [(kind, index) for _, kind, index in timeline] == [
            (kind, index) for index in range(segments) for kind in (29, 31)
        ]
        (returned,) = [e["seq"] for e in events if e["task"] == task and e["kind"] == 36]
        (retired,) = [e["seq"] for e in events if e["task"] == task and e["kind"] == 28]
        assert timeline[-1][0] < returned < retired
    assert all(e["generation"] == 0 for e in sent + ready + released)
    assert sorted((e["transfer_id"], e["core"], e["target"]) for e in ready) == [(2, dest, 2048), (3, dest, 1024)]

    for event in events:
        if event["kind"] in (6, 30) and event["task"] in (2, 3):
            assert event["core"] == dest and event["pe"] is None and event["source"] == "receiver"


def _check_receiver_trace(out, capture, dest):
    rows = capture["pe_records"]
    assert not any(row["core_id"] == dest and row["pe_id"] == 0 for row in rows)
    arrivals = [r for r in rows if r["kind"] == "COMM_ARRIVED"]
    assert sorted((r["task_id"], r["target"]) for r in arrivals) == [(2, 2048), (3, 1024)]
    assert all(r["pe_id"] is None and r["core_id"] == dest for r in arrivals)
    trace = convert_swimlane(out)["traceEvents"]
    lanes = {e["tid"]: e["args"]["name"] for e in trace if e["name"] == "thread_name"}
    starts = {e["id"]: e for e in trace if e["ph"] == "s"}
    ends = {e["id"]: e for e in trace if e["ph"] == "f"}
    assert starts.keys() == ends.keys()
    visible = [e for e in trace if e.get("cat") == "wse.receiver"]
    assert sorted(e["args"]["task"] for e in visible) == [2, 3]
    for event in visible:
        assert lanes[event["tid"]] == f"Core {dest} / Receiver"
        seq = event["args"]["seq"]
        task = event["args"]["task"]
        source, count = (0, 1) if task == 2 else (36, 4)
        incoming = [starts[k] for k, v in ends.items() if v["name"] == "DMA visibility" and v["args"]["seq"] == seq]
        assert sorted(e["args"]["segment"] for e in incoming) == list(range(count))
        assert all(lanes[e["tid"]] == f"Core {source} / DMA" and e["ts"] <= event["ts"] for e in incoming)
        outgoing = [ends[k] for k, v in starts.items() if v["name"] == "dependency" and v["args"]["seq"] == seq]
        assert [lanes[e["tid"]] for e in outgoing] == [f"Core {dest} / Executor"]
        assert all(e["ts"] >= event["ts"] for e in outgoing)


def test_two_writers_one_storage(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.IN, D.OUT, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT])],
        pools=((0, 4096), (36, 4096), (lambda args: args.scalar(0), 4096)),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        handle = worker.register(program)
        for dest in (72, 108):
            cores = [0, 36, dest]
            io = memory.alloc_local(cores, shape=(3072,), dtype=DataType.UINT8)
            (workspace,) = memory.alloc_local([dest], shape=(1024,), dtype=DataType.UINT8)
            worker.copy_to(workspace, bytearray(b"begin"))
            worker.copy_to(workspace + (workspace.nbytes - 3), bytearray(b"end"))
            args = TaskArgs()
            expected = bytes((i * 31 + dest) % 251 for i in range(3072))
            worker.copy_to(io[0], bytearray(expected[:2048]))
            worker.copy_to(io[1], bytearray(expected[2048:]))
            for i, size in enumerate((2048, 1024, 3072)):
                args.add_tensor(
                    io[i].tensor((size,), DataType.UINT8),
                    TensorArgType.INPUT if i < 2 else TensorArgType.OUTPUT_EXISTING,
                )
            args.add_scalar(dest)
            out = tmp_path / str(dest)
            out.mkdir()
            config = capture_config(out)
            worker.submit(handle, args, config).wait(timeout=60)
            result = bytearray(3072)
            worker.copy_from(result, io[2])
            assert result == expected
            report = json.loads((out / "wse_sram.json").read_text())
            partitions = {r["core"]: r for r in report["hbg_layout"]}
            assert (args.tensor_count(), args.scalar_count(), args.scalar(0)) == (3, 1, dest)
            (scratch,) = (row for row in partitions[dest]["fixed_ranges"] if row["base"] == workspace.base)
            assert (scratch["base"], scratch["bytes"]) == (workspace.base, 1024)
            assert partitions[dest]["counter_bytes"] == 8
            assert len(cores) == len(io)
            for core, fixed in zip(cores, io):
                layout = partitions[core]
                assert layout["fixed_ranges"][0]["base"] == fixed.base
                assert len(layout["fixed_ranges"]) == (2 if core == dest else 1)
                assert layout["pool_base"] == fixed.base + fixed.nbytes + (1024 if core == dest else 0)
                assert layout["pool_bytes"] == 4096
            recycled = memory.alloc_local(cores, shape=(4096,), dtype=DataType.UINT8)
            assert len(recycled) == len(cores)
            for core, block in zip(cores, recycled):
                assert block.base == partitions[core]["pool_base"]
                assert block.identity.buffer_id != partitions[core]["pool_identity"]["buffer_id"]
            memory.free_local(recycled)
            for offset, guard in ((0, b"begin"), (workspace.nbytes - 3, b"end")):
                check = bytearray(len(guard))
                worker.copy_from(check, workspace + offset)
                assert check == guard
            roots = {r["core"]: r for r in report["intermediates"]}
            assert {c: r["bytes"] for c, r in roots.items()} == {0: 2048, 36: 1024, dest: 3072}
            cal = json.loads((out / "calendar.json").read_text())
            assert [sorted(x) for x in cal["waits"]] == [[], [], [0], [1], [2, 3]]
            first, second = cal["transfers"]
            assert first["src"] == roots[0]["address"]
            assert second["src"] == roots[36]["address"]
            assert first["dst"] == roots[dest]["address"] == second["dst"] - 2048
            bindings = cal["bindings"]
            assert [b["kind"] for b in bindings] == [
                "compute",
                "compute",
                "communication",
                "communication",
                "compute",
            ]
            assert [b["blocks"][0]["core"] for b in bindings] == [0, 36, 0, 36, dest]
            received = bindings[4]["blocks"][0]["views"][0]
            assert (received["base"], received["offset"], received["span"]) == (first["dst"], 0, 3072)
            right = bindings[3]["blocks"][0]["views"][1]
            assert (right["base"], right["offset"], right["span"]) == (first["dst"], 2048, 1024)
            (consumer,) = cal["cores"][dest]
            assert sorted(consumer["thread_pes"]) == [2, 3]
            assert not consumer["sync_waits"]
            assert {w["task"]: w["bytes"] for w in consumer["arrival_waits"]} == {2: 2048, 3: 1024}
            capture = json.loads((out / "chip_swimlane_records.json").read_text())
            submits = [entry for entry in capture["dma_records"] if entry["phase"] == "submit"]
            _check_transfer_events(out, submits, dest)
            _check_receiver_trace(out, capture, dest)
            assert sorted(e["notify_bytes"] for e in submits) == [256] * 4 + [2048]
            assert all(e["src_device_id"] == e["dst_device_id"] == st_device_ids[0] for e in submits)
            memory.free_local([*io, workspace])
