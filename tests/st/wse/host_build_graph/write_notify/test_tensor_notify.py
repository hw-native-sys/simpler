# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tensor notifications unblock ordinary readers independently of kernel completion."""

import json
import os
import sys
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs, TensorArgType

from simpler_setup.environment import PROJECT_ROOT
from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.wse.swimlane import generate_wse_trace
from tests.st.wse.build_profile import build_profile
from tests.st.wse.host_build_graph.scene_helpers import (
    build_callable,
    byte_args,
    capture_config,
    dma_scene_args,
    dma_worker,
    run_with_dma_gate,
)

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@cache
def _program(platform, capacity=4096):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "tensor_notify.cpp",
        [D.IN, D.OUT, D.OUT, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR],
        [
            ("notify_producer.cpp", [D.IN, D.OUT, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT]),
            ("notify_gate.cpp", [D.SCALAR]),
            ("block_reader.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
        ],
        pools=((2, capacity),),
    )


def _check_tensor_flows(path):
    calendar = json.loads((path / "calendar.json").read_text())
    capture = json.loads((path / "chip_swimlane_records.json").read_text())
    expected = {}
    for rows in calendar["cores"]:
        for row in rows:
            for wait in row.get("tensor_waits", []):
                key = (wait["core"], wait["counter_id"], wait["target"])
                producers, readers = expected.setdefault(key, (set(), set()))
                producers.add((wait["task"], wait["block"], wait["slot"], wait["bytes"]))
                readers.add((row["task"], row["block"]))

    trace = generate_wse_trace(capture)["traceEvents"]
    starts = {e["id"]: e["args"]["seq"] for e in trace if e["name"] == "Tensor dependency" and e["ph"] == "s"}
    ends = {e["id"]: e["args"]["seq"] for e in trace if e["name"] == "Tensor dependency" and e["ph"] == "f"}
    arrivals = {e["args"]["seq"]: e["args"] for e in trace if e["name"] == "Tensor ready"}
    assert starts.keys() == ends.keys()
    links = {e["id"]: e for e in trace if e["name"] == "Tensor contribution" and e["ph"] == "s"}
    tips = {e["id"]: e for e in trace if e["name"] == "Tensor contribution" and e["ph"] == "f"}
    assert links.keys() == tips.keys() and not starts.keys() & links.keys()
    for link, event in links.items():
        write = event["args"]
        target = arrivals[tips[link]["args"]["seq"]]
        assert event["ts"] <= tips[link]["ts"]
        assert (write["dst_core"], write["counter_id"], write["target"], write["arrival_seq"]) == (
            target["core_id"],
            target["counter_id"],
            target["target"],
            target["seq"],
        )
        assert (write["task"], write["block_idx"], write["output_slot"]) in {
            (p["task"], p["block"], p["slot"]) for p in target["outputs"]
        }
    assert not any(e["name"].startswith("Tensor ") for e in generate_wse_trace(capture, max_level=1)["traceEvents"])
    edges = []
    for seq, event in arrivals.items():
        key = (event["core_id"], event["counter_id"], event["target"])
        if key not in expected:
            # An output without readers still publishes, but has no outgoing flow.
            assert seq not in starts.values()
            continue
        producers, readers = expected.pop(key)
        assert {(p["task"], p["block"], p["slot"], p["bytes"]) for p in event["outputs"]} == producers
        for row in capture["pe_records"]:
            if (row["task_id"], row.get("block_idx")) in readers and row["kind"] == (
                "INPUTS_READY" if capture["tasks"][row["task_id"]]["sync_start"] else "READY"
            ):
                edges.append((seq, row["seq"]))
    assert not expected
    assert sorted((start, ends[i]) for i, start in starts.items()) == sorted(edges)


def _check_trace(path, mode):
    _check_tensor_flows(path)
    driven = mode != 0
    mixed = mode == 8
    cal = json.loads((path / "calendar.json").read_text())
    rows = sorted(cal["cores"][2], key=lambda row: row["task"])
    b, c, _, d = rows
    assert [r["task"] for r in rows] == [1, 2, 3, 4]
    assert [r["thread_pes"] for r in rows] == [[0], [1], [2], [3]]
    assert cal["waits"][1:3] == ([[], []] if driven else [[0], [0]])
    # Both the explicit control and an ordinary output of the same writer must wait for completion.
    assert cal["waits"][4] == [0]
    (pool,) = json.loads((path / "wse_sram.json").read_text())["hbg_pools"]
    counters = 1 if mixed else 2 if driven else 0
    assert pool["counter_bytes"] == counters * 4
    assert pool["counter_values"] == [1024] * counters
    capture = json.loads((path / "chip_swimlane_records.json").read_text())
    sends = [r for r in capture["dma_records"] if r["phase"] == "submit"]
    if mode in (15, 16):
        (dma,) = sends
        assert (dma["task_id"], dma["block_idx"], dma["output_slot"], dma["output_offset"]) == (0, 0, 1, 0)
        stores = capture["tstore_records"]
        assert [(r["output_slot"], r["output_offset"], r["bytes"]) for r in stores] == [(1, 640, 384), (2, 0, 1024)]
    assert len(sends) == {0: 2, 15: 1, 16: 1}.get(mode, 3)
    _, *events = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())
    begin = {e["task"]: e["seq"] for e in events if e["kind"] == 16}
    end = {e["task"]: e["seq"] for e in events if e["kind"] == 17}
    assert end[0] < begin[4]
    if not driven:
        assert all("tensor_waits" not in r for r in rows)
        assert all("notify_bytes" not in r for r in sends)
        assert end[0] < min(begin[1], begin[2])
        return
    assert max(end[1], end[2]) < end[0]
    writes = [r["last_write_ns"] for r in capture["dma_records"] if "last_write_ns" in r]
    reads = [e["monotonic_ns"] for e in events if e["kind"] == 16 and e["task"] in (1, 2)]
    assert max(writes[:2]) <= min(reads)
    if not mixed and mode < 15:
        assert max(reads) < writes[2]
    assert not b["sync_waits"] and not c["sync_waits"]
    assert b["tensor_waits"] == c["tensor_waits"]
    assert sorted((b["ready_checks"], c["ready_checks"])) == [0, 1]
    (x,) = b["tensor_waits"]
    assert (x["slot"], x["target"]) == (1, 1024)
    if mode in (15, 16):
        assert sends[0]["notify_bytes"] == 640
        (y,) = d["tensor_waits"]
        assert (y["slot"], y["target"]) == (2, 1024) and y["counter"] != x["counter"]
        return
    assert [s["notify_bytes"] for s in sends[:2]] == [512, 512]
    assert sends[0]["dst_counter_offset"] == sends[1]["dst_counter_offset"]
    if mixed:
        assert "tensor_waits" not in d and "notify_bytes" not in sends[2]
    else:
        (y,) = d["tensor_waits"]
        assert (y["slot"], y["target"]) == (2, 1024)
        assert x["counter"] != y["counter"] and sends[2]["notify_bytes"] == 1024
        assert sends[1]["dst_counter_offset"] != sends[2]["dst_counter_offset"]


def test_tensor_notify(tmp_path, st_platform, st_device_ids):
    with ExitStack() as stack:
        gate = os.pipe()
        for fd in gate:
            stack.callback(os.close, fd)
        worker = stack.enter_context(
            Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        )
        worker.init()
        handle = worker.register(_program(st_platform))
        memory = worker.device_memory()
        buffers = [memory.alloc_local([core], shape=(1024,), dtype=DataType.UINT8)[0] for core in (6, 2, 2, 2)]
        # Ordinary, driven, replay, mixed outputs and a run without recording.
        for run, mode in enumerate((0, 1, 1, 8, 1, 15, 16)):
            data = bytearray((i * 13 + run) % 251 for i in range(1024))
            worker.copy_to(buffers[0], data)
            path = tmp_path / str(run)
            path.mkdir()
            args = byte_args(buffers, mode, *(gate if mode else (0, 0)))
            # Arrival progress must also work with both tracing and capture disabled.
            if run == 4:
                worker.submit(handle, args).wait(timeout=30)
            else:
                worker.submit(handle, args, capture_config(path)).wait(timeout=30)
                _check_trace(path, mode)
            for output, expected in zip(buffers[1:], (data, data[512:], data)):
                actual = bytearray(len(expected))
                worker.copy_from(actual, output)
                assert actual == expected
        memory.free_local(buffers)
        worker.unregister(handle)


@pytest.mark.parametrize("mode", [11, 25], ids=["multi-pe-dma", "tstore-only"])
def test_joint_delivery(tmp_path, st_platform, st_device_ids, mode):
    """Both views share a threshold. The pool fits exactly one counter."""
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(_program(st_platform, capacity=2052))
        memory = worker.device_memory()
        buffers = [memory.alloc_local([core], shape=(1024,), dtype=DataType.UINT8)[0] for core in (6, 2, 2, 2)]
        data = bytearray(i % 251 for i in range(1024))
        worker.copy_to(buffers[0], data)
        worker.submit(handle, byte_args(buffers, mode, 0, 0), capture_config(tmp_path)).wait(timeout=30)
        actual = bytearray(1024)
        worker.copy_from(actual, buffers[1])
        assert actual == data
        memory.free_local(buffers)
    (pool,) = json.loads((tmp_path / "wse_sram.json").read_text())["hbg_pools"]
    assert pool["counter_values"] == [2048]
    _check_tensor_flows(tmp_path)
    capture = json.loads((tmp_path / "chip_swimlane_records.json").read_text())
    if mode == 25:
        assert not capture.get("dma_records")
        assert [(s["output_slot"], s["bytes"]) for s in capture["tstore_records"]] == [(1, 1024), (2, 1024)]
    else:
        sends = [s for s in capture["dma_records"] if s["phase"] == "submit"]
        assert sorted((r["output_slot"], r["pe_id"], r["output_offset"]) for r in sends) == [
            (1, 0, 0),
            (1, 1, 512),
            (2, 0, 0),
            (2, 1, 512),
        ]
    (row,) = json.loads((tmp_path / "calendar.json").read_text())["cores"][2]
    assert row["ready_checks"] == 1
    assert [(x["slot"], x["bytes"], x["target"]) for x in row["tensor_waits"]] == [(1, 1024, 2048), (2, 1024, 2048)]


@pytest.mark.parametrize("limited", [False, pytest.param(True, marks=pytest.mark.manual(["wsesim"]))])
def test_notify_counter_ownership(tmp_path, st_platform, st_device_ids, limited, monkeypatch, capfd):
    if limited:
        config = json.loads((PROJECT_ROOT / "src/wse/platform/config/default_simulation.json").read_text())
        config["hardware"].update(core_count=8, notify_counters_per_core=[0, 0, 2, 1, 0, 0, 0, 0])
        path = tmp_path / "limits.json"
        path.write_text(json.dumps(config))
        profile = build_profile(path, tmp_path / "runtime")
        monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))

    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "counter_ownership.cpp",
        [D.IN, D.OUT, D.OUT, D.OUT, D.SCALAR],
        [
            ("notify_producer.cpp", [D.IN, D.OUT, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT]),
        ],
        pools=((2, 4096), (3, 4096)),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        buffers = [memory.alloc_local([core], shape=(1024,), dtype=DataType.UINT8)[0] for core in (6, 2, 3, 2)]
        data = bytearray((i * 13) % 251 for i in range(1024))
        worker.copy_to(buffers[0], data)
        handle = worker.register(program)
        if limited:
            # Core 3 has no second slot and cannot borrow the free slot on Core 2.
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, byte_args(buffers, 3), capture_config(tmp_path)).wait(timeout=30)
            assert "counters exhausted on Core 3 capacity=1" in capfd.readouterr().err
            assert not (tmp_path / "wse_events.jsonl").exists()
        worker.submit(handle, byte_args(buffers, 2), capture_config(tmp_path)).wait(timeout=30)
        for output in buffers[1:]:
            actual = bytearray(len(data))
            worker.copy_from(actual, output)
            assert actual == data
        memory.free_local(buffers)
        worker.unregister(handle)

    calendar = json.loads((tmp_path / "calendar.json").read_text())
    pools = {p["core"]: p for p in json.loads((tmp_path / "wse_sram.json").read_text())["hbg_pools"]}
    readers = {(core, tuple(row["thread_pes"])): row for core in (2, 3) for row in calendar["cores"][core]}
    (x,) = readers[2, (0,)]["tensor_waits"]
    (y,) = readers[3, (0,)]["tensor_waits"]
    (z,) = readers[2, (1,)]["tensor_waits"]
    assert [(w["core"], w["counter_id"]) for w in (x, y, z)] == [(2, 0), (3, 0), (2, 1)]
    assert len({w["counter"] for w in (x, y, z)}) == 3
    for core, count in ((2, 2), (3, 1)):
        pool = pools[core]
        assert pool["counter_count"] == count <= pool["counter_capacity"]
        if limited:
            assert pool["counter_capacity"] == count
        assert pool["counter_values"] == [1024] * count
    for wait in (x, y, z):
        pool = pools[wait["core"]]
        assert wait["counter"] == pool["base"] + pool["bytes"] - pool["counter_bytes"] + 4 * wait["counter_id"]


@cache
def _block_program(platform, pool_core):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "block_notify.cpp",
        [D.IN, D.IN, D.OUT, D.OUT] + [D.SCALAR] * 5,
        [
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("block_reader.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("notify_gate.cpp", [D.SCALAR]),
        ],
        pools=((pool_core, 128 * 1024), (3, 4096)),
    )


@pytest.mark.parametrize(
    ("mode", "expected_waits", "ticks"),
    [
        pytest.param(0, [[0], [1]], [1, 1], id="distinct"),
        pytest.param(1, [[0], [0, 1]], [1, 2], id="same-core"),
        pytest.param(2, [[0, 1], [0, 1]], [1, 1], id="sync-start"),
        pytest.param(3, [[0, 1], [0, 1]], [1, 2], id="shared"),
        pytest.param(4, [[], [0]], [2, 2], id="group"),
        pytest.param(5, None, None, id="group-tasks"),
        pytest.param(6, None, None, id="fanout"),
        pytest.param(7, None, None, id="fanout-permuted"),
        pytest.param(8, None, None, id="group-successor"),
        pytest.param(9, [[0], [0, 1]], [1, 2], id="reverse-rows"),
    ],
)
def test_block_tensor_notify(tmp_path, st_platform, st_device_ids, mode, expected_waits, ticks):
    with ExitStack() as stack:
        start, finish = os.pipe(), os.pipe()
        for fd in (*start, *finish):
            stack.callback(os.close, fd)
        worker = stack.enter_context(
            Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        )
        worker.init()
        pool_core = 0 if mode == 8 else 2
        handle = worker.register(_block_program(st_platform, pool_core))
        memory = worker.device_memory()
        other_core = pool_core if mode in (1, 3, 8, 9) else 3
        source_cores = {4: (2, 2), 5: (6, 3), 8: (2, 2), 9: (6, 6)}.get(mode, (6, 7))
        fanout = mode in (6, 7)
        size = 128 * 512 if fanout else 1024
        sources = [memory.alloc_local([c], shape=(512,), dtype=DataType.UINT8)[0] for c in source_cores]
        outputs = [memory.alloc_local([c], shape=(size,), dtype=DataType.UINT8)[0] for c in (pool_core, other_core)]
        data = bytearray(i % 251 for i in range(1024))
        args = TaskArgs()
        for i, source in enumerate(sources):
            worker.copy_to(source, data[512 * i : 512 * (i + 1)])
            args.add_tensor(source.tensor((512,), DataType.UINT8), TensorArgType.INPUT)
        for output in outputs:
            args.add_tensor(output.tensor((size,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        for value in (mode, *start, *finish):
            args.add_scalar(value)
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=30)
        expected = [data] if mode == 3 else [data[:512], data if mode == 1 else data[512:]]
        if mode == 5:
            expected = [data[:512] * 2, data[512:]]
        if fanout:
            expected = [data[:512] * 128]
        if mode == 9:
            expected = [data, data[:512]]
        for i, value in enumerate(expected):
            actual = bytearray(len(value))
            worker.copy_from(actual, outputs[i])
            assert actual == value
        memory.free_local([*sources, *outputs])
        worker.unregister(handle)

    _check_block_calendar(tmp_path, mode, other_core, expected_waits, ticks)
    _check_tensor_flows(tmp_path)


def _check_block_calendar(tmp_path, mode, other_core, expected_waits, ticks):
    cal = json.loads((tmp_path / "calendar.json").read_text())
    if mode == 8:
        rows = cal["cores"][0]
        assert [(r["task"], r["block"]) for r in rows] == [(0, 0), (3, 0), (4, 0), (4, 1)]
        assert cal["waits"] == [[], [], [], [], [2]]
        for i, row in enumerate(rows[2:]):
            (wait,) = row["tensor_waits"]
            assert (wait["task"], wait["block"]) == (1, i)
        return
    if mode == 5:
        assert [row["task"] for row in cal["cores"][3]] == [2, 3]
        assert cal["cores"][2][0]["tick"] == 1
        assert cal["waits"] == [[], [], [0], [1], [1, 2]]
        assert not any(row["sync_start"] for core in cal["cores"] for row in core)
        return
    if mode in (6, 7):
        rows = cal["cores"][2]
        assert len(rows) == 128 and all(len(row["tensor_waits"]) == 128 for row in rows)
        assert cal["tensor_wait_bytes"] <= (16 if mode == 6 else 128 * 3 * 16)
        # The shared runtime table must not reorder the declared inputs in the calendar.
        assert all(row["tensor_waits"][0]["block"] == (row["block"] if mode == 7 else 0) for row in rows)
        memory = json.loads((tmp_path / "wse_sram.json").read_text())
        deps = [s["bytes"] for s in memory["sections"] if s["owner"] == 2 and s["name"] == "dependencies"]
        assert deps == [16]
        # All 128 output views use one receiver slot.
        assert sum(s["bytes"] for s in memory["sections"] if s["owner"] == 2 and s["name"] == "notifications") == 8
        assert cal["waits"] == [[], []] and not cal["sync_words"]
        assert [row["ready_checks"] for row in rows] == [1] + [0] * 127
        assert {(w["counter_id"], w["bytes"], w["target"]) for w in rows[0]["tensor_waits"]} == {(0, 512, 65536)}
        (pool,) = [p for p in memory["hbg_pools"] if p["core"] == 2]
        assert pool["counter_count"] == 1 and pool["counter_values"] == [65536]
        return
    if mode == 4:
        assert cal["waits"] == [[], [0], []]
        writer, left = cal["cores"][2]
        (right,) = cal["cores"][3]
        assert writer["task"] == 1 and writer["tick"] < left["tick"]
        assert [row["tick"] for row in (left, right)] == ticks
        assert [[w["block"] for w in row.get("tensor_waits", [])] for row in (left, right)] == expected_waits
        for row in (left, right):
            assert row["task"] == 2 and not row["sync_start"] and not row["sync_waits"]
        (wait,) = right["tensor_waits"]
        assert wait["task"] == 1 and wait["core"] == 3
        return
    assert cal["waits"] == [[], [], [1]]
    rows = cal["cores"][2] if other_core == 2 else [cal["cores"][2][0], cal["cores"][other_core][0]]
    assert [r["block"] for r in rows] == ([1, 0] if mode == 9 else [0, 1])
    assert all(r["thread_pes"] == [r["block"]] for r in rows)
    assert [r["ready_checks"] for r in rows] == {2: [2, 2], 3: [1, 0]}.get(mode, [1, 1])
    assert all(r["task"] == 1 and not r["sync_waits"] for r in rows)
    waits = [[w["block"] for w in row["tensor_waits"]] for row in rows]
    assert waits == expected_waits
    assert [r["tick"] for r in rows] == ticks
    events = [json.loads(line) for line in (tmp_path / "wse_events.jsonl").read_text().splitlines()[1:]]
    if mode == 9:
        ended = [e for e in events if e["task"] == 1 and e["kind"] == 5]
        (done,) = [e for e in events if e["task"] == 1 and e["kind"] == 6]
        (successor,) = [e for e in events if e["task"] == 2 and e["kind"] == 4]
        assert len(ended) == 2 and done["block"] == 0
        assert max(r["seq"] for r in ended) < done["seq"] < successor["seq"]
        return
    begin = {e["block"]: e["monotonic_ns"] for e in events if e["task"] == 1 and e["kind"] == 16}
    dma = json.loads((tmp_path / "chip_swimlane_records.json").read_text())["dma_records"]
    writes = {r["pe_id"]: r["last_write_ns"] for r in dma if "last_write_ns" in r}
    end = {e["block"]: e["monotonic_ns"] for e in events if e["task"] == 0 and e["kind"] == 17}
    assert max(begin.values()) < min(end.values())
    if mode < 2:
        assert writes[0] <= begin[0] < writes[1] <= begin[1]
    else:
        assert max(writes.values()) <= min(begin.values())
    if mode == 2:
        (release,) = [e for e in events if e["task"] == 1 and e["kind"] == 19]
        assert release["monotonic_ns"] <= min(begin.values())


def test_split_tensor_notify(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "split_notify.cpp",
        [D.IN, D.IN, D.OUT, D.OUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR],
        [
            ("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            ("copy.cpp", [D.IN, D.OUT, D.IN]),
            ("notify_gate.cpp", [D.SCALAR]),
        ],
        pools=((2, 4096),),
    )
    with ExitStack() as stack:
        start, finish = os.pipe(), os.pipe()
        for fd in (*start, *finish):
            stack.callback(os.close, fd)
        worker = stack.enter_context(
            Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        )
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        sources = memory.alloc_local([6, 7], shape=(512,), dtype=DataType.UINT8)
        outputs = [memory.alloc_local([2], shape=(1024,), dtype=DataType.UINT8)[0] for _ in range(2)]
        data = bytearray((i * 13) % 251 for i in range(1024))
        args = TaskArgs()
        for source, values in zip(sources, (data[512:], data[:512])):
            worker.copy_to(source, values)
            args.add_tensor(source.tensor((512,), DataType.UINT8), TensorArgType.INPUT)
        for output in outputs:
            args.add_tensor(output.tensor((1024,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        for fd in (*start, *finish):
            args.add_scalar(fd)
        worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=30)
        for output, expected in zip(outputs, (data[512:], data)):
            actual = bytearray(len(expected))
            worker.copy_from(actual, output)
            assert actual == expected
        memory.free_local([*sources, *outputs])
        worker.unregister(handle)

    cal = json.loads((tmp_path / "calendar.json").read_text())
    assert cal["waits"][:4] == [[], [], [], []]
    part, whole = cal["cores"][2]
    assert [part["thread_pes"], whole["thread_pes"]] == [[0], [1]]
    assert not part["sync_waits"] and not whole["sync_waits"]
    (right,) = part["tensor_waits"]
    both = whole["tensor_waits"]
    assert right["task"] == 0 and right in both
    assert sorted(w["task"] for w in both) == [0, 1]
    assert len({w["counter"] for w in both}) == 2
    assert {(w["core"], w["counter_id"]) for w in both} == {(2, 0), (2, 1)}
    assert all(w["target"] == 512 for w in both)
    (pool,) = json.loads((tmp_path / "wse_sram.json").read_text())["hbg_pools"]
    assert pool["counter_values"] == [512, 512]

    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    end = {e["task"]: e["monotonic_ns"] for e in events if e["kind"] == 17}
    begins = {e["task"]: e["monotonic_ns"] for e in events if e["kind"] == 16}
    capture = json.loads((tmp_path / "chip_swimlane_records.json").read_text())
    writes = {d["pe_id"]: d["last_write_ns"] for d in capture["dma_records"] if "last_write_ns" in d}
    assert writes[0] <= begins[2] <= end[2] <= writes[1] <= begins[3]
    assert end[3] <= min(end[0], end[1])


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        pytest.param(2, "expected=1024 actual=512", id="short"),
        pytest.param(3, "requires an original output argument", id="input"),
        pytest.param(4, "requires an original output argument", id="copy"),
        pytest.param(5, "exceeds a contiguous output", id="overflow"),
        pytest.param(6, "unwritten data-driven WSE Tensor", id="gap"),
        pytest.param(7, "overlapping data-driven WSE outputs", id="overlap"),
        pytest.param(9, "expected=1024 actual=512", id="shared-short"),
        pytest.param(10, "notification exceeds its view", id="shared-overpayment"),
        pytest.param(12, "notification exceeds its view", id="exclusive-overpayment"),
        pytest.param(18, "kernel must consume its DMA tickets", id="port-ticket"),
        pytest.param(19, "DMA port requires the executing PE", id="port-wrong-pe"),
        pytest.param(20, "Invalid contiguous copy", id="short-auto-copy"),
        pytest.param(17, "notification exceeds its view", id="store-overpayment"),
        pytest.param(13, "Tensor wait must use a local counter", id="remote-reader"),
        pytest.param(14, "Tensor wait must use a local counter", id="remote-shared-reader"),
    ],
)
def test_reject_invalid_notify(tmp_path, st_platform, st_device_ids, capfd, mode, reason):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(_program(st_platform))
        memory = worker.device_memory()
        buffers = [memory.alloc_local([core], shape=(1024,), dtype=DataType.UINT8)[0] for core in (6, 2, 2, 2)]
        with pytest.raises(RunPreparationRefused if mode in (6, 7, 13, 14) else RuntimeError):
            worker.submit(handle, byte_args(buffers, mode, 0, 0), capture_config(tmp_path)).wait(timeout=30)
        if mode in (13, 14):
            assert reason in (tmp_path / "wse_prepare_error.txt").read_text()
            assert not (tmp_path / "wse_events.jsonl").exists()
        else:
            assert reason in capfd.readouterr().err


@pytest.mark.skipif(sys.platform != "linux", reason="The DMA gate uses Linux LD_PRELOAD")
def test_readers_release_full_dma_queue(tmp_path, st_platform, st_device_ids, pytestconfig):
    """X readers finish while both DMA tickets for Y are held by the same producer."""
    run_with_dma_gate(__spec__.name, pytestconfig.rootpath, tmp_path, st_platform, st_device_ids[0])
    _check_tensor_flows(tmp_path)
    capture = json.loads((tmp_path / "chip_swimlane_records.json").read_text())
    sends = [r for r in capture["dma_records"] if r["phase"] == "submit"]
    assert {r["slot"] for r in sends} == {0, 1}
    x, y = capture["tensor_arrivals"]
    assert [r["outputs"][0]["slot"] for r in (x, y)] == [1, 2]
    assert max(r["monotonic_ns"] for r in sends) <= x["monotonic_ns"]
    finished = {r["task_id"]: r["seq"] for r in capture["pe_records"] if r["kind"] == "TASK_DONE"}
    ready = {r["task_id"]: r["seq"] for r in capture["pe_records"] if r["kind"] == "READY"}
    assert max(finished[1], finished[2]) < y["seq"] < ready[4]
    assert finished[0] < ready[4]


if __name__ == "__main__":
    platform, device, root, *_ = dma_scene_args()
    with dma_worker(platform, device) as (worker, release):
        memory = worker.device_memory()
        buffers = [memory.alloc_local([c], shape=(1024,), dtype=DataType.UINT8)[0] for c in (6, 2, 2, 2)]
        data = bytearray(i % 251 for i in range(1024))
        worker.copy_to(buffers[0], data)
        handle = worker.register(_program(platform))
        worker.submit(handle, byte_args(buffers, 24, 0, release), capture_config(root)).wait(timeout=30)
        for output, expected in zip(buffers[1:], (data, data[512:], data)):
            actual = bytearray(len(expected))
            worker.copy_from(actual, output)
            assert actual == expected
        memory.free_local(buffers)
