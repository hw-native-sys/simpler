# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared deliveries are one HBG task, including local contributions."""

import json
from pathlib import Path

import pytest
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused, TaskArgs, TensorArgType

from simpler_setup.tools.wse.swimlane import generate_wse_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def test_collective(tmp_path, st_platform, st_device_ids, request):
    level = requested_chip_level(request, default=2)
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.IN, D.OUT, D.OUT],
        [],
        pools=((0, 132), (36, 132)),
    )
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as worker:
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        args = TaskArgs()
        addresses = []
        for i, core in enumerate((0, 36, 0, 36)):
            size = 16 if i < 2 else 32
            addr = memory.alloc_local([core], shape=(size,), dtype=DataType.FLOAT32)[0]
            addresses.append(addr)
            worker.copy_to(addr, bytearray(range(64 * i, 64 * i + 64)) if i < 2 else bytearray(128))
            tag = TensorArgType.INPUT if i < 2 else TensorArgType.OUTPUT
            args.add_tensor(addr.tensor((size,), DataType.FLOAT32), tag)
        worker.submit(handle, args, capture_config(tmp_path, level)).wait(timeout=60)
        for addr in addresses[2:]:
            result = bytearray(128)
            worker.copy_from(result, addr)
            assert result == bytearray(range(128))
        memory.free_local(addresses)
    calendar = json.loads((tmp_path / "calendar.json").read_text())
    assert calendar["waits"] == [[], [], []]
    assert len(calendar["transfers"]) == 6
    for i, core in enumerate((0, 36)):
        assert calendar["pes"][core][1][0]["block"] == i
        (reader,) = calendar["pes"][core][0]
        (wait,) = reader["arrival_waits"]
        assert (wait["task"], wait["arrival"], wait["target"]) == (0, i, 64)
    _, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    assert sorted(e["task"] for e in events if e["kind"] == 6) == [0, 1, 2]
    assert sorted(e["arrival"] for e in events if e["kind"] == 30) == [0, 1]
    plans = [json.loads(line) for line in (tmp_path / "wse_plan.jsonl").read_text().splitlines()]
    assert [p["moves"] for p in plans] == [4, 1, 1]
    assert plans[0]["blocks"] == plans[0]["remote"] == plans[0]["segments"] == 2
    assert [(a["core"], a["bytes"], a["source_blocks"]) for a in plans[0]["arrivals"]] == [
        (0, 64, [0, 1]),
        (36, 64, [0, 1]),
    ]
    if level >= 2:
        capture = json.loads((tmp_path / "chip_swimlane_records.json").read_bytes())
        _check_trace(capture)


def _check_trace(capture):
    trace = generate_wse_trace(capture)["traceEvents"]
    payloads = [e["args"] for e in trace if e["name"] == "Payload written"]
    assert sorted((p["source_block"], p["move"], p["arrival"], p["dst_core"]) for p in payloads) == [
        (0, 1, 1, 36),
        (1, 0, 0, 0),
    ]
    readers = [e["args"] for e in trace if e["name"] == "Ready" and e["args"]["task"] in (1, 2)]
    assert sorted((r["task"], r["wait_refs"]) for r in readers) == [
        (1, [{"task": 0, "arrival": 0}]),
        (2, [{"task": 0, "arrival": 1}]),
    ]
    records = capture["pe_records"]
    visible = next(r for r in records if r["kind"] == "COMM_ARRIVED")
    with pytest.raises(ValueError, match="duplicate WSE arrival"):
        generate_wse_trace(dict(capture, pe_records=[*records, visible]))
    with pytest.raises(ValueError, match="missing WSE arrival"):
        generate_wse_trace(dict(capture, pe_records=[r for r in records if r is not visible]))


def test_collective_counter_reuse(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "rounds.cpp",
        [D.IN, D.IN, D.OUT, D.SCALAR],
        [],
        pools=((72, 8),),
    )
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as worker:
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        inputs = memory.alloc_local([0, 36], shape=(16,), dtype=DataType.FLOAT32)
        (output,) = memory.alloc_local([72], shape=(64,), dtype=DataType.FLOAT32)
        for i, source in enumerate(inputs):
            worker.copy_to(source, bytearray(range(64 * i, 64 * i + 64)))
        # Reject a missing half, overlap, wrong source Core, empty arrival and stale reference.
        for mode in (2, 3, 4, 5, 6, 1, 0):
            args = TaskArgs()
            for source in inputs:
                args.add_tensor(source.tensor((16,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(output.tensor((64,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(mode)
            worker.copy_to(output, bytearray(256))
            if mode >= 2:
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=60)
                assert not worker._run_local_allocations
            else:
                capture = tmp_path / str(mode)
                capture.mkdir()
                worker.submit(handle, args, capture_config(capture, 2)).wait(timeout=60)
                _check_rounds(capture, ordered=mode == 0)
            actual = bytearray(256)
            worker.copy_from(actual, output)
            assert actual == (bytearray(256) if mode >= 2 else bytearray(range(128)) * 2)
        memory.free_local([*inputs, output])


def _check_rounds(directory, *, ordered):
    plans = [json.loads(line) for line in (directory / "wse_plan.jsonl").read_text().splitlines()]
    first, second = [p["arrivals"][0] for p in plans]
    for entry in (first, second):
        assert entry["bytes"] == 128 and entry["source_blocks"] == [0, 1]
    assert first["target"] == 128 and first["generation"] == 0
    assert (first["counter"] == second["counter"]) == ordered
    assert (second["target"], second["generation"]) == ((256, 1) if ordered else (128, 0))
    capture = json.loads((directory / "chip_swimlane_records.json").read_bytes())
    trace = generate_wse_trace(capture)["traceEvents"]
    senders = [e["args"] for e in trace if e["name"] == "Ready" and e["args"]["task"] == 1]
    assert sorted(r["block_idx"] for r in senders if r.get("wait_refs")) == ([0, 1] if ordered else [0])


def test_collective_alias_forwarding(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "forward.cpp",
        [D.IN, D.OUT, D.OUT, D.SCALAR],
        [],
        pools=((0, 132), (72, 4)),
    )
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as worker:
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        addresses = memory.alloc_local([36, 72, 0], shape=(32,), dtype=DataType.FLOAT32)
        for peer_first in (0, 1):
            expected = bytearray(range(peer_first, peer_first + 128))
            worker.copy_to(addresses[0], expected)
            args = TaskArgs()
            for i, address in enumerate(addresses):
                tag = TensorArgType.INPUT if i == 0 else TensorArgType.OUTPUT_EXISTING
                args.add_tensor(address.tensor((32,), DataType.FLOAT32), tag)
            args.add_scalar(peer_first)
            path = tmp_path / str(peer_first)
            path.mkdir()
            worker.submit(handle, args, capture_config(path, 2)).wait(timeout=60)
            for dst in addresses[1:]:
                actual = bytearray(128)
                worker.copy_from(actual, dst)
                assert actual == expected
            calendar = json.loads((path / "calendar.json").read_bytes())
            for pe in (0, 1):
                sender = next(row for row in calendar["pes"][0][pe] if row["task"] == 1)
                assert [(ref["task"], ref["arrival"]) for ref in sender["arrival_waits"]] == [(0, 0)]
        memory.free_local(addresses)
