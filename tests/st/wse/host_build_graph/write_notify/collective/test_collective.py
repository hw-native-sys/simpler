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
import os
from contextlib import ExitStack
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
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
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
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
        send, consume = calendar["cores"][core]
        assert send["block"] == i
        (wait,) = consume["tensor_waits"]
        assert (wait["task"], wait["output"], wait["target"], wait["counter_id"]) == (0, i, 64, 0)
    events = list(map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines()[1:]))
    assert sorted(e["task"] for e in events if e["kind"] == 6) == [0, 1, 2]
    assert sorted(e["output"] for e in events if e["kind"] == 30) == [0, 1]
    if level >= 2:
        capture = json.loads((tmp_path / "chip_swimlane_records.json").read_bytes())
        assert capture["metadata"]["wse_swimlane_version"] == 4
        trace = generate_wse_trace(capture)["traceEvents"]
        payloads = [e["args"] for e in trace if e["name"] == "Payload written"]
        assert sorted((p["source_block"], p["move"], p["output"], p["dst_core"]) for p in payloads) == [
            (0, 1, 1, 36),
            (1, 0, 0, 0),
        ]
        assert sum(e["name"] == "communication output" and e["ph"] == "f" for e in trace) == 2


@pytest.mark.parametrize("slow", [pytest.param(3, id="local"), pytest.param(4, id="remote")])
def test_independent_outputs(tmp_path, st_platform, st_device_ids, slow):
    kernels = Path(__file__).parent / "kernels"
    program = build_callable(
        st_platform,
        kernels,
        "delivery.cpp",
        [D.IN, D.IN, D.IN, D.OUT, D.OUT] + [D.SCALAR] * 3,
        [
            (kernels.parents[1] / "kernels/split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            (kernels.parents[1] / "kernels/block_reader.cpp", [D.IN, D.IN, D.OUT, D.SCALAR, D.SCALAR]),
            (kernels.parents[1] / "kernels/notify_gate.cpp", [D.SCALAR]),
        ],
        pools=tuple((core, 4096) for core in (0, 2, 3, 4)),
    )
    with ExitStack() as stack:
        gate = os.pipe()
        for fd in gate:
            stack.callback(os.close, fd)
        worker = stack.enter_context(
            Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        )
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        args = TaskArgs()
        buffers = []
        for i, core in enumerate((6, 1, 7, 2, 3)):
            size = 512 if i < 3 else 1024
            buf = memory.alloc_local([core], shape=(size,), dtype=DataType.UINT8)[0]
            buffers.append(buf)
            args.add_tensor(
                buf.tensor((size,), DataType.UINT8), TensorArgType.INPUT if i < 3 else TensorArgType.OUTPUT_EXISTING
            )
        for value in (slow, *gate):
            args.add_scalar(value)
        for level in (0, 2):
            data = bytearray((i + level) % 251 for i in range(1536))
            for i, src in enumerate(buffers[:3]):
                worker.copy_to(src, data[512 * i : 512 * (i + 1)])
            config = capture_config(tmp_path, level) if level else None
            worker.submit(handle, args, config).wait(timeout=30)
            for i, out in enumerate(buffers[3:]):
                actual = bytearray(1024)
                worker.copy_from(actual, out)
                assert actual == data[512 * i : 512 * i + 1024]
        memory.free_local(buffers)
    calendar = json.loads((tmp_path / "calendar.json").read_bytes())
    assert calendar["waits"] == [[], [], [], [], [2]]
    for i, core in enumerate((2, 3)):
        reader = next(row for row in calendar["cores"][core] if row["task"] == 3)
        (wait,) = reader["tensor_waits"]
        assert not reader["sync_waits"] and reader["ready_checks"] == 1
        assert (wait["output"], wait["target"]) == (i, 512 if i and slow == 3 else 1024)
    # A whole-Task successor on a third Core must join both outputs.
    (join,) = calendar["cores"][8]
    assert [word["task_id"] for word in join["sync_waits"]] == [2]
    assert not join.get("arrival_waits")
    events = json.loads((tmp_path / "chip_swimlane_records.json").read_bytes())["pe_records"]
    arrivals = {r["output"]: r["seq"] for r in events if r["kind"] == "COMM_ARRIVED"}
    starts = {(r["task_id"], r["block_idx"]): r["seq"] for r in events if r["kind"] == "KERNEL_BEGIN"}
    assert arrivals[0] < starts[3, 0] < arrivals[1] < min(starts[3, 1], starts[4, 0])


def test_collective_forward(tmp_path, st_platform, st_device_ids, capfd):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "forward.cpp",
        [D.INOUT, D.IN, D.OUT, D.SCALAR],
        [],
        pools=((36, 260),),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        memory = worker.device_memory()
        buffers = [
            memory.alloc_local([c], shape=(size,), dtype=DataType.UINT8)[0]
            for c, size in [(0, 128), (36, 128), (36, 256)]
        ]
        data = bytearray(range(256))
        worker.copy_to(buffers[0], data[128:])
        worker.copy_to(buffers[1], data[:128])

        def run(mode):
            args = TaskArgs()
            for i, buf in enumerate(buffers):
                tag = (TensorArgType.INOUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)[i]
                args.add_tensor(buf.tensor((256 if i == 2 else 128,), DataType.UINT8), tag)
            args.add_scalar(mode)
            worker.submit(handle, args, capture_config(tmp_path)).wait(timeout=30)

        for mode, reason in [
            (1, "gap or overlap"),
            (2, "overlapping WSE DMA landing slots"),
            (3, "invalid WSE communication Core"),
            (4, "invalid WSE communication output"),
            (5, "invalid WSE DMA stride or extent"),
            (6, "overwrites a pending WSE DMA source"),
        ]:
            with pytest.raises(RunPreparationRefused):
                run(mode)
            assert reason in capfd.readouterr().err
            assert not (tmp_path / "wse_events.jsonl").exists()
        run(0)
        result = bytearray(256)
        worker.copy_from(result, buffers[2])
        assert result == data[:128] + data[128:][::-1]
        memory.free_local(buffers)
    (pool,) = json.loads((tmp_path / "wse_sram.json").read_bytes())["hbg_pools"]
    assert pool["counter_values"] == [128]
    plan = json.loads((tmp_path / "calendar.json").read_bytes())
    initial, forward, relay, reader = plan["cores"][36]
    assert initial["task"] == 0
    assert forward["tensor_waits"] == [{"task": 0, "output": 0, "core": 36, "target": 0}]
    assert [(w["task"], w["target"]) for w in relay["tensor_waits"]] == [(1, 128)]
    assert [(w["task"], w["target"]) for w in reader["tensor_waits"]] == [(1, 128), (2, 0)]
    # The two consecutive notification IDs can share one packed wait.
    capture = json.loads((tmp_path / "chip_swimlane_records.json").read_bytes())
    assert [(w["task"], w["output"]) for w in capture["tasks"][3]["output_waits"]] == [(1, 0), (2, 0)]
