# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two independent HBGs hand off a fixed Core 72 allocation through a Host completion fence."""

import json
import os
import selectors
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]

# WseEventKind IDs in the two independent wse_events.jsonl captures.
THREAD_BEGIN, COMM_ARRIVED, COMM_RELEASED = 16, 30, 31


def _build(platform, entry, directions, cores):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        entry,
        [*directions, D.SCALAR, D.SCALAR],
        [("gated_copy.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        pools=tuple((core, 4096) for core in cores),
    )


def _run(worker, handle, args, external, output):
    memory = worker.device_memory()
    output.mkdir()
    config = capture_config(output)
    arrival, notify = os.pipe()
    hold, release = os.pipe()
    try:
        args.add_scalar(notify)
        args.add_scalar(hold)
        run = worker.submit(handle, args, config)
        try:
            with selectors.DefaultSelector() as poller:
                poller.register(arrival, selectors.EVENT_READ)
                assert poller.select(20), "the gated kernel did not reach its input"
            assert os.read(arrival, 1) == b"R"
            with pytest.raises(TimeoutError):
                run.wait(timeout=0)
            with pytest.raises(RuntimeError, match="in-flight"):
                memory.free_local([external])
            (later,) = memory.alloc_local([72], shape=(4096,), dtype=DataType.UINT8)
            later_base = later.base
            memory.free_local([later])
        finally:
            os.write(release, b"x")
            run.wait(timeout=60)
    finally:
        for fd in (arrival, notify, hold, release):
            os.close(fd)

    report = json.loads((output / "wse_sram.json").read_text())
    (layout,) = (row for row in report["hbg_layout"] if row["core"] == 72)
    (fixed,) = (r for r in layout["fixed_ranges"] if r["base"] == external.base)
    assert fixed["kind"] == "allocation" and fixed["bytes"] == external.nbytes
    assert fixed["identity"]["buffer_id"] == external.identity.buffer_id
    assert layout["pool_base"] >= external.base + external.nbytes
    assert later_base == layout["pool_base"] + layout["pool_reserved"]
    pools = {row["core"]: row for row in report["hbg_pools"]}
    for root in report["intermediates"]:
        pool = pools[root["core"]]
        assert pool["base"] <= root["address"] <= pool["base"] + pool["bytes"] - root["bytes"]
    calendar = json.loads((output / "calendar.json").read_text())
    _, *events = map(json.loads, (output / "wse_events.jsonl").read_text().splitlines())
    return layout, calendar, events


def test_hbg_handoff(tmp_path, st_device_ids, st_platform):
    producer = _build(st_platform, "produce.cpp", [D.IN, D.IN, D.OUT], (0, 36, 72))
    consumer = _build(st_platform, "consume.cpp", [D.IN, D.OUT], (72,))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        produce = worker.register(producer)
        consume = worker.register(consumer)
        sources = memory.alloc_local([0, 36], shape=(2048,), dtype=DataType.UINT8)
        x = memory.alloc_local([72], shape=(3072,), dtype=DataType.UINT8)[0]
        out = memory.alloc_local([72], shape=(3072,), dtype=DataType.UINT8)[0]
        expected = bytearray((i * 29 + 7) % 251 for i in range(3072))
        worker.copy_to(sources[0], expected[:2048])
        worker.copy_to(sources[1], expected[2048:])
        worker.copy_to(x, bytearray([0xFF]) * x.nbytes)
        args = TaskArgs()
        args.add_tensor(sources[0].tensor((2048,), DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(sources[1].tensor((1024,), DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(x.tensor((3072,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        before, graph, writes = _run(worker, produce, args, x, tmp_path / "producer")
        assert graph["waits"] == [[], [0], [1], [2]]
        assert [t["dst"] for t in graph["transfers"]] == [x.base, x.base + 2048]
        assert before["counter_bytes"] == 8
        arrived = [e for e in writes if e["kind"] == COMM_ARRIVED]
        assert sorted((e["task"], e["value"]) for e in arrived) == [(1, 2048), (3, 1024)]
        (b,) = (e for e in writes if e["kind"] == THREAD_BEGIN and e["task"] == 2)
        assert min(e["seq"] for e in arrived) < b["seq"] < max(e["seq"] for e in arrived)
        memory.free_local(sources)
        args = TaskArgs()
        args.add_tensor(x.tensor((3072,), DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(out.tensor((3072,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        after, graph, reads = _run(worker, consume, args, x, tmp_path / "consumer")
        assert graph["waits"] == [[], [0]]
        (c,) = (e for e in reads if e["kind"] == THREAD_BEGIN)
        released = [e for e in writes if e["kind"] == COMM_RELEASED]
        assert len(released) == 5
        assert max(e["monotonic_ns"] for e in arrived + released) <= c["monotonic_ns"]
        assert before["pool_base"] == after["pool_base"]
        assert before["pool_identity"] != after["pool_identity"]
        assert after["counter_bytes"] == 0
        actual = bytearray(3072)
        for tensor in (x, out):
            worker.copy_from(actual, tensor)
            assert actual == expected
        address, identity = x.base, x.identity
        memory.free_local([x])
        recycled = memory.alloc_local([72], shape=(3072,), dtype=DataType.UINT8)[0]
        assert recycled.base == address and recycled.identity != identity
        memory.free_local([out, recycled])
