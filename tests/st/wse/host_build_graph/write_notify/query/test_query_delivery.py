# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""K216 Query delivery to one or all sparse-attention receivers on a single 144-Core Device."""

import json
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES_PER_DEVICE,
    DEFAULT_CORE_IDS,
    FA_GROUPS,
    RETICLES,
)
from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]

HEADS = 32
WIDTH = 512
ROW_BYTES = 2 * WIDTH


# Projection ranks interleave Reticles. FA owners are ordered by token, half and lane.
SOURCES = tuple(DEFAULT_CORE_IDS[(h % RETICLES) * CORES_PER_DEVICE + h // RETICLES] for h in range(64))
OWNERS = tuple(owner for group in FA_GROUPS for owner in group)
RECEIVERS = tuple(DEFAULT_CORE_IDS[owner] for owner in OWNERS)


def _check_dispatch(output, receiver, src_offsets, level):
    calendar = json.loads((output / "calendar.json").read_text())
    assert len(calendar["cores"]) == 144
    waits = calendar["waits"]
    assert len(waits) == HEADS + 1
    for head, core in enumerate(src_offsets):
        assert any(row["task"] == head for row in calendar["cores"][core])
    consumer = calendar["cores"][receiver][-1]
    assert consumer["task"] == HEADS and sorted(consumer["thread_pes"]) == [0, 1, 2, 3]
    _check_consumer(consumer, 0, receiver in src_offsets)
    if level != 2:
        return

    capture = json.loads((output / "chip_swimlane_records.json").read_text())
    writes = [row for row in capture["dma_records"] if row["phase"] == "submit"]
    remote = set(src_offsets) - {receiver}
    assert {r["src_core"] for r in writes} == remote
    assert len(writes) == len(remote)
    for row in writes:
        assert row["src_offset"] == src_offsets[row["src_core"]]
        assert row["dst_core"] == receiver
        assert row["src_device_id"] == row["dst_device_id"]
        assert row["row_bytes"] == ROW_BYTES
        assert row.get("notify_bytes", 0) == (0 if receiver in src_offsets else ROW_BYTES)


def _check_consumer(row, first, local):
    waits = row.get("tensor_waits", [])
    assert sorted(row["waits"] + [w["task"] for w in waits]) == list(range(first, first + HEADS))
    assert len(waits) == (0 if local else HEADS)
    if waits:
        assert len({w["counter"] for w in waits}) == 1
        assert all(w["bytes"] == ROW_BYTES and w["target"] == HEADS * ROW_BYTES for w in waits)


def _check_graph(path):
    cal = json.loads((path / "calendar.json").read_text())
    layout = json.loads((path / "wse_sram.json").read_text())
    assert len(cal["waits"]) == 2640 and len(cal["bindings"]) == 2640
    roots = {r["core"]: r for r in layout["intermediates"]}
    assert len(roots) == len(layout["intermediates"]) == 80
    capture = json.loads((path / "chip_swimlane_records.json").read_text())
    writes = [r for r in capture["dma_records"] if r["phase"] == "submit"]
    assert len(writes) == 2540 and all(r["row_bytes"] == ROW_BYTES for r in writes)
    for index, core in enumerate(RECEIVERS):
        root = roots[core]
        assert root["offset"] == 0
        assert root["bytes"] == root["reserved"] == root["peak"] == 32768
        first = index * 33
        half = index // 5 % 2
        senders = set(SOURCES[half * HEADS : (half + 1) * HEADS])
        consumer = next(r for r in cal["cores"][core] if r["task"] == first + HEADS)
        _check_consumer(consumer, first, core in senders)
        received = [r for r in writes if r["dst_core"] == core]
        assert {r["src_core"] for r in received} == senders - {core}
        assert all(r.get("notify_bytes", 0) == (0 if core in senders else ROW_BYTES) for r in received)
    header, *events = map(json.loads, (path / "wse_events.jsonl").read_text().splitlines())
    assert header["expected_tasks"] == 2640 and header["core_count"] == 144
    assert sorted(e["task"] for e in events if e["kind"] == 6) == list(range(2640))
    consumers = [(e["task"], e["core"], e["pe"]) for e in events if e["kind"] == 16 and e["task"] % 33 == HEADS]
    assert sorted(consumers) == [(33 * i + 32, core, pe) for i, core in enumerate(RECEIVERS) for pe in range(4)]


def _deliver(worker, handle, output, *, index=None, level=0):
    projected = np.random.default_rng(216).standard_normal((8, 64, WIDTH), dtype=np.float32)
    query = np.frombuffer(bf16_bytes(projected), dtype="<u2").reshape(projected.shape)
    if index is None:
        heads, receivers = range(64), range(80)
    else:
        half = (index // 5) % 2
        heads, receivers = range(half * HEADS, (half + 1) * HEADS), (index,)

    memory = worker.device_memory()
    cores = tuple(SOURCES[h] for h in heads)
    targets = tuple(RECEIVERS[i] for i in receivers)
    sources = memory.alloc_local(cores, shape=(8, WIDTH), dtype=DataType.BFLOAT16)
    guard = np.full((4, 16, WIDTH), 0xA5A5, dtype="<u2")
    outputs = memory.alloc_local(targets, shape=guard.shape, dtype=DataType.BFLOAT16)
    args = TaskArgs()
    assert len(sources) == len(heads) and len(outputs) == len(receivers)
    for head, src in zip(heads, sources):
        worker.copy_to(src, bytearray(query[:, head].tobytes()))
        args.add_tensor(src.tensor((8, WIDTH), DataType.BFLOAT16), TensorArgType.INPUT)
    for dst in outputs:
        worker.copy_to(dst, guard)
        tag = TensorArgType.OUTPUT_EXISTING if index is None else TensorArgType.INOUT
        args.add_tensor(dst.tensor(guard.shape, DataType.BFLOAT16), tag)
    if index is not None:
        args.add_scalar(OWNERS[index])
        args.add_scalar(RECEIVERS[index])
    output.mkdir(exist_ok=True)
    worker.submit(handle, args, capture_config(output, level)).wait(timeout=90)
    for i, dst in zip(receivers, outputs):
        token, half = divmod(i // 5, 2)
        expected = guard.copy()
        expected[:, :8, :] = query[token, half * HEADS : (half + 1) * HEADS].reshape(4, 8, WIDTH)
        actual = np.empty_like(expected)
        worker.copy_from(actual, dst)
        np.testing.assert_array_equal(actual, expected, err_msg=f"owner {RECEIVERS[i]}")
    if index is None:
        _check_graph(output)
    else:
        offsets = {
            core: src.base - memory.get_base_addr(coreid=core).base + (index // 10) * ROW_BYTES
            for core, src in zip(cores, sources)
        }
        _check_dispatch(output, RECEIVERS[index], offsets, level)
    memory.free_local(sources + outputs)


def test_query_delivery(request, tmp_path, st_platform, st_device_ids):
    level = requested_chip_level(request)
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN] * HEADS + [D.INOUT, D.SCALAR, D.SCALAR],
        [("consume.cpp", [D.IN, D.INOUT]), ("../../kernels/copy.cpp", [D.IN, D.OUT])],
        pools=((lambda args: args.scalar(1), 65536),),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        _deliver(worker, handle, tmp_path / "first", index=0, level=level)
        _deliver(worker, handle, tmp_path / "last", index=79, level=level)


def test_query_fanout(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN] * 64 + [D.OUT] * 80,
        [("consume.cpp", [D.IN, D.OUT]), ("../../kernels/copy.cpp", [D.IN, D.OUT])],
        pools=tuple((core, 65536) for core in RECEIVERS),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        _deliver(worker, worker.register(program), tmp_path, level=2)
