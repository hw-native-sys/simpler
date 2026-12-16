# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent producer/consumer kernels exchange whole tiles using counters."""

import json
import os
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]
ROWS, COLUMNS, ROUNDS = 8, 32, 3
BYTES = ROWS * COLUMNS * 4
POISON = 0xDEADBEEF


@lru_cache
def build(platform):
    return build_callable(
        platform,
        Path(__file__).parent,
        "orchestration.cpp",
        [D.IN, D.INOUT, D.INOUT, D.OUT, D.OUT] + [D.SCALAR] * 4,
        [
            ("kernels/producer.cpp", [D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * 2),
            ("kernels/consumer.cpp", [D.IN, D.IN, D.OUT, D.OUT] + [D.SCALAR] * 4),
        ],
    )


def upload(worker, address, values):
    values = np.ascontiguousarray(values)
    host = worker.create_buffer(values.nbytes)
    try:
        host.shm.buf[:] = values.tobytes()
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


def download(worker, address, shape, dtype=np.uint32):
    host = worker.create_buffer(int(np.prod(shape)) * np.dtype(dtype).itemsize)
    try:
        worker.copy_from(host, address)
        return np.frombuffer(host.shm.buf, dtype=dtype).copy().reshape(shape)
    finally:
        worker.release_buffer(host)


def verify_data(worker, frames, devices, repeat):
    count = len(devices)
    grid = np.arange(ROWS * COLUMNS, dtype=np.uint32).reshape(ROWS, COLUMNS)
    expected = np.stack(
        [
            count * grid + 10000 * count * (count - 1) // 2 + count * (17 * repeat + 1000 * r)
            for r in range(1, ROUNDS + 1)
        ]
    )
    for rank, (resident, shared, output, routes) in enumerate(frames):
        np.testing.assert_array_equal(download(worker, output, expected.shape), expected)
        np.testing.assert_array_equal(
            download(worker, resident, grid.shape), grid + 10000 * rank + 17 * repeat + 1000 * ROUNDS
        )
        observed = download(worker, routes, (ROUNDS, count, 8), np.uint64)
        for r in range(ROUNDS):
            for source in range(count):
                own = source == rank
                address = resident.base if own else shared.base + source * BYTES
                route = [
                    address,
                    devices[source],
                    2 if own else 0xFFFFFFFF,
                    devices[rank],
                    6,
                    1 if own else 2,
                    BYTES,
                    r + 1,
                ]
                np.testing.assert_array_equal(observed[r, source], np.array(route, dtype=np.uint64))
    published = download(worker, frames[0][1], (count, ROWS, COLUMNS))
    if count == 1:
        np.testing.assert_array_equal(published, np.full(published.shape, POISON, dtype=np.uint32))
    else:
        np.testing.assert_array_equal(
            published, np.stack([grid + 10000 * rank + 17 * repeat + 1000 * ROUNDS for rank in range(count)])
        )


def verify_protocol(output, devices, late):
    count = len(devices)
    recordings = list(output.rglob("wse_events.jsonl"))
    assert len(recordings) == count
    for path in recordings:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows[0]["expected_tasks"] == 2
        starts = [row for row in rows[1:] if row["kind"] == 16]
        assert {(row["core"], row["pe"]) for row in starts} == {(2, 1), (6, 3)}
        assert len(starts) == len({row["task"] for row in starts}) == 2
    trace = generate_group_trace(output)
    assert trace["metadata"]["status"] == "complete", trace["metadata"]
    assert trace["metadata"]["dispatches"] == count
    assert trace["metadata"]["kernel_intervals"] == 2 * count
    assert trace["metadata"]["barrier_rounds"] == 0
    kernels = [e for e in trace["traceEvents"] if e.get("cat") == "wse.kernel" and e["ph"] == "X"]
    for core in (2, 6):
        stage = [e for e in kernels if e["args"]["core_id"] == core]
        assert len(stage) == count
        assert max(e["ts"] for e in stage) < min(e["ts"] + e["dur"] for e in stage)
    for device in devices:
        pair = [e for e in kernels if e["args"]["device_id"] == device]
        assert max(e["ts"] for e in pair) < min(e["ts"] + e["dur"] for e in pair)
    rows = [json.loads(line) for p in output.rglob("wse_barriers.*.jsonl") for line in p.read_text().splitlines()]
    rows = [r for r in rows if r.get("kind") == "counter"]
    ready_key = next(r["counter_key"] for r in rows if r["core_id"] == 2 and r["phase"] == "arrive")
    first_consumer = sorted(
        (r for r in rows if r["device_id"] == devices[0] and r["core_id"] == 6), key=lambda r: r["seq"]
    )
    consumed_key = next(r["counter_key"] for r in first_consumer if r["phase"] == "arrive")
    ready = [r for r in rows if r["counter_key"] == ready_key]
    consumed = [r for r in rows if r["counter_key"] == consumed_key]
    for stream in (ready, consumed):
        assert sorted(r["value"] for r in stream if r["phase"] == "arrive") == list(range(1, ROUNDS * count + 1))
        releases = [r for r in stream if r["phase"] == "release"]
        assert len(releases) == ROUNDS * count
        assert all(r["value"] == r["threshold"] for r in releases)
    for device in devices:
        produced = sorted(
            (r for r in ready if r["phase"] == "arrive" and r["device_id"] == device), key=lambda r: r["seq"]
        )
        acknowledged = sorted(
            (r for r in consumed if r["phase"] == "release" and r["device_id"] == device), key=lambda r: r["seq"]
        )
        for round_index in range(ROUNDS):
            last = next(r for r in consumed if r["phase"] == "arrive" and r["value"] == (round_index + 1) * count)
            assert acknowledged[round_index]["monotonic_ns"] >= last["monotonic_ns"]
            if late:
                assert last["device_id"] == devices[-1]
            if round_index + 1 < ROUNDS:
                assert produced[round_index + 1]["monotonic_ns"] >= acknowledged[round_index]["monotonic_ns"]
    (output / "counters.perfetto.json").write_text(json.dumps(trace))


@pytest.mark.parametrize(
    "count,late",
    [
        pytest.param(1, False, marks=pytest.mark.device_count(1), id="local-sram"),
        pytest.param(4, False, marks=pytest.mark.device_count(4, aligned=True), id="four-devices"),
        pytest.param(4, True, marks=pytest.mark.device_count(4, aligned=True), id="late-consumer"),
    ],
)
def test_producer_consumer(tmp_path, st_platform, st_device_ids, monkeypatch, count, late):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    devices = [st_device_ids[i] for i in (3, 1, 0, 2)] if count == 4 else st_device_ids[:1]
    worker = Worker(level=3, platform=st_platform, runtime="host_build_graph", device_ids=devices, num_sub_workers=0)
    receipts = []
    try:
        worker.init()
        entry = worker.register(build(st_platform))
        for repeat in range(2):
            arguments, frames = [], []
            for rank in range(count):
                memory = worker.device_memory(worker_id=rank)
                producer = memory.get_base_addr(coreid=2)
                consumer = memory.get_base_addr(coreid=6)
                addresses = [
                    producer,
                    producer + 4096,
                    memory.get_base_addr(memory="global") + 65536,
                    consumer,
                    consumer + 4096,
                ]
                seed = np.arange(ROWS * COLUMNS, dtype=np.uint32).reshape(ROWS, COLUMNS) + 10000 * rank + 17 * repeat
                upload(worker, addresses[0], seed)
                upload(worker, addresses[1], np.full(seed.shape, POISON, dtype=np.uint32))
                if rank == 0:
                    upload(worker, addresses[2], np.full((count, ROWS, COLUMNS), POISON, dtype=np.uint32))
                upload(worker, addresses[3], np.full((ROUNDS, ROWS, COLUMNS), POISON, dtype=np.uint32))
                upload(worker, addresses[4], np.full((ROUNDS, count, 8), np.iinfo(np.uint64).max, dtype=np.uint64))
                args = TaskArgs()
                shapes = [
                    (ROWS, COLUMNS),
                    (ROWS, COLUMNS),
                    (count, ROWS, COLUMNS),
                    (ROUNDS, ROWS, COLUMNS),
                    (ROUNDS, count, 8),
                ]
                tags = [
                    TensorArgType.INPUT,
                    TensorArgType.INOUT,
                    TensorArgType.INOUT,
                    TensorArgType.OUTPUT_EXISTING,
                    TensorArgType.OUTPUT_EXISTING,
                ]
                for index, (address, shape, tag) in enumerate(zip(addresses, shapes, tags, strict=True)):
                    args.add_tensor(
                        address.tensor(shapes=shape, dtype=DataType.UINT64 if index == 4 else DataType.UINT32), tag
                    )
                for scalar in (rank, sum(d << (4 * i) for i, d in enumerate(devices)), count, int(late)):
                    args.add_scalar(scalar)
                arguments.append(args)
                frames.append(tuple(addresses[1:]))
            config = CallConfig()
            output = tmp_path / f"run-{repeat}"
            config.output_prefix = str(output)
            config.enable_chip_swimlane = 1

            def launch(orch, _args, _config):
                orch.submit_next_level_group(entry, arguments, config, workers=list(range(count)))

            worker.submit(launch).wait(timeout=90)
            verify_data(worker, frames, devices, repeat)
            verify_protocol(output, devices, late)
            directory = worker._device_group_directory
            assert directory is not None and not list((Path(directory.name) / "counters").glob("*"))
            receipts.append(
                dict(
                    repeat=repeat,
                    devices=devices,
                    rounds=ROUNDS,
                    tasks_per_device=2,
                    exact=True,
                    peer_sram_read_bytes=ROUNDS * count * BYTES,
                    gm_read_bytes=ROUNDS * count * (count - 1) * BYTES,
                    publication_bytes=0 if count == 1 else ROUNDS * count * BYTES,
                )
            )
        worker.unregister(entry)
    finally:
        worker.close()
    (tmp_path / "producer_consumer_results.json").write_text(json.dumps(receipts, indent=2))
