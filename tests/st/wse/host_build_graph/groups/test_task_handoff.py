# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Separate native tasks publish, consume and reuse peer SRAM through shared-domain Groups."""

import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.group_trace import generate_group_trace
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.usefixtures("shared_domain_profile"),
    pytest.mark.device_count(4, aligned=True),
]
SHAPE = (2, 32, 32)


def upload(worker, address, values):
    buffer = worker.create_buffer(values.nbytes)
    try:
        buffer.shm.buf[: buffer.nbytes] = values.tobytes()
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def download(worker, address, shape):
    buffer = worker.create_buffer(int(np.prod(shape)) * 4)
    try:
        worker.copy_from(buffer, address)
        return np.frombuffer(bytes(buffer.shm.buf[: buffer.nbytes]), dtype=np.float32).reshape(shape)
    finally:
        worker.release_buffer(buffer)


def verify_evidence(output, devices, separate):
    trace = generate_group_trace(output)
    metadata = trace["metadata"]
    assert metadata["status"] == "complete", metadata
    assert metadata["dispatches"] == 4 and metadata["kernel_intervals"] == 16
    assert metadata["barrier_rounds"] == 4 and metadata["member_waits"] == 32
    rows = [json.loads(line) for path in output.rglob("wse_barriers.*.jsonl") for line in path.read_text().splitlines()]
    groups = [row for row in rows if row.get("kind") == "group"]
    assert len(groups) == 64
    parent = ("owner_instance_id", "run_id", "task_slot", "group_size")
    assert len({tuple(row[key] for key in parent) for row in groups}) == 1
    assert {row["group_size"] for row in groups} == {4}
    assert {row["group_id"] for row in groups} == ({0, 1} if separate else {0})
    assert len({row["slot"] for row in groups}) == (2 if separate else 1)
    assert {row["group_root_device"] for row in groups} == {min(devices)}
    assert {row["group_device_count"] for row in groups} == {4}
    for group in {row["group_id"] for row in groups}:
        assert len({row["group_generation"] for row in groups if row["group_id"] == group}) == 1
    members = [(device, core, pe) for device in devices for core, pe in ((2, 1), (6, 3))]
    for step in range(4):
        group, epoch = divmod(step, 2) if separate else (0, step)
        for phase in ("arrive", "release"):
            selected = [
                row
                for row in groups
                if row["group_id"] == group and row["epoch"] == epoch + 1 and row["phase"] == phase
            ]
            assert len(selected) == 8
            assert {row["rank"] for row in selected} == set(range(8))
            for row in selected:
                assert (row["device_id"], row["core_id"], row["pe_id"]) == members[row["rank"]]
                assert row["task_id"] == 2 * (step // 2) + row["rank"] % 2
    for device in devices:
        local = [row for row in groups if row["device_id"] == device]
        assert len({row["endpoint_dispatch_id"] for row in local}) == 1
        assert {row["task_id"] for row in local} == {0, 1, 2, 3}
    (output / "task_handoff.perfetto.json").write_text(json.dumps(trace))


@pytest.mark.parametrize("order, separate", [((0, 1, 2, 3), False), ((3, 1, 0, 2), False), ((3, 1, 0, 2), True)])
def test_native_pto_domain_ready_consumed_successive_tasks(
    tmp_path, st_platform, st_device_ids, monkeypatch, order, separate
):
    physical = sorted(st_device_ids)
    devices = [physical[index] for index in order]
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    callable_ = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "task_handoff_orch.cpp",
        [D.IN, D.INOUT, D.IN, D.OUT] + [D.SCALAR] * 5,
        [("task_handoff.cpp", [D.IN, D.INOUT] + [D.SCALAR] * 4)],
    )
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = worker.register(callable_)
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=child) for child in range(4)]
        inputs = [memory.alloc_local([2], shape=SHAPE, dtype=DataType.FLOAT32)[0] for memory in memories]
        payloads = [memory.alloc_local([6], shape=(32, 32), dtype=DataType.FLOAT32)[0] for memory in memories]
        outputs = [memory.alloc_local([6], shape=SHAPE, dtype=DataType.FLOAT32)[0] for memory in memories]
        peer_tensors = [
            memory.bind_input(
                payloads[(child - 1) % 4].tensor(shapes=(32, 32), dtype=DataType.FLOAT32),
                shape=(32, 32),
                dtype=DataType.FLOAT32,
            )
            for child, memory in enumerate(memories)
        ]
        for child, tensor in enumerate(peer_tensors):
            assert tensor.buffer.identity == payloads[(child - 1) % 4].identity
            assert len(tensor.buffer.body) == 8
            assert int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset == payloads[(child - 1) % 4].base
        bindings = []
        for child in range(4):
            args = TaskArgs()
            args.add_tensor(inputs[child].tensor(shapes=SHAPE, dtype=DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(peer_tensors[child], TensorArgType.INOUT)
            args.add_tensor(payloads[child].tensor(shapes=(32, 32), dtype=DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(outputs[child].tensor(shapes=SHAPE, dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            for device in devices:
                args.add_scalar(device)
            args.add_scalar(int(separate))
            bindings.append(args)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

        launch_entry = worker.register(launch, kind="orch")
        for generation in range(2):
            expected = [
                np.arange(2048, dtype=np.float32).reshape(SHAPE) + np.float32(10000 * generation + 3000 * device)
                for device in devices
            ]
            for child in range(4):
                upload(worker, inputs[child], expected[child])
            output = tmp_path / f"generation-{generation}"
            config = CallConfig()
            config.output_prefix = str(output)
            config.enable_chip_swimlane = 2
            worker.submit(launch_entry).wait(timeout=120)
            for child in range(4):
                np.testing.assert_array_equal(download(worker, outputs[child], SHAPE), expected[(child + 1) % 4])
                np.testing.assert_array_equal(download(worker, payloads[child], (32, 32)), expected[(child + 1) % 4][1])
            verify_evidence(output, devices, separate)
        worker.unregister(entry)
    finally:
        worker.close()
