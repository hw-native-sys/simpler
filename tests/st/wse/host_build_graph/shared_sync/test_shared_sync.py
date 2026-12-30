# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Ready/ack protects same-domain peer SRAM reads and two-round source reuse."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import (
    Endpoint,
    prepare_publications,
    sram_visible,
)
from tests.st.wse.host_build_graph.shared_sync import program

pytestmark = [
    pytest.mark.usefixtures("shared_domain_profile"),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def read(worker, address, dtype, shape):
    dtype = np.dtype(dtype)
    buffer = worker.create_buffer(int(np.prod(shape)) * dtype.itemsize)
    try:
        worker.copy_from(buffer, address)
        return np.frombuffer(buffer.host_view(), dtype=dtype).reshape(shape).copy()
    finally:
        worker.release_buffer(buffer)


@pytest.mark.parametrize(
    "invalid",
    [0, 1, 2, 3, 4, 5],
    ids=["two-round-reuse", "foreign-domain", "misaligned", "word-width", "out-of-range", "zero-width"],
)
def test_native_ready_ack_binding(tmp_path, st_device_ids, st_platform, invalid):
    devices = [st_device_ids[0], st_device_ids[3]]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    entry = program.register(worker)
    try:
        worker.init()
        inputs = np.arange(256, dtype=np.float32).reshape(2, 128) + 17
        binding = program.prepare(worker, inputs, devices)
        config = CallConfig()
        config.enable_chip_swimlane = 2
        for iteration in range(1 if invalid else 2):
            config.output_prefix = str(tmp_path / str(iteration))
            run = program.submit(worker, entry, binding, epoch=iteration * 2, config=config, invalid=invalid)
            if invalid:
                with pytest.raises(RuntimeError):
                    run.wait(timeout=60)
                for recording in tmp_path.rglob("chip_swimlane_records.json"):
                    records = json.loads(recording.read_text())
                    assert not any(row["kind"] == "KERNEL_BEGIN" for row in records["pe_records"])
                return
            run.wait(timeout=60)
            np.testing.assert_array_equal(read(worker, binding.outputs, np.float32, (2, 128)), inputs)
            producer, consumer = (read(worker, address, np.uint64, (7,)) for address in binding.observations)
            assert tuple(producer[:2]) == tuple(consumer[:2])
            assert producer[0] == producer[2] and producer[1] == consumer[2] and producer[0] != producer[1]
            assert tuple(producer[3:5]) == (2, 2) and tuple(consumer[3:5]) == (6, 3)
            assert producer[5] == consumer[5] == binding.payload.base
            assert producer[6] == consumer[6] == iteration * 2
    finally:
        worker.close()


def test_dsv41_peer_binding_uses_native_same_domain_sram_without_publication(st_device_ids, st_platform):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=child) for child in range(4)]
        address = memories[0].alloc_local((2,), shape=(128,), dtype=DataType.UINT8)[0]
        source = Endpoint(address, 128, 0, 2, st_device_ids[0])
        visible = tuple((sram_visible(memory, source),) for memory in memories)
        assert all(row[0] for row in visible)
        publication = prepare_publications([source], memories, [st_device_ids], st_device_ids, global_offset=8192)
        assert publication.addresses == (None,)
        assert publication.domain is None and publication.next_global_offset == 8192
        for memory in memories:
            window = memory.get_base_addr(deviceid=source.device_id, coreid=source.core)
            assert window.identity == memories[0].get_base_addr(coreid=2).identity
            assert window.base <= address.base <= window.base + window.nbytes - source.nbytes
    finally:
        worker.close()
