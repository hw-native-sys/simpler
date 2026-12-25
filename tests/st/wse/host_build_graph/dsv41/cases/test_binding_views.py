# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve actual allocated views without confusing their descriptors with windows."""

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.common.host_binding import tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.common.orchestration.native_arguments import NativeBindings

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_allocated_tensor_endpoint(st_platform, st_device_ids, dsv41_profile):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        allocation = memory.alloc_local([3], shape=(128,), dtype=DataType.UINT8)[0]
        tensor = (allocation + 2).tensor((2, 3), DataType.BFLOAT16, strides=(4, 1))
        view = tensor_endpoint(tensor, memory, child=0, core=3, device_id=st_device_ids[0])
        assert view.address.base == allocation.base + 2 and view.nbytes == 14
        assert view.address.identity == memory.get_base_addr(coreid=3).identity
        with pytest.raises(ValueError):
            tensor_endpoint(tensor, memory, child=0, core=2, device_id=st_device_ids[0])
        with pytest.raises(ValueError):
            tensor_endpoint(tensor, memory, child=0, core=3, device_id=st_device_ids[1])
        _check_published_input(worker, memory, st_device_ids[0])
        global_tensor = memory.get_base_addr(memory="global").tensor((8,), DataType.UINT8)
        with pytest.raises(ValueError):
            tensor_endpoint(global_tensor, memory, child=0, core=3, device_id=st_device_ids[0])
        assert (
            tensor_endpoint(global_tensor, memory, child=0, core=3, device_id=st_device_ids[0], allow_global=True)
            is None
        )
    finally:
        worker.close()


def _check_published_input(worker, memory, device):
    base = memory.get_base_addr(coreid=4)
    tensor = (base + 512).tensor((2,), DataType.UINT32)
    endpoint = tensor_endpoint(tensor, memory, child=0, core=4, device_id=device)
    for offset in (0, 7):
        with pytest.raises(ValueError, match="SRAM initialization overlaps"), SramBinding(worker) as batch:
            view = endpoint.protected_input(batch, shapes=(2,), dtype=DataType.UINT32)
            assert view.tensor == tensor
            batch.indirect_input(view)
            start = base + 512 + offset
            batch.input(start.tensor((1,), DataType.UINT8), address=start, child=0, core=4, data=b"x")
    # Both readers have retired. The same root range must be reusable.
    allocation = memory.alloc_local([4], shape=(1024,), dtype=DataType.UINT8)
    assert allocation[0].base == base.base
    memory.free_local(allocation)


def test_nested_bindings_keep_unused_sram_allocatable(st_platform, st_device_ids, dsv41_profile):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        base = memory.get_base_addr(coreid=3)
        live = (base + 512).tensor((128,), DataType.UINT8)
        calls = []
        for _ in st_device_ids:
            arg = TaskArgs()
            arg.add_tensor(live, TensorArgType.INPUT)
            calls.append(arg)
        inner = NativeBindings(worker, st_device_ids).add("operand", calls)
        outer = NativeBindings(worker, st_device_ids).add("operator", inner)
        assert outer.records["operator"]
        allocation = memory.alloc_local([3], shape=(600,), dtype=DataType.UINT8)[0]
        assert allocation.base == base.base + 640
        assert allocation.base >= base.base + 512 + 128
        resource = memory.get_base_addr(coreid=4)
        resource_calls = []
        for _ in st_device_ids:
            arg = TaskArgs()
            arg.add_tensor(resource.tensor((resource.nbytes,), DataType.UINT8), TensorArgType.INPUT)
            resource_calls.append(arg)
        outer.add("resource", resource_calls, window_slots=(0,))
        assert memory.alloc_local([4], shape=(32,), dtype=DataType.UINT8)[0].base == resource.base
        with pytest.raises(ValueError):
            outer.add("invalid_resource", calls, window_slots=(0,))
        outer.add("whole_payload", resource_calls)
        with pytest.raises(MemoryError):
            memory.alloc_local([4], shape=(32,), dtype=DataType.UINT8)
    finally:
        worker.close()


def test_stage_frame_lifetime(st_platform, st_device_ids, dsv41_profile):
    from ..common.deployment import allocate_frames  # noqa: PLC0415
    from ..common.host_binding import preparation  # noqa: PLC0415

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        rows = ((1, 2, 4),) * 4
        with preparation(worker) as batch:
            frames, cleanup = allocate_frames(batch, memories, rows, ((64, 128, 64),) * 4)
            assert all([addr.nbytes for addr in row] == [64, 128, 64] for row in frames)
            with preparation(worker, batch) as nested:
                assert nested is batch

        # Replacing a ready (unlaunched) batch must not detach its frame callbacks.
        with pytest.raises(RuntimeError, match="busy"):
            with preparation(worker, None, {"batch": batch, "cleanup": cleanup}):
                pytest.fail("an unlaunched batch was replaced")
        offsets = [[addr.base for addr in row] for row in frames]
        batch.close()
        with pytest.raises(ValueError, match="closed"):
            frames[0][0].tensor((1,), DataType.UINT8)
        with pytest.raises(ValueError, match="positive"):
            with preparation(worker) as failed:
                allocate_frames(failed, memories, rows, ((64, 128, 64), (64, 0, 64)) * 2)
        with preparation(worker) as fresh:
            again, _ = allocate_frames(fresh, memories, rows, 64)
            assert [[addr.base for addr in row] for row in again] == offsets
        fresh.close()
    finally:
        worker.close()
