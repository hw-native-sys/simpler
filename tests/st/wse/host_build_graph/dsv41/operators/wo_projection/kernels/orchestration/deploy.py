# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native bindings and uniform private-storage capacity for source WO entry 101."""

from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import claim, native_span

FIELDS = ("codes", "scales", "wa", "sa", "wb", "sb")
SHAPES = ((8, 8, 4096), (8, 8, 128), (8, 4096, 1024), (8, 1024, 128), (8192, 5120), (5120, 256))
PRIVATE_BYTES = 196608
PARTIAL_BYTES = 163840
OUTPUT_BYTES = 1024
OBSERVATION_OFFSET = PARTIAL_BYTES + OUTPUT_BYTES
OBSERVATION_BYTES = 1024 + 4 * 64 * 64
DIRECTORY_BYTES = 4 * 30 * 24
CONTROL_BYTES = 24


def prepare(worker, inputs, *, device_ids, global_offset=0):
    """Protect complete native inputs and reserve every Core's private capacity.

    The caller supplies physical Devices in Worker child order. No mathematical
    partition, payload write, compilation, registration or task is performed.
    """
    devices = tuple(device_ids)
    if len(devices) != 4 or len(set(devices)) != 4 or any(type(d) is not int or d < 0 for d in devices):
        raise ValueError("WO requires four distinct physical Devices")
    if len({device // 4 for device in devices}) != 1:
        raise ValueError("WO Devices must belong to one physical SRAM domain")
    if type(global_offset) is not int or global_offset < 0 or global_offset % 64:
        raise ValueError("global_offset must be a nonnegative 64-byte aligned offset")
    memories = tuple(worker.device_memory(worker_id=child) for child in range(4))
    for memory, device in zip(memories, devices, strict=True):
        local = memory.get_base_addr(coreid=0)
        selected = memory.get_base_addr(coreid=0, deviceid=device)
        if local.base != selected.base or local.identity != selected.identity:
            raise ValueError("physical Device list differs from actual Worker child order")
        memory.get_base_addr(coreid=29)
        try:
            memory.get_base_addr(coreid=30)
        except (ValueError, RuntimeError, IndexError):
            pass
        else:
            raise ValueError("WO requires the explicit 30-Core test model")
    live = []
    for field, shape in zip(FIELDS, SHAPES, strict=True):
        tensor = inputs[field]
        if tuple(tensor.shapes) != shape or tensor.dtype != DataType.UINT8.value or tensor.strides[-1] != 1:
            raise ValueError(f"{field}: expected UINT8{shape} with unit innermost stride")
        live.append((field, *native_span(tensor)))
    # bind_input returns the original Tensor, retaining allocation and view identity.
    bound = tuple(
        {
            field: memory.bind_input(
                inputs[field], shape=shape, dtype=DataType.UINT8, strides=tuple(inputs[field].strides)
            )
            for field, shape in zip(FIELDS, SHAPES, strict=True)
        }
        for memory in memories
    )
    gm = tuple(memory.get_base_addr(memory="global") for memory in memories)
    if len({window.base for window in gm}) != 1:
        raise ValueError("WO requires one shared home-GM control domain")
    next_global_offset = (global_offset + DIRECTORY_BYTES + 63) // 64 * 64 + 64
    if any(next_global_offset > window.nbytes for window in gm):
        raise ValueError("WO metadata exceeds selected GM capacity")
    windows = []
    try:
        for memory in memories:
            windows.append(memory.alloc_local(range(30), shape=(PRIVATE_BYTES,), dtype=DataType.UINT8))
        claim(
            worker,
            (("WO directory/control", gm[0].base + global_offset, next_global_offset - global_offset),),
            live=live,
        )
    except BaseException:
        for memory, allocated in zip(memories, windows, strict=False):
            memory.free_local(allocated)
        raise
    directory = tuple((window + global_offset).tensor((DIRECTORY_BYTES,), DataType.UINT8) for window in gm)
    control_offset = (global_offset + DIRECTORY_BYTES + 63) // 64 * 64
    control = tuple((window + control_offset).tensor((3,), DataType.UINT64) for window in gm)
    return dict(
        worker=worker,
        device_ids=devices,
        memories=memories,
        inputs=bound,
        windows=tuple(windows),
        directory=directory,
        directory_address=gm[0] + global_offset,
        control=control,
        control_address=gm[0] + control_offset,
        next_global_offset=next_global_offset,
        generation=0,
        in_flight=None,
    )
