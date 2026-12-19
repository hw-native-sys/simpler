# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Complete native bindings and uniform WO-input private storage reservation."""

from simpler.task_interface import DataType, Tensor

from .....common.deployment import core_lists
from .....common.fixed_global_regions import native_span
from . import layout as L


def prepare(worker, inputs, *, device_ids, memories=None, placement=None):
    rows = core_lists(placement, 30)
    slots = tuple(
        (child, rows[child][block]) for start in (0, 8) for child in range(4) for block in range(start, start + 8)
    ) + tuple((child, rows[child][block]) for block in range(16, 30) for child in range(4))
    devices = tuple(device_ids)
    if len(devices) != 4 or len(set(devices)) != 4 or any(type(d) is not int or d < 0 for d in devices):
        raise ValueError("WO input requires four distinct physical Devices")
    if len({device // 4 for device in devices}) != 1:
        raise ValueError("WO input requires one SRAM domain")
    memories = tuple(memories or (worker.device_memory(worker_id=i) for i in range(4)))
    for memory, device in zip(memories, devices, strict=True):
        local = memory.get_base_addr(coreid=0)
        selected = memory.get_base_addr(coreid=0, deviceid=device)
        if local.base != selected.base or local.identity != selected.identity:
            raise ValueError("physical Device list differs from Worker child order")
        memory.get_base_addr(coreid=29)
    sources = attention_sources(inputs["attention"])
    rotation = inputs["rotation"]
    rotation = (rotation,) if isinstance(rotation, Tensor) else tuple(rotation)
    if len(rotation) not in (1, 64):
        raise ValueError("rotation requires one complete operand or 64 owner descriptors")
    if any(tuple(t.shapes) != (8, 32, 2) or t.dtype != DataType.FLOAT32.value for t in rotation):
        raise ValueError("rotation must be complete FP32[8,32,2]")
    for value in (*sources, *rotation):
        native_span(value)
        if tuple(value.strides) != tuple(_strides(value.shapes)):
            raise ValueError("WO input requires contiguous complete source roots and rotation")
    bound = tuple(
        dict(
            attention=tuple(memory.bind_input(t, shape=tuple(t.shapes), dtype=DataType.BFLOAT16) for t in sources),
            rotation=tuple(memory.bind_input(t, shape=(8, 32, 2), dtype=DataType.FLOAT32) for t in rotation),
        )
        for memory in memories
    )
    windows = []
    try:
        for memory, row in zip(memories, rows, strict=True):
            windows.append(memory.alloc_local(row[:16], shape=(L.ARENA,), dtype=DataType.UINT8))
    except BaseException:
        for memory, allocated in zip(memories, windows, strict=False):
            memory.free_local(allocated)
        raise
    return dict(
        worker=worker,
        placement=slots,
        cores=rows,
        device_ids=devices,
        memories=memories,
        inputs=bound,
        attention_count=len(sources),
        rotation_count=len(rotation),
        windows=tuple(windows),
        outputs={
            name: dict(
                windows=tuple(windows),
                offset=offset,
                shape=shape,
                owners=64,
                placement=slots[:64],
            )
            for name, offset, shape in (("codes", L.CODES, (8, 4096)), ("scales", L.SCALES, (8, 128)))
        },
    )


def _strides(shape):
    result, stride = [], 1
    for size in reversed(shape):
        result.append(stride)
        stride *= size
    return reversed(result)


def attention_sources(value):
    """Retain the complete operand or sixteen ordered attention roots."""
    if isinstance(value, Tensor):
        sources, shape = (value,), (16, 32, 512)
    else:
        sources, shape = tuple(value), (32, 512)
        if len(sources) != 16:
            raise ValueError("attention requires sixteen ordered explicit roots")
    if any(
        not isinstance(t, Tensor) or tuple(t.shapes) != shape or t.dtype != DataType.BFLOAT16.value for t in sources
    ):
        raise ValueError(f"attention requires native BF16{shape} descriptors")
    return sources
