# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reserve the existing WO arena and bind whole operands without launching."""

from simpler.task_interface import DataType

from .....common.deployment import core_lists, require_die
from . import layout as L

FIELDS = ("wa", "sa", "wb", "sb")
SHAPES = ((8, 4096, 1024), (8, 1024, 128), (8192, 5120), (5120, 256))
FRAME_BYTES = L.ARENA + 64 * 40


def prepare(worker, inputs, *, device_ids, pending, placement=None):
    rows = core_lists(placement, 20)
    slots = tuple((child, rows[child][block]) for block in range(20) for child in range(4))
    memories = require_die(worker, device_ids)
    if pending["worker"] is not worker or tuple(pending["device_ids"]) != tuple(device_ids):
        raise ValueError("WO input belongs to another Worker or Device mapping")
    for source in pending["sources"]:
        memories[0].bind_input(source, shape=tuple(source.shapes), dtype=DataType.UINT8)
    bound = tuple(
        {
            name: memory.bind_input(inputs[name], shape=shape, dtype=DataType.UINT8)
            for name, shape in zip(FIELDS, SHAPES, strict=True)
        }
        for memory in memories
    )
    windows = []
    try:
        for memory, row in zip(memories, rows, strict=True):
            windows.append(memory.alloc_local(row, shape=(FRAME_BYTES,), dtype=DataType.UINT8))
    except BaseException:
        for memory, row in zip(memories, windows, strict=False):
            memory.free_local(row)
        raise
    return dict(
        worker=worker,
        placement=slots,
        cores=rows,
        device_ids=tuple(device_ids),
        memories=tuple(memories),
        inputs=bound,
        windows=tuple(windows),
        pending=pending,
        outputs={
            "attention_out": dict(
                windows=tuple(windows),
                offset=L.OUT,
                shape=(8, 64),
                dtype=DataType.BFLOAT16,
                owners=80,
                placement=slots,
            )
        },
    )
