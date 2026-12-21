# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind complete native inputs and reserve uniform pending HC FFN storage."""

from simpler.task_interface import DataType

from .....common.deployment import place_blocks, require_die
from .....common.host_binding import tensor_endpoint

FRAME_BYTES = 61440


def prepare(worker, inputs, *, device_ids, owners=None, placement=None, frames=None):
    owners = tuple(range(80)) if owners is None else tuple(owners)
    if len(owners) != 80 or len(set(owners)) != 80 or any(type(o) is not int or o not in range(120) for o in owners):
        raise ValueError("HC FFN requires 80 distinct owners within the 120-Core die")
    slots = place_blocks(((owner % 4, owner // 4) for owner in owners), placement)
    rows = tuple(tuple(core for device, core in slots if device == child) for child in range(4))
    if any(len(row) != 20 for row in rows):
        raise ValueError("HC FFN requires 20 owners on each Device")
    memories = require_die(worker, device_ids)
    for value in inputs["sources"]:
        memories[0].bind_input(value, shape=tuple(value.shapes), dtype=DataType(value.dtype))
    weights = inputs["weights"]
    weights = memories[0].bind_input(weights, shape=tuple(weights.shapes), dtype=DataType.UINT8)
    source_windows = tuple(address.tensor((address.nbytes,), DataType.UINT8) for address in inputs["source_windows"])
    allocations = []
    if frames is None:
        try:
            for memory, row in zip(memories, rows, strict=True):
                allocations.append(memory.alloc_local(row, shape=(FRAME_BYTES,), dtype=DataType.UINT8))
        except Exception:
            for memory, addresses in zip(memories, allocations, strict=False):
                memory.free_local(addresses)
            raise
        frames = tuple(address.tensor((FRAME_BYTES,), DataType.UINT8) for row in allocations for address in row)
    else:
        frames = tuple(frames)
        if len(frames) != 80 or any(tuple(value.shapes) != (FRAME_BYTES,) for value in frames):
            raise ValueError("HC FFN requires 80 private frames in local Block order")
        for index, frame in enumerate(frames):
            child, block = divmod(index, 20)
            tensor_endpoint(frame, memories[child], child=child, core=rows[child][block], device_id=device_ids[child])
    by_child = tuple(iter(frames[20 * child : 20 * (child + 1)]) for child in range(4))
    rank_frames = tuple(next(by_child[child]) for child, _ in slots)
    return dict(
        frames=frames,
        rank_frames=rank_frames,
        cores=rows,
        placement=slots,
        owners=tuple(30 * child + core for child, core in slots),
        sources=tuple(inputs["sources"]),
        source_windows=source_windows,
        weights=weights,
        allocations=tuple(allocations),
        device_ids=tuple(device_ids),
        pending={
            name: dict(frames=rank_frames, offset=offset, nbytes=size, placement=slots)
            for name, offset, size in (("post_z", 49088, 4096), ("xffn", 57024, 1024), ("ffn_coeff", 56256, 768))
        },
    )
