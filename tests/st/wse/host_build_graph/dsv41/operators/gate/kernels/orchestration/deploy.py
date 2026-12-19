# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind existing HC FFN outputs and reserve native Gate pending storage."""

from simpler.task_interface import DataType

from .....common.deployment import require_die


def route_capacity(routes):
    return 8 * ((max(8, max(len(route) + 8 for route in routes[:3])) + 7) // 8)  # noqa: PLW3301 -- original capacity formula.


def frame_bytes(capacity):
    """Reserve the arena, metadata words and argument views used by the native launch."""
    return layout(capacity)[2]


def layout(capacity):
    # The two fields read by gate_to_roots stay in one narrow source envelope.
    sizes = dict(
        x=8 * 64 * 2,
        selection=48,
        scores=8 * 384 * 4,
        scratch=8192,
        x_full=8 * 5120 * 2,
        table=8 * 48,
        count=8,
        map=capacity * 8,
        pair=capacity * 8,
        input_q=capacity * 5120,
        input_s=capacity * 160,
    )
    offsets, cursor = {}, 0
    for name, size in sizes.items():
        cursor = (cursor + 511) // 512 * 512
        offsets[name] = cursor
        cursor += size
    for index, count in enumerate((80, 91, 91, 120)):
        cursor = (cursor + 511) // 512 * 512
        offsets[f"directory{index}"] = cursor
        sizes[f"directory{index}"] = count * 40
        cursor += count * 40
    return offsets, sizes, (cursor + 511) // 512 * 512


def prepare(worker, inputs, *, capacity, external_rows, device_ids, frames=None):
    memories = require_die(worker, device_ids)
    source = tuple(inputs["hc_frames"])
    if len(source) != 80:
        raise ValueError("Gate requires eighty logical score-owner input descriptors")
    source = tuple(memories[0].bind_input(value, shape=tuple(value.shapes), dtype=DataType.UINT8) for value in source)
    weights = inputs["weights"]
    weights = memories[0].bind_input(weights, shape=tuple(weights.shapes), dtype=DataType.UINT8)
    count = frame_bytes(capacity)
    allocations = []
    if frames is None:
        try:
            for memory in memories:
                allocations.append(memory.alloc_local(range(30), shape=(count,), dtype=DataType.UINT8))
        except Exception:
            for memory, addresses in zip(memories, allocations, strict=False):
                memory.free_local(addresses)
            raise
        frames = tuple(address.tensor((count,), DataType.UINT8) for row in allocations for address in row)
    else:
        frames = tuple(frames)
        if len(frames) != 120 or any(tuple(value.shapes) != (count,) for value in frames):
            raise ValueError("Gate private frame storage contract")
    return dict(
        frames=frames,
        hc_frames=source,
        weights=weights,
        capacity=capacity,
        external_rows=external_rows,
        device_ids=tuple(device_ids),
        allocations=tuple(allocations),
        pending=dict(frames=frames, layout="physical120", capacity=capacity),
    )
