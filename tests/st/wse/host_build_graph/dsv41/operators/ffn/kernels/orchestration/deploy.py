# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind complete native Gate operands and reserve uniform FFN private frames."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, Tensor

from .....common.deployment import place_blocks, require_die
from .....common.host_binding import validate
from .....common.tensor_transfer import Endpoint

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)
DOWN_WIDTHS = (64, 64, 64, 128)


LOCAL_TOKENS = 8


def layout(capacity):
    sizes = dict(hq=capacity * 96, hs=capacity * 3)
    for slot, width in enumerate(DOWN_WIDTHS):
        for name, size in dict(
            q=capacity * 2304,
            s=capacity * 72,
            local=capacity * width * 2,
            output=capacity * 5120 * 2,
            packed=8 * width * 2,
        ).items():
            sizes[f"{slot}_{name}"] = size
    for index in range(8):
        sizes[f"table{index}"] = 120 * 40
    offsets, cursor = {}, 512
    for name, size in sizes.items():
        cursor = (cursor + 511) // 512 * 512
        offsets[name] = cursor
        cursor += size
    return offsets, sizes, (cursor + 511) // 512 * 512


def frame_bytes(capacity):
    return layout(capacity)[2]


def prepare(worker, inputs, *, capacity, device_ids, frames=None):
    if type(capacity) is not int or capacity <= 0 or capacity % 8:
        raise ValueError("FFN capacity must be a positive multiple of eight")
    memories = require_die(worker, device_ids)
    sources = tuple(inputs["gate_frames"])
    if len(sources) != 120:
        raise ValueError("Gate frames must contain all 120 descriptors in logical rank order")
    bound = tuple(memories[0].bind_input(value, shape=tuple(value.shapes), dtype=DataType.UINT8) for value in sources)
    weights = inputs["weights"]
    if not isinstance(weights, Tensor):
        raise TypeError("prepare binds an already uploaded complete FFN weight Tensor")
    weights = memories[0].bind_input(weights, shape=tuple(weights.shapes), dtype=DataType.UINT8)
    allocation_bytes = frame_bytes(capacity)
    allocations = []
    if frames is None:
        try:
            for memory in memories:
                allocations.append(memory.alloc_local(range(30), shape=(allocation_bytes,), dtype=DataType.UINT8))
        except Exception:
            for memory, addresses in zip(memories, allocations, strict=False):
                memory.free_local(addresses)
            raise
        frames = tuple(address.tensor((allocation_bytes,), DataType.UINT8) for row in allocations for address in row)
    else:
        frames = tuple(frames)
        if len(frames) != 120 or any(tuple(value.shapes) != (allocation_bytes,) for value in frames):
            raise ValueError("FFN private frame reservation differs from its uniform storage contract")
    offsets = tuple(inputs["gate_offsets"])
    if len(offsets) != 4 or any(type(offset) is not int or offset < 0 for offset in offsets):
        raise ValueError("Gate input offsets must describe q, scale, count and origin map")
    return dict(
        frames=frames,
        gate_frames=bound,
        weights=weights,
        gate_offsets=offsets,
        capacity=capacity,
        device_ids=tuple(device_ids),
        allocations=tuple(allocations),
        pending={"frames": frames, "layout": "dsv41.ffn", "capacity": capacity},
    )


HIDDEN_OWNERS = 80
WIDTH = 64
SLOTS = 4
TOKENS = LOCAL_TOKENS


@dataclass
class CombineBinding:
    capacity: int
    arenas: tuple
    metadata: tuple
    outputs: dict
    transfers: object
    next_global_offset: int


def combine_layout():
    sizes = dict(
        sources=SLOTS * 8,
        selection=TOKENS * 8,
        remote=TOKENS * 3 * WIDTH * 2,
        post_z=TOKENS * 4 * WIDTH * 2,
        coefficients=TOKENS * 24 * 4,
        x=TOKENS * 4 * WIDTH * 2,
        pre_mix=TOKENS * 4 * 4,
        selection_rows=TOKENS * 48,
    )
    for slot in range(SLOTS):
        sizes[f"rows_{slot}"] = TOKENS * WIDTH * 2
    offsets, cursor = {}, 0
    for name, size in sizes.items():
        cursor = (cursor + 511) // 512 * 512
        offsets[name] = cursor
        cursor += size
    total = (cursor + 511) // 512 * 512
    return sizes, offsets, total


def combine_frame_bytes():
    """Include the seven metadata words and the reserved argument views in _launch."""
    return combine_layout()[2] + 7 * 8 + 64 + 32


def combine_destinations(memories, device_ids, sram_offset, outputs, routes, mixed, remote, placement):
    # The source combines into the first 80 hidden owners. Expert roots use
    # another permutation, so a Down shard can be live on a different rank.
    live = []
    for slot in range(SLOTS):
        live.extend((f"Down[{slot},{i}]", ep) for i, ep in enumerate(outputs[slot]))
    live.extend(("selection", ep) for ep in routes["selection"])
    for name in ("post_z", "ffn_coeff"):
        live.extend((name, ep) for ep in mixed[name])
    if not isinstance(remote, np.ndarray):
        live.extend(("remote", ep) for ep in remote)
    span = combine_frame_bytes()
    frames = []
    for child, core in place_blocks(((rank % 4, rank // 4) for rank in range(HIDDEN_OWNERS)), placement):
        address = memories[child].get_base_addr(coreid=core) + sram_offset
        frames.append(Endpoint(address, span, child, core, device_ids[child]))
    validate(memories, device_ids, live=live, writes=[(f"combine[{i}]", ep) for i, ep in enumerate(frames)])
    return frames


def combine_sources(outputs, routes, mixed, remote):
    """Index each published shard once, including the shared expert's two-column-block shards."""
    sources, indices = [], {}

    def add(name, endpoints, count, width):
        if len(endpoints) != count or any(ep.nbytes != width for ep in endpoints):
            raise ValueError(f"invalid combine input extent for {name}")
        indices[name] = len(sources)
        sources.extend(endpoints)

    for slot, stride in enumerate(DOWN_WIDTHS):
        add(f"rows_{slot}", outputs[slot], HIDDEN_OWNERS * WIDTH // stride, TOKENS * stride * 2)
    add("selection", routes["selection"], TOKENS, 48)
    add("post_z", mixed["post_z"], HIDDEN_OWNERS, TOKENS * 4 * WIDTH * 2)
    add("ffn_coeff", mixed["ffn_coeff"], HIDDEN_OWNERS, TOKENS * 24 * 4)
    if not isinstance(remote, np.ndarray):
        add("remote", remote, HIDDEN_OWNERS, TOKENS * 3 * WIDTH * 2)
    return sources, indices
