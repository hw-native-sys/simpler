# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind local FFN weights, activation replicas and slot collectives."""

from dataclasses import dataclass

import numpy as np

from .....common.deployment import EXPERT_UP, balanced_expert_placement, place_blocks
from .....common.host_binding import validate
from .....common.role_frames import Frame, reserve
from .....common.tensor_transfer import Endpoint

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)
DOWN_WIDTHS = (64, 64, 64, 128)


LOCAL_TOKENS = 8


FIELDS = ("gate_w", "gate_s", "up_w", "up_s", "hidden") + tuple(
    f"{slot}_{key}"
    for slot in range(4)
    for key in ("input", "source", "q", "s", "w", "ws", "local", "hidden_peers", "output", "published", "packed")
)


def _weights(payload):
    cursor = 0
    matrices = []
    for slot in range(4):
        pack = 1 if slot == 3 else 2
        fields = []
        for rows, cols in ((5120, 2304), (5120, 2304), (2304, 5120)):
            size = rows * cols // pack
            fields.append(np.frombuffer(payload, "u1", size, cursor).reshape(rows, cols // pack))
            cursor += size
            size = rows * cols // 32
            fields.append(np.frombuffer(payload, "u1", size, cursor).reshape(cols, rows // 32))
            cursor += size
        matrices.append(fields)
    if cursor != len(payload):
        raise ValueError("FFN weight encoding")
    return matrices


def _activation(plan, slot, inputs, cap, up, packed, owner, sources, pending, batch):
    name = f"{slot}_input"
    size = (cap * 5280 if up else 0) + 8 + (cap * 8 if packed else 0)
    gate = inputs.get("gate")
    if gate is None:
        q, s = inputs["shards"][slot]
        count = len(q)
        if count > cap or len(s) != count or packed:
            raise ValueError("FFN shard capacity or missing Gate origins")
        payload = np.asarray([count], "<u8").tobytes()
        if up:
            payload = (
                np.asarray(q, "u1").tobytes().ljust(cap * 5120, b"\0")
                + np.asarray(s, "u1").tobytes().ljust(cap * 160, b"\0")
                + payload
            )
        if len(payload) != size:
            raise ValueError("FFN activation encoding")
        plan.put(name, payload)
        return
    members = EXPERT_UP[slot]
    rank = next((r for r in members if gate["owners"][r] == owner), members[0])
    ep = gate["plans"][rank].endpoint("dispatch").slice(0 if up else cap * 5280, size)
    sources[slot] = batch.view(ep.tensor(), child=ep.child, core=ep.core, address=ep.address if pending else None)
    plan.table(f"{slot}_source", 1)
    if gate["owners"][rank] != owner:
        plan.sizes[name] = size


def prepare(batch, inputs, payload, capacity, device_ids, placement, pending):
    if type(capacity) is not int or capacity <= 0 or capacity % 8:
        raise ValueError("FFN requires positive multiple-of-eight capacity")
    if inputs.get("gate") is not None and tuple(device_ids) != inputs["gate"]["device_ids"]:
        raise ValueError("Gate belongs to another Device mapping")
    owners = tuple(
        30 * c + k
        for c, k, _ in balanced_expert_placement(
            device_ids, placement=placement, remapped=inputs.get("options", {}).get("remapped", False)
        )
    )
    keep = bool(inputs.get("keep_down_shards", False))
    matrices = _weights(payload)
    plans = tuple(Frame(FIELDS) for _ in owners)
    sources = [{} for _ in owners]
    words = list(owners)
    for slot, (up, group) in enumerate(zip(EXPERT_UP, DOWN_GROUPS, strict=True)):
        down = sorted(group) if keep else group
        pack = 1 if slot == 3 else 2
        gw, gs, uw, us, dw, ds = matrices[slot]
        for rank in sorted(set(up) | set(down)):
            plan = plans[rank]
            _activation(
                plan,
                slot,
                inputs,
                capacity,
                rank in up,
                keep and rank in down,
                owners[rank],
                sources[rank],
                pending,
                batch,
            )
            if rank in up:
                words[rank] |= (slot + 1) << 8
                width = 2304 // len(up)
                first = up.index(rank) * width
                for key, w, s in (("gate", gw, gs), ("up", uw, us)):
                    plan.put(key + "_w", w[:, first // pack : (first + width) // pack].tobytes())
                    plan.put(key + "_s", s[first : first + width].tobytes())
                plan.sizes["hidden"] = capacity * (width + width // 32)
            if rank in down:
                width = DOWN_WIDTHS[slot]
                first = down.index(rank) * width
                plan.put(f"{slot}_w", dw[:, first // pack : (first + width) // pack].tobytes())
                plan.put(f"{slot}_ws", ds[first : first + width].tobytes())
                plan.sizes[f"{slot}_q"] = capacity * 2304
                plan.sizes[f"{slot}_s"] = capacity * 72
                plan.sizes[f"{slot}_local"] = capacity * width * 2
                plan.table(f"{slot}_hidden_peers", len(up))
                if keep:
                    plan.sizes[f"{slot}_packed"] = 8 * width * 2
        plans[group[0]].sizes[f"{slot}_output"] = capacity * 10240
        plans[group[0]].table(f"{slot}_published", len(group))
        # Only routed slots supplied by Gate can change valid length during execution.
        if inputs.get("gate") is None or slot == 3:
            rows = 8 if inputs.get("gate") is not None else len(inputs["shards"][slot][0])
            for rank in down:
                for key, width in (("q", 2304), ("s", 72)):
                    plans[rank].initialize_range(f"{slot}_{key}", rows * width, bytes((capacity - rows) * width))
            plans[group[0]].initialize_range(f"{slot}_output", rows * 10240, bytes((capacity - rows) * 10240))
    result = reserve(batch, device_ids, owners, plans)
    for plan, views in zip(plans, sources, strict=True):
        for slot, view in views.items():
            plan.peers(f"{slot}_source", [view])
    for slot, group in enumerate(DOWN_GROUPS):
        hidden = [plans[r].view("hidden") for r in EXPERT_UP[slot]]
        for r in group:
            plans[r].peers(f"{slot}_hidden_peers", hidden)
        plans[group[0]].peers(
            f"{slot}_published", [plans[r].view(f"{slot}_local") for r in (sorted(group) if keep else group)]
        )
    result.update(capacity=capacity, keep_down_shards=keep, words=words, sources=sources)
    return result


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
