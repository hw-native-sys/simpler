# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original resident expert combine binding for eighty hidden-column owners."""

import struct
from dataclasses import dataclass

import numpy as np

from .....common import tensor_transfer
from .....common.deployment import EXPERT_UP, require_die
from .....common.host_binding import encode_bf16, validate
from .....common.tensor_transfer import Edge, Endpoint
from .deploy import DOWN_WIDTHS, _launch, _upload

HIDDEN_OWNERS = 80
WIDTH = 64
SLOTS = 4
TOKENS = 8


@dataclass
class Binding:
    capacity: int
    arenas: tuple
    metadata: tuple
    outputs: dict
    transfers: object
    next_global_offset: int

    def register(self, worker, program):
        return dict(
            core=program.register(worker, range(1, 31)),
            transfer=program.transfer.register(worker, self.transfers.counts),
        )

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = self.transfers.launch(orch, handles["transfer"], config, dependencies=dependencies)
        return _launch(self, orch, handles["core"], 136, range(80), config, ready)

    def verify(self, worker):
        return self.transfers.verify(worker)


def _layout(capacity):
    sizes = dict(
        sources=SLOTS * 24,
        selection=TOKENS * 8,
        remote=TOKENS * 3 * WIDTH * 2,
        post_z=TOKENS * 4 * WIDTH * 2,
        coefficients=TOKENS * 24 * 4,
        x=TOKENS * 4 * WIDTH * 2,
        pre_mix=TOKENS * 4 * 4,
        selection_rows=TOKENS * 48,
    )
    for slot, stride in enumerate(DOWN_WIDTHS):
        sizes[f"rows_{slot}"] = capacity * stride * 2
        sizes[f"count_{slot}"] = 8
        sizes[f"origins_{slot}"] = capacity * 8
    offsets, cursor = {}, 0
    for name, size in sizes.items():
        cursor = (cursor + 511) // 512 * 512
        offsets[name] = cursor
        cursor += size
    total = (cursor + 511) // 512 * 512
    return sizes, offsets, total


def frame_bytes(capacity):
    """Include the seven metadata words and the reserved argument views in _launch."""
    return _layout(capacity)[2] + 7 * 8 + 128 + 32


def _destinations(memories, device_ids, sram_offset, capacity, outputs, routes, mixed, remote):
    # The source combines into the first 80 hidden owners. Expert roots use
    # another permutation, so a Down shard can be live on a different rank.
    live = []
    for slot, members in enumerate(EXPERT_UP):
        live.extend((f"Down[{slot},{i}]", ep) for i, ep in enumerate(outputs[slot]))
        live.extend((name, routes[name][members[0]]) for name in ("slot_count", "slot_map"))
    live.extend(("selection", ep) for ep in routes["selection"])
    for name in ("post_z", "ffn_coeff"):
        live.extend((name, ep) for ep in mixed[name])
    if not isinstance(remote, np.ndarray):
        live.extend(("remote", ep) for ep in remote)
    span = frame_bytes(capacity)
    frames = []
    for rank in range(HIDDEN_OWNERS):
        core, child = divmod(rank, 4)
        address = memories[child].get_base_addr(coreid=core) + sram_offset
        frames.append(Endpoint(address, span, child, core, device_ids[child]))
    validate(memories, device_ids, live=live, writes=[(f"combine[{i}]", ep) for i, ep in enumerate(frames)])
    return frames


def prepare(worker, experts, routes, mixed, capacity, remote, *, sram_offset, global_offset, device_ids=(0, 1, 2, 3)):  # noqa: PLR0912 -- original resident binding loops.
    memories = require_die(worker, device_ids)
    outputs = [experts[f"slot{slot}_result"] for slot in range(SLOTS)]
    if [len(values) for values in outputs] != [80, 80, 80, 40]:
        raise ValueError("source combine requires retained ordered Down shards [80,80,80,40]")
    if isinstance(remote, np.ndarray) and remote.shape != (TOKENS, 3, HIDDEN_OWNERS * WIDTH):
        raise ValueError("combine requires remote expert outputs [8,3,5120]")
    sizes, offsets, total = _layout(capacity)
    arenas, metadata, edges = [], [], []
    result = {"x": [], "pre_mix": []}
    frames = _destinations(memories, device_ids, sram_offset, capacity, outputs, routes, mixed, remote)
    for block, frame in enumerate(frames):
        arena = frame.slice(0, total)
        fields = {name: arena.slice(offsets[name], size) for name, size in sizes.items()}
        _upload(worker, arena, bytes(total))
        addresses = []
        for slot, (stride, shards, members) in enumerate(zip(DOWN_WIDTHS, outputs, EXPERT_UP, strict=True)):
            shard, column = divmod(block * WIDTH, stride)
            for source, name in (
                (shards[shard], f"rows_{slot}"),
                (routes["slot_count"][members[0]], f"count_{slot}"),
                (routes["slot_map"][members[0]], f"origins_{slot}"),
            ):
                edges.append(Edge(source, fields[name]))
            addresses.extend(
                (
                    fields[f"rows_{slot}"].address.base + 2 * column,
                    fields[f"count_{slot}"].address.base,
                    fields[f"origins_{slot}"].address.base,
                )
            )
        _upload(worker, fields["sources"], struct.pack("<12Q", *addresses))
        selections = []
        for token, source in enumerate(routes["selection"]):
            target = fields["selection_rows"].slice(48 * token, 48)
            edges.append(Edge(source, target))
            selections.append(target.address.base)
        _upload(worker, fields["selection"], struct.pack("<8Q", *selections))
        if isinstance(remote, np.ndarray):
            _upload(worker, fields["remote"], encode_bf16(remote[:, :, block * WIDTH : (block + 1) * WIDTH]))
        else:
            edges.append(Edge(remote[block], fields["remote"]))
        for source, name in ((mixed["post_z"][block], "post_z"), (mixed["ffn_coeff"][block], "coefficients")):
            edges.append(Edge(source, fields[name]))
        meta = frame.slice(total, 7 * 8)
        _upload(
            worker,
            meta,
            struct.pack(
                "<7Q",
                *[
                    offsets[name]
                    for name in ("sources", "selection", "remote", "post_z", "coefficients", "x", "pre_mix")
                ],
            ),
        )
        arenas.append(arena)
        metadata.append(meta)
        for name, values in result.items():
            values.append(fields[name])
    transfers = tensor_transfer.prepare(worker, edges, memories, global_offset=global_offset, device_ids=device_ids)
    return Binding(
        capacity,
        tuple(arenas),
        tuple(metadata),
        {name: tuple(values) for name, values in result.items()},
        transfers,
        transfers.next_global_offset,
    )
