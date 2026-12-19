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
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from .....common.deployment import place_blocks, require_die
from .....common.exchange import native
from .....common.host_binding import encode_bf16, validate
from .....common.tensor_transfer import Endpoint
from .deploy import DOWN_WIDTHS, LOCAL_TOKENS, _launch, _upload

HIDDEN_OWNERS = 80
WIDTH = 64
SLOTS = 4
TOKENS = LOCAL_TOKENS


@dataclass
class Binding:
    capacity: int
    arenas: tuple
    metadata: tuple
    outputs: dict
    transfers: object
    next_global_offset: int

    def register(self, worker, program):
        with ExitStack() as rollback:
            core = program.register(worker, range(1, 31))
            for handle in core.values():
                rollback.callback(worker.unregister, handle)
            exchange = program.exchange.register(worker, self.transfers.counts)
            rollback.pop_all()
        return dict(core=core, exchange=exchange)

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = self.transfers.launch(orch, handles["exchange"], config, dependencies=dependencies)
        return _launch(self, orch, handles["core"], 136, range(80), config, ready)


def _layout():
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


def frame_bytes():
    """Include the seven metadata words and the reserved argument views in _launch."""
    return _layout()[2] + 7 * 8 + 64 + 32


def _destinations(memories, device_ids, sram_offset, outputs, routes, mixed, remote, placement):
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
    span = frame_bytes()
    frames = []
    for child, core in place_blocks(((rank % 4, rank // 4) for rank in range(HIDDEN_OWNERS)), placement):
        address = memories[child].get_base_addr(coreid=core) + sram_offset
        frames.append(Endpoint(address, span, child, core, device_ids[child]))
    validate(memories, device_ids, live=live, writes=[(f"combine[{i}]", ep) for i, ep in enumerate(frames)])
    return frames


def _sources(outputs, routes, mixed, remote):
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


def prepare(
    worker, experts, routes, mixed, remote, *, sram_offset, global_offset, device_ids=(0, 1, 2, 3), placement=None
):
    memories = require_die(worker, device_ids)
    outputs = [experts[f"slot{slot}_result"] for slot in range(SLOTS)]
    if isinstance(remote, np.ndarray) and remote.shape != (TOKENS, 3, HIDDEN_OWNERS * WIDTH):
        raise ValueError("combine requires remote expert outputs [8,3,5120]")
    sizes, offsets, total = _layout()
    sources, indices = _sources(outputs, routes, mixed, remote)
    arenas, metadata, receivers = [], [], []
    result = {"x": [], "pre_mix": []}
    frames = _destinations(memories, device_ids, sram_offset, outputs, routes, mixed, remote, placement)
    for block, frame in enumerate(frames):
        arena = frame.slice(0, total)
        fields = {name: arena.slice(offsets[name], size) for name, size in sizes.items()}
        _upload(worker, arena, bytes(total))
        addresses, spans = [], []
        for slot, stride in enumerate(DOWN_WIDTHS):
            shard, column = divmod(block * WIDTH, stride)
            rows = f"rows_{slot}"
            source = indices[rows] + shard
            if stride == WIDTH:
                spans.append((source, 0, offsets[rows], sizes[rows]))
            else:
                for row in range(TOKENS):
                    spans.append((source, 2 * (row * stride + column), offsets[rows] + 2 * row * WIDTH, 2 * WIDTH))
            addresses.append(fields[rows].address.base)
        _upload(worker, fields["sources"], struct.pack("<4Q", *addresses))
        selections = []
        for token in range(TOKENS):
            spans.append((indices["selection"] + token, 0, offsets["selection_rows"] + 48 * token, 48))
            selections.append(fields["selection_rows"].address.base + 48 * token)
        _upload(worker, fields["selection"], struct.pack("<8Q", *selections))
        if isinstance(remote, np.ndarray):
            _upload(worker, fields["remote"], encode_bf16(remote[:, :, block * WIDTH : (block + 1) * WIDTH]))
        else:
            spans.append((indices["remote"] + block, 0, offsets["remote"], sizes["remote"]))
        spans.append((indices["post_z"] + block, 0, offsets["post_z"], sizes["post_z"]))
        spans.append((indices["ffn_coeff"] + block, 0, offsets["coefficients"], sizes["coefficients"]))
        receivers.append((block, arena, arena, spans))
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
    transfers = native.prepare(
        worker,
        [dict(kind="segments", sources=sources, receivers=receivers)],
        memories,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    return Binding(
        TOKENS,
        tuple(arenas),
        tuple(metadata),
        {name: tuple(values) for name, values in result.items()},
        transfers,
        transfers.next_global_offset,
    )
