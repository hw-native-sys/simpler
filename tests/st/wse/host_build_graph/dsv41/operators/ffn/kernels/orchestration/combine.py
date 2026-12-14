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
from .....common.deployment import EXPERT_UP, balanced_expert_placement, require_die
from .....common.host_binding import encode_bf16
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


def prepare(worker, experts, routes, mixed, capacity, remote, *, sram_offset, global_offset, device_ids=(0, 1, 2, 3)):  # noqa: PLR0912 -- original resident binding loops.
    memories = require_die(worker, device_ids)
    outputs = [experts[f"slot{slot}_result"] for slot in range(SLOTS)]
    if [len(values) for values in outputs] != [80, 80, 80, 40]:
        raise ValueError("source combine requires retained ordered Down shards [80,80,80,40]")
    if isinstance(remote, np.ndarray) and remote.shape != (TOKENS, 3, HIDDEN_OWNERS * WIDTH):
        raise ValueError("combine requires remote expert outputs [8,3,5120]")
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
    arenas, metadata, edges = [], [], []
    result = {"x": [], "pre_mix": []}
    placement = balanced_expert_placement(device_ids)
    for block, (child, core, device) in enumerate(placement[:80]):
        base = memories[child].get_base_addr(coreid=core) + sram_offset
        arena = Endpoint(base, total, child, core, device)
        fields = {name: arena.slice(offsets[name], size) for name, size in sizes.items()}
        source_endpoints = []
        for stride, shards, members in zip(DOWN_WIDTHS, outputs, EXPERT_UP, strict=True):
            shard, _ = divmod(block * WIDTH, stride)
            source_endpoints.extend((shards[shard], routes["slot_count"][members[0]], routes["slot_map"][members[0]]))
        source_endpoints.extend((*routes["selection"], mixed["post_z"][block], mixed["ffn_coeff"][block]))
        if not isinstance(remote, np.ndarray):
            source_endpoints.append(remote[block])
        for source in source_endpoints:
            if (
                source.child == child
                and source.core == core
                and max(source.address.base, base.base)
                < min(source.address.base + source.nbytes, base.base + total + 56)
            ):
                raise ValueError("combine input is still live in its requested private SRAM frame")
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
        meta = Endpoint(base + total, 56, child, core, device)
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
