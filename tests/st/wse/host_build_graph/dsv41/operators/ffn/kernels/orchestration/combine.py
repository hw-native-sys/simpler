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
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import require_die
from .....common.exchange.native import upload
from .....common.host_binding import encode_bf16, validate
from .....common.peer_binding import prepare_peers
from .....common.tensor_transfer import Endpoint
from .deploy import DOWN_WIDTHS, LOCAL_TOKENS, ROUTED_DOWN_OWNERS, _upload

WIDTH = 64
SLOTS = 4
TOKENS = LOCAL_TOKENS


@dataclass
class Binding:
    blocks: tuple
    outputs: dict
    peers: object
    source_count: int
    next_global_offset: int

    def launch(self, orch, handles, config, *, dependencies=()):
        workers = list(range(len(self.blocks)))
        publications = []
        for child in workers:
            args = TaskArgs()
            args.add_tensor(self.peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.peers.transport[child], TensorArgType.INOUT)
            args.add_scalar(self.source_count)
            for dependency in dependencies:
                args.add_dep(dependency)
            publications.append(args)
        published = orch.submit_next_level_group(handles["publish"], publications, config, workers=workers)

        arguments = []
        for child, blocks in enumerate(self.blocks):
            args = TaskArgs()
            for arena, metadata, gather in blocks:
                args.add_tensor(arena.tensor(), TensorArgType.INOUT)
                args.add_tensor(metadata.tensor(), TensorArgType.INPUT)
                args.add_tensor(gather, TensorArgType.INPUT)
            args.add_tensor(self.peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.peers.transport[child], TensorArgType.INPUT)
            # TODO(sync issue #33): Subscribe to the actual producers instead of waiting for the full publication group.
            args.add_dep(published)
            arguments.append(args)
        return orch.submit_next_level_group(handles["combine"], arguments, config, workers=workers)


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
    """Include the seven metadata words bound to the Combine entry."""
    return _layout()[2] + 7 * 8


def _destinations(memories, device_ids, sram_offset, outputs, routes, mixed, remote):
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
    for rank in range(ROUTED_DOWN_OWNERS):
        core, child = divmod(rank, len(memories))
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
        add(f"rows_{slot}", outputs[slot], ROUTED_DOWN_OWNERS * WIDTH // stride, TOKENS * stride * 2)
    add("selection", routes["selection"], TOKENS, 48)
    add("post_z", mixed["post_z"], ROUTED_DOWN_OWNERS, TOKENS * 4 * WIDTH * 2)
    add("ffn_coeff", mixed["ffn_coeff"], ROUTED_DOWN_OWNERS, TOKENS * 24 * 4)
    if not isinstance(remote, np.ndarray):
        add("remote", remote, ROUTED_DOWN_OWNERS, TOKENS * 3 * WIDTH * 2)
    return sources, indices


def prepare(worker, experts, routes, mixed, remote, *, sram_offset, global_offset, device_ids=(0, 1, 2, 3)):
    memories = require_die(worker, device_ids)
    outputs = [experts[f"slot{slot}_result"] for slot in range(SLOTS)]
    if isinstance(remote, np.ndarray) and remote.shape != (TOKENS, 3, ROUTED_DOWN_OWNERS * WIDTH):
        raise ValueError("combine requires remote expert outputs [8,3,5120]")
    sizes, offsets, total = _layout()
    sources, indices = _sources(outputs, routes, mixed, remote)
    local_inputs = []
    result = {"x": [], "pre_mix": []}
    frames = _destinations(memories, device_ids, sram_offset, outputs, routes, mixed, remote)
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
        local_inputs.append((arena, meta, spans))
        for name, values in result.items():
            values.append(fields[name])
    readers = [set() for _ in sources]
    for arena, _, spans in local_inputs:
        for source, source_offset, destination_offset, length in spans:
            if source_offset + length > sources[source].nbytes or destination_offset + length > arena.nbytes:
                raise ValueError("Combine segment exceeds its source or destination view")
            readers[source].add(arena.device_id)
    peers = prepare_peers(
        worker,
        sources,
        memories,
        consumer_devices=device_ids,
        consumer_devices_by_source=readers,
        device_ids=device_ids,
        global_offset=global_offset,
    )
    blocks, cursor = _bind_gathers(worker, memories, local_inputs, sources, peers.next_global_offset)
    return Binding(blocks, {name: tuple(values) for name, values in result.items()}, peers, len(sources), cursor)


def _gather_config(rank, source_count, extent, spans=()):
    # Matches GatherConfig followed by exchange::Segment records in combine.cpp.
    return struct.pack("<4I", rank, source_count, len(spans), extent) + b"".join(
        struct.pack("<4I", *span) for span in spans
    )


def _bind_gathers(worker, memories, local_inputs, sources, cursor):
    gm = tuple(memory.get_base_addr(memory="global") for memory in memories)
    max_source = max(source.nbytes for source in sources)
    arguments = [[] for _ in memories]
    for rank, (arena, metadata, spans) in enumerate(local_inputs):
        payload = _gather_config(rank, len(sources), max(arena.nbytes, max_source), spans)
        address = gm[arena.child] + cursor
        upload(worker, address, payload)
        cursor += (len(payload) + 63) // 64 * 64
        config = address.tensor(shapes=(len(payload),), dtype=DataType.UINT8)
        arguments[arena.child].append((arena, metadata, config))
    return tuple(map(tuple, arguments)), cursor
