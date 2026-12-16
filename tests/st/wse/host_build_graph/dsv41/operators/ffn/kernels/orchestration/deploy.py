# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source FFN deployment, encoded weight slices and resident stage dependencies."""

import struct
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import tensor_transfer
from .....common.deployment import EXPERT_UP, balanced_expert_placement, require_die
from .....common.exchange import native
from .....common.tensor_transfer import Edge, Endpoint

DOWN_GROUPS = tuple((root,) + tuple(block for block in range(80) if block != root) for root in (0, 30, 60)) + (
    (90,) + tuple(block for block in range(80, 120) if block != 90),
)
DOWN_WIDTHS = (64, 64, 64, 128)


def encode_weight(weight, slot):
    transposed = weight.T.copy()
    if slot < 3:
        return (transposed[:, ::2] | (transposed[:, 1::2] << 4)).tobytes()
    return transposed.tobytes()


def up_weight_bytes(seed, slot, rank, part, weights, shared_weights=None):
    if slot != 3:
        return routed_columns(seed, slot, rank, part, weights)
    width = 2304 // len(EXPERT_UP[slot])
    if shared_weights is not None:
        matrix, scale = shared_weights
        column = 2304 * part + width * rank
        w = matrix[:, column : column + width].T
        ws = scale[:, column : column + width].transpose(1, 0, 2).reshape(width, 160)
    else:
        w, ws = weights(seed, slot, rank, part, width, 5120)
    return encode_weight(w, slot), ws


def routed_columns(seed, slot, lane, part, weights):
    lo = lane * 96
    base, skip = divmod(lo, 64)
    panels = [weights(seed, slot, rank, part, 64, 5120) for rank in (base, base + 1)]
    w, s = (np.concatenate(arr)[skip : skip + 96] for arr in zip(*panels))
    return encode_weight(w, slot), s


def down_partition(revised):
    tiles = np.arange(37)
    if revised:
        return (160 * np.minimum(tiles, 32)).astype("<u4")
    return (16 * (320 * tiles // 36)).astype("<u4")


def down_weight_slice(seed, slot, start, end, weights):
    # Recover the original logical columns even when a new slice crosses old rank boundaries.
    old = down_partition(False)
    codes = []
    scales = []
    for j, (left, right) in enumerate(zip(old[:-1], old[1:])):
        lo, hi = max(start, int(left)), min(end, int(right))
        if lo >= hi:
            continue
        w, s = weights(seed, slot, j, 2, int(right - left), 2304)
        codes.append(w[lo - int(left) : hi - int(left)])
        scales.append(s[lo - int(left) : hi - int(left)])
    return np.concatenate(codes), np.concatenate(scales)


def down_weight_bytes(seed, slot, first, end, weights):
    w, scales = down_weight_slice(seed, slot, first, end, weights)
    return encode_weight(w, slot), scales


METADATA_WORDS = 72


def frame_bytes(capacity):
    """Include the ABI record and the same argument reservation as Binding.arena_bytes."""
    return layout(capacity)[2] + 8 * METADATA_WORDS + 256


def layout(capacity):
    sizes = dict(
        input_q=capacity * 5120,
        input_s=capacity * 160,
        hq=capacity * 96,
        hs=capacity * 3,
        count=8,
        gate_w=5120 * 64,
        gate_s=96 * 160,
        up_w=5120 * 64,
        up_s=96 * 160,
        sync=32,
    )
    for slot in range(4):
        width = DOWN_WIDTHS[slot]
        for name, size in dict(
            count=8,
            q=capacity * 2304,
            s=capacity * 72,
            w=2304 * width // (1 if slot == 3 else 2),
            ws=width * 72,
            local=capacity * width * 2,
            output=capacity * 5120 * 2,
            prefix=81 * 4,
            qp=121 * 4,
            sp=121 * 4,
        ).items():
            sizes[f"{slot}_{name}"] = size
    offsets, cursor = {}, 512
    for name, size in sizes.items():
        cursor = (cursor + 511) // 512 * 512
        offsets[name] = cursor
        cursor += size
    return offsets, sizes, (cursor + 511) // 512 * 512


@dataclass
class Binding:
    capacity: int
    device_ids: tuple
    arenas: tuple
    metadata: tuple
    fields: dict
    gathers: tuple
    publications: tuple
    gather_peers: tuple
    publish_peers: tuple
    gather_observations: tuple
    publish_observations: tuple
    relocation: object
    counts: object
    keep_down_shards: bool
    next_global_offset: int

    @property
    def arena_bytes(self):
        return self.metadata[0].address.base + self.metadata[0].nbytes + 256 - self.arenas[0].address.base

    def register(self, worker, program):
        exchange_counts = set()
        for plan in (*self.gathers, *self.publications):
            exchange_counts |= plan.counts
        transfers = self.counts.counts | (set() if self.relocation is None else self.relocation.counts)
        return dict(
            core=program.register(worker, range(1, 31)),
            exchange=program.exchange.register(worker, exchange_counts),
            transfer=program.transfer.register(worker, transfers),
        )

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = tuple(dependencies)
        if self.relocation is not None:
            ready = self.relocation.launch(orch, handles["transfer"], config, dependencies=ready)
        ready = self.counts.launch(orch, handles["transfer"], config, dependencies=ready)
        ready = _launch(self, orch, handles["core"], 144, range(120), config, ready, barriers=True)
        ready = _launch(self, orch, handles["core"], 44, range(120), config, ready)
        ready = _launch(self, orch, handles["core"], 144, range(120), config, ready, barriers=True)
        for slot, (producers, consumers) in enumerate(zip(EXPERT_UP, DOWN_GROUPS, strict=True)):
            consumers = tuple(sorted(consumers)) if self.keep_down_shards else consumers
            members = producers + tuple(rank for rank in consumers if rank not in producers)
            published = self.gathers[slot].launch(orch, handles["exchange"], config, dependencies=ready)
            ready = _launch(
                self,
                orch,
                handles["core"],
                46,
                members,
                config,
                published,
                slot=slot,
                barriers=True,
                peers=self.gather_peers[slot],
                observations=self.gather_observations[slot],
            )
        ready = _launch(self, orch, handles["core"], 144, range(120), config, ready, barriers=True)
        ready = _launch(self, orch, handles["core"], 47, range(120), config, ready)
        if not self.keep_down_shards:
            ready = _launch(self, orch, handles["core"], 144, range(120), config, ready, barriers=True)
            for slot, consumers in enumerate(DOWN_GROUPS):
                published = self.publications[slot].launch(orch, handles["exchange"], config, dependencies=ready)
                ready = _launch(
                    self,
                    orch,
                    handles["core"],
                    48,
                    consumers,
                    config,
                    published,
                    slot=slot,
                    barriers=True,
                    peers=self.publish_peers[slot],
                    observations=self.publish_observations[slot],
                )
        return ready

    def resident_outputs(self):
        result = {}
        for slot, consumers in enumerate(DOWN_GROUPS):
            if self.keep_down_shards:
                result[f"slot{slot}_result"] = tuple(self.fields[f"{slot}_local"][rank] for rank in sorted(consumers))
            else:
                result[f"slot{slot}_result"] = (self.fields[f"{slot}_output"][consumers[0]],)
        return result

    def verify(self, worker):
        result = dict(counts=self.counts.verify(worker), gathers=[], publications=[])
        if self.relocation is not None:
            result["resident_inputs"] = self.relocation.verify(worker)
        for peers, observations in zip(self.gather_peers, self.gather_observations, strict=True):
            result["gathers"].append(_verify_routes(worker, peers, observations, len(peers.payloads[0]) // 32))
        if not self.keep_down_shards:
            for peers, observations in zip(self.publish_peers, self.publish_observations, strict=True):
                result["publications"].append(_verify_routes(worker, peers, observations, len(peers.payloads[0]) // 32))
        return result


def prepare(  # noqa: PLR0912, PLR0915 -- source deployment order is retained.
    worker, inputs, *, sram_offset=0, global_offset=0x100000, device_ids=(0, 1, 2, 3), resident=None, reservations=None
):
    memories = require_die(worker, device_ids)
    cap = inputs.get("capacity")
    if cap is None and resident is not None:
        cap = resident.get("capacity")
    standalone = cap is None
    if standalone:
        cap = 8 * ((max(1, max(len(q) for q, _ in inputs["shards"])) + 7) // 8)  # noqa: PLW3301 -- original capacity formula.
    keep = inputs.get("keep_down_shards", False)
    seed = inputs["options"].get("seed", 41112)
    offsets, sizes, total = layout(cap)
    placement = balanced_expert_placement(device_ids, remapped=inputs["options"].get("remapped", False))
    if reservations is not None:
        reservations.check_devices(device_ids)
        if sram_offset or global_offset != 0x100000:
            raise ValueError("reserved preparation owns its SRAM and GM offsets")
        sram_offset = reservations.reserve(
            "ffn",
            frame_bytes(cap),
            tuple((child, core) for child, core, _ in placement),
            reason="original FFN zero-initializes the full frame; expert inputs/counts need transfer staging",
        )
        global_offset = reservations.global_offset
    arenas, metadata, records = [], [], []
    fields = {name: [] for name in offsets}
    for rank, (child, core, device) in enumerate(placement):
        address = memories[child].get_base_addr(coreid=core) + sram_offset
        arena = Endpoint(address, total, child, core, device)
        if resident is not None:
            for name in ("slot_count", "expert_input_q", "expert_input_s"):
                for source in resident[name]:
                    if (source.child, source.core) == (child, core) and max(source.address.base, address.base) < min(
                        source.address.base + source.nbytes, address.base + total + 1024
                    ):
                        raise ValueError("resident FFN input overlaps its requested private SRAM frame")
        arenas.append(arena)
        _upload(worker, arena, bytes(total))
        record = (
            [offsets[name] for name in ("input_q", "input_s", "gate_w", "gate_s", "up_w", "up_s", "hq", "hs", "count")]
            + [0]
            + [0] * (METADATA_WORDS - 10)
        )
        record[71] = offsets["sync"]
        records.append(record)
        metadata.append(Endpoint(address + total, 8 * len(record), child, core, device))
        for name in offsets:
            fields[name].append(arena.slice(offsets[name], sizes[name]))
    fields = {name: tuple(values) for name, values in fields.items()}
    edges = []
    for slot, members in enumerate(EXPERT_UP):
        for lane, rank in enumerate(members):
            records[rank][9] = slot + 1
            if standalone:
                q, scale = inputs["shards"][slot]
                _upload(worker, fields["count"][rank], np.asarray([len(q)], "<u8").tobytes())
                if len(q):
                    _upload(worker, fields["input_q"][rank], q.tobytes())
                    _upload(worker, fields["input_s"][rank], scale.tobytes())
            else:
                if resident is None:
                    raise ValueError("source composed FFN requires actual resident gate endpoints")
                for source, name in (
                    ("slot_count", "count"),
                    ("expert_input_q", "input_q"),
                    ("expert_input_s", "input_s"),
                ):
                    edges.append(Edge(resident[source][rank], fields[name][rank]))
            for part, key in enumerate(("gate", "up")):
                weight, scale = up_weight_bytes(
                    seed, slot, lane, part, inputs["expert_weights"], inputs.get("shared_weights")
                )
                _upload(worker, fields[key + "_w"][rank], weight)
                _upload(worker, fields[key + "_s"][rank], scale.tobytes())
    cursor = global_offset
    relocation = None
    if edges:
        relocation = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        cursor = relocation.next_global_offset
    count_edges = []
    gather_peers = []
    publish_peers = []
    gathers = []
    publications = []
    gather_observations = []
    publish_observations = []
    for slot, (producers, original_consumers, width) in enumerate(
        zip(EXPERT_UP, DOWN_GROUPS, DOWN_WIDTHS, strict=True)
    ):
        consumers = tuple(sorted(original_consumers)) if keep else original_consumers
        members = producers + tuple(rank for rank in consumers if rank not in producers)
        qprefix = np.cumsum([0] + [2304 // len(producers) if rank in producers else 0 for rank in members], dtype="<u4")
        sprefix = qprefix // 32
        prefix = np.arange(len(consumers) + 1, dtype="<u4") * (2 * width)
        root = producers[0]
        for rank in range(120):
            active = rank in consumers
            record = records[rank]
            start = 10 + 10 * slot
            record[start : start + 10] = [offsets[f"{slot}_{name}"] for name in ("count", "q", "s", "w", "ws")] + [
                offsets[f"{slot}_local"] if active else 0,
                offsets[f"{slot}_output"] if active and not keep else 0,
                consumers.index(rank) if active else 0,
                offsets[f"{slot}_prefix"],
                offsets[f"{slot}_qp"],
            ]
            record[59 + slot] = offsets[f"{slot}_sp"]
            record[63 + slot] = len(members)
            record[67 + slot] = len(consumers)
            count_edges.append(Edge(fields["count"][root], fields[f"{slot}_count"][rank]))
            if rank in members:
                record[51 + slot] = members.index(rank)
                _upload(worker, fields[f"{slot}_qp"][rank], qprefix.tobytes())
                _upload(worker, fields[f"{slot}_sp"][rank], sprefix.tobytes())
            if active:
                lane = consumers.index(rank)
                record[55 + slot] = lane
                _upload(worker, fields[f"{slot}_prefix"][rank], prefix.tobytes())
                weight, scale = down_weight_bytes(
                    seed, slot, lane * width, (lane + 1) * width, inputs["expert_weights"]
                )
                _upload(worker, fields[f"{slot}_w"][rank], weight)
                _upload(worker, fields[f"{slot}_ws"][rank], scale.tobytes())
        sources = [arenas[rank].slice(offsets["hq"], offsets["hs"] + 3 * cap - offsets["hq"]) for rank in members]
        peers, publication = native.prepare_publication(
            worker,
            sources,
            memories,
            consumer_devices=device_ids,
            global_offset=cursor,
            device_ids=device_ids,
            source_indices=range(len(producers)),
        )
        cursor = publication.next_global_offset
        observations, cursor = _observations(worker, members, arenas, memories, len(members), cursor)
        gather_peers.append(peers)
        gathers.append(publication)
        gather_observations.append(observations)
        if not keep:
            sources = [fields[f"{slot}_local"][rank] for rank in consumers]
            peers, publication = native.prepare_publication(
                worker,
                sources,
                memories,
                consumer_devices=(sources[0].device_id,),
                global_offset=cursor,
                device_ids=device_ids,
            )
            cursor = publication.next_global_offset
            observations, cursor = _observations(worker, consumers, arenas, memories, len(consumers), cursor)
            publish_peers.append(peers)
            publications.append(publication)
            publish_observations.append(observations)
    counts = tensor_transfer.prepare(worker, count_edges, memories, global_offset=cursor, device_ids=device_ids)
    for metadata_endpoint, record in zip(metadata, records, strict=True):
        _upload(worker, metadata_endpoint, struct.pack("<" + "Q" * len(record), *record))
    result = Binding(
        cap,
        tuple(device_ids),
        tuple(arenas),
        tuple(metadata),
        fields,
        tuple(gathers),
        tuple(publications),
        tuple(gather_peers),
        tuple(publish_peers),
        tuple(gather_observations),
        tuple(publish_observations),
        relocation,
        counts,
        keep,
        counts.next_global_offset,
    )
    if reservations is None:
        return result
    outputs = result.resident_outputs()
    return reservations.finish(result, outputs)


def _upload(worker, endpoint, payload):
    if len(payload) > endpoint.nbytes:
        raise ValueError("payload exceeds its source-declared resident allocation")
    native.upload(worker, endpoint.address, payload)


def _launch(  # noqa: PLR0913 -- the native launch has five concrete Tensor bindings.
    binding,
    orch,
    handles,
    entry,
    members,
    config,
    dependencies,
    *,
    slot=0,
    barriers=False,
    peers=None,
    observations=None,
):
    grouped = {}
    for logical in members:
        endpoint = binding.arenas[logical]
        grouped.setdefault(endpoint.child, []).append(logical)
    by_width = {}
    for child, logicals in grouped.items():
        by_width.setdefault(len(logicals), {})[child] = logicals
    complete = []
    for count, children in by_width.items():
        arguments = []
        for child, logicals in children.items():
            args = TaskArgs()
            packed = [0, 0, 0]
            for index, logical in enumerate(logicals):
                arena, metadata = binding.arenas[logical], binding.metadata[logical]
                endpoints = (
                    (metadata.address + metadata.nbytes).tensor(shapes=(32,), dtype=DataType.UINT8)
                    if peers is None
                    else peers.endpoints[child]
                )
                observation = (
                    (metadata.address + metadata.nbytes + 64).tensor(shapes=(56,), dtype=DataType.UINT8)
                    if observations is None
                    else observations[logical].tensor()
                )
                for tensor, direction in (
                    (arena.tensor(), TensorArgType.INOUT),
                    (metadata.tensor(), TensorArgType.INPUT),
                    (endpoints, TensorArgType.INPUT),
                    (observation, TensorArgType.INOUT),
                ):
                    args.add_tensor(tensor, direction)
                packed[index // 12] |= arena.core << (5 * (index % 12))
            # Gather/publish consume an immutable publication. The aggregate is
            # one shared input in this Chip task, not a repeated per-Core writer.
            first_metadata = binding.metadata[logicals[0]]
            transport = (
                (first_metadata.address + first_metadata.nbytes + 128).tensor(shapes=(32,), dtype=DataType.UINT8)
                if peers is None or peers.transport[child] is None
                else peers.transport[child]
            )
            args.add_tensor(transport, TensorArgType.INPUT)
            for scalar in (count, entry, slot, binding.capacity, int(barriers), *packed):
                args.add_scalar(scalar)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        complete.append(orch.submit_next_level_group(handles[count], arguments, config, workers=list(children)))
    return tuple(complete)


def _observations(worker, members, arenas, memories, source_count, cursor):
    records = {}
    for logical in members:
        owner = arenas[logical]
        size = 4 * source_count * 56
        address = memories[owner.child].get_base_addr(memory="global") + cursor
        cursor += (size + 63) // 64 * 64
        records[logical] = Endpoint(address, size, owner.child, owner.core, owner.device_id)
        _upload(worker, records[logical], bytes(size))
    return records, cursor


def _verify_routes(worker, peers, observations, source_count):
    result = dict(records=0, local=0, foreign=0, zero_byte_resolutions=0, zero_byte_local=0, zero_byte_foreign=0)
    for logical, endpoint in observations.items():
        host = worker.create_buffer(endpoint.nbytes)
        try:
            worker.copy_from(host, endpoint.address)
            raw = bytes(host.shm.buf)
        finally:
            worker.release_buffer(host)
        table = peers.payloads[endpoint.child]
        for pe in range(4):
            for source in range(source_count):
                values = struct.unpack_from("<5Q4I", raw, 56 * (pe * source_count + source))
                if not any(values):
                    continue
                base, extent, relative, address, count, device, core, consumer, foreign = values
                sram, published, size, source_device, source_core = struct.unpack_from("<3Q2I", table, source * 32)
                if (
                    (base, extent, device, core, consumer)
                    != (sram, size, source_device, source_core, endpoint.device_id)
                    or relative + count > extent
                    or foreign != int(device != consumer)
                    or address != (published if foreign else sram) + relative
                ):
                    raise AssertionError("executed collective address differs from its actual source Endpoint")
                if count == 0:
                    # gather_rows resolves its ordered source even with rows=0;
                    # that address resolution issues no payload TLOAD/TSTORE.
                    result["zero_byte_resolutions"] += 1
                    result["zero_byte_foreign" if foreign else "zero_byte_local"] += 1
                    continue
                result["records"] += 1
                result["foreign" if foreign else "local"] += 1
    return result
