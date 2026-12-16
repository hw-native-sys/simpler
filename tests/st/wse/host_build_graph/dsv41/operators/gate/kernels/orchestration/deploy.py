# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source Gate deployment: hidden slicing, ordered reduction, routing and dispatch."""

import struct
from dataclasses import dataclass

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import tensor_transfer
from .....common.deployment import EXPERT_UP, balanced_expert_placement, require_die
from .....common.exchange import native
from .....common.host_binding import encode_bf16
from .....common.tensor_transfer import Edge, Endpoint

FIELDS = (
    "x",
    "weight",
    "bias",
    "scores",
    "selection",
    "scratch",
    "slot_meta",
    "routes",
    "external_q",
    "external_s",
    "x_full",
    "table",
    "count",
    "map",
    "pair",
    "packed_q",
    "packed_s",
    "input_q",
    "input_s",
)
ROOTS = tuple(members[0] for members in EXPERT_UP)
STAGES = {
    38: "gate_partial",
    39: "gate_sum",
    139: "gate_sum/gather",
    40: "gate_select",
    41: "gate_route",
    42: "pack_routed_input",
    43: "pack_shared_input",
}


def route_capacity(routes):
    return 8 * ((max(8, max(len(route) + 8 for route in routes[:3])) + 7) // 8)  # noqa: PLW3301 -- original capacity formula.


def frame_bytes(capacity, external_rows):
    """Reserve the arena, metadata words and argument views used by the native launch."""
    return layout(capacity, external_rows)[2] + 8 * (len(FIELDS) + 2) + 256


def layout(capacity, external_rows):
    # The two fields read by gate_to_roots stay in one narrow source envelope.
    sizes = dict(
        x=8 * 64 * 2,
        selection=48,
        weight=64 * 384 * 2,
        bias=384 * 4,
        scores=8 * 384 * 4,
        scratch=8192,
        slot_meta=16,
        routes=capacity * 8,
        external_q=external_rows * 8 * 5120,
        external_s=external_rows * 8 * 160,
        x_full=8 * 5120 * 2,
        table=8 * 48,
        count=8,
        map=capacity * 8,
        pair=capacity * 8,
        packed_q=capacity * 5120,
        packed_s=capacity * 160,
        input_q=capacity * 5120,
        input_s=capacity * 160,
    )
    offsets, cursor = {}, 0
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
    peers: object
    observations: dict
    publication: object
    to_roots: object
    dispatch: object
    relocation: object
    next_global_offset: int

    @property
    def arena_bytes(self):
        return self.metadata[0].address.base + self.metadata[0].nbytes + 256 - self.arenas[0].address.base

    def register(self, worker, program):
        return dict(
            core=program.register(worker, range(1, 31)),
            exchange=program.exchange.register(
                worker, self.publication.counts | self.to_roots.counts | self.dispatch.counts
            ),
            transfer=program.transfer.register(worker, set() if self.relocation is None else self.relocation.counts),
        )

    def launch(self, orch, handles, config, *, dependencies=()):
        ready = tuple(dependencies)
        if self.relocation is not None:
            ready = self.relocation.launch(orch, handles["transfer"], config, dependencies=ready)
        partial = _launch(self, orch, handles["core"], 38, range(80), config, ready)
        published = self.publication.launch(orch, handles["exchange"], config, dependencies=partial)
        reduced = _launch(
            self,
            orch,
            handles["core"],
            39,
            range(80),
            config,
            published,
            barriers=True,
            peers=self.peers,
            observations=self.observations,
        )
        gathered = _launch(
            self,
            orch,
            handles["core"],
            139,
            range(80),
            config,
            reduced,
            barriers=True,
            peers=self.peers,
            observations=self.observations,
        )
        selected = _launch(self, orch, handles["core"], 40, range(8), config, gathered)
        roots = self.to_roots.launch(orch, handles["exchange"], config, dependencies=selected)
        routed = _launch(self, orch, handles["core"], 41, range(120), config, roots)
        packed = _launch(self, orch, handles["core"], 42, range(120), config, routed)
        delivered = self.dispatch.launch(orch, handles["exchange"], config, dependencies=packed)
        return _launch(self, orch, handles["core"], 43, range(120), config, delivered)

    def verify(self, worker):
        result = dict(
            allreduce=_verify_routes(worker, self.peers, self.observations, 80),
            roots=self.to_roots.verify(worker),
            dispatch=self.dispatch.verify(worker),
        )
        if self.relocation is not None:
            result["resident_input"] = self.relocation.verify(worker)
        return result

    def resident_outputs(self):
        return dict(
            selection=self.fields["selection"][:8],
            slot_count=self.fields["count"],
            slot_map=self.fields["map"],
            route_pair=self.fields["pair"],
            expert_input_q=self.fields["input_q"],
            expert_input_s=self.fields["input_s"],
        )


def prepare(  # noqa: PLR0912 -- source deployment order is retained.
    worker, inputs, *, sram_offset=0, global_offset=0x100000, device_ids=(0, 1, 2, 3), resident=None, reservations=None
):
    memories = require_die(worker, device_ids)
    routes = inputs["options"]["slot_rows"]
    if len(routes) != 4 or sorted(map(tuple, routes[3])) != [(0, t) for t in range(8)]:
        raise ValueError("expected original three routed slots plus all eight shared tokens")
    cap = route_capacity(routes)
    ext_q, ext_s = inputs["external_mx"]
    offsets, sizes, total = layout(cap, len(ext_q))
    placement = balanced_expert_placement(device_ids)
    if reservations is not None:
        reservations.check_devices(device_ids)
        if sram_offset or global_offset != 0x100000:
            raise ValueError("reserved preparation owns its SRAM and GM offsets")
        sram_offset = reservations.reserve(
            "gate",
            frame_bytes(cap, len(ext_q)),
            tuple((child, core) for child, core, _ in placement),
            reason="original Gate zero-initializes the full frame and requires input relocation",
        )
        global_offset = reservations.global_offset
    arenas, metadata = [], []
    fields = {name: [] for name in FIELDS}
    for rank, (child, core, device) in enumerate(placement):
        address = memories[child].get_base_addr(coreid=core) + sram_offset
        arena = Endpoint(address, total, child, core, device)
        if resident is not None:
            for source in resident["xffn"]:
                if (source.child, source.core) == (child, core) and max(source.address.base, address.base) < min(
                    source.address.base + source.nbytes, address.base + total + 512
                ):
                    raise ValueError("resident Gate input overlaps its requested private SRAM frame")
        arenas.append(arena)
        _upload(worker, arena, bytes(total))
        record = [offsets[name] for name in FIELDS] + [cap, rank]
        meta = Endpoint(address + total, 8 * len(record), child, core, device)
        _upload(worker, meta, struct.pack("<" + "Q" * len(record), *record))
        metadata.append(meta)
        for name in FIELDS:
            fields[name].append(arena.slice(offsets[name], sizes[name]))
    fields = {name: tuple(values) for name, values in fields.items()}
    edges = []
    local = inputs.get("xffn", inputs.get("local"))
    for rank in range(80):
        if resident is None:
            _upload(worker, fields["x"][rank], encode_bf16(np.asarray(local)[:, 64 * rank : 64 * (rank + 1)]))
        else:
            edges.append(Edge(resident["xffn"][rank], fields["x"][rank]))
        _upload(
            worker, fields["weight"][rank], encode_bf16(np.asarray(inputs["weights"])[:, 64 * rank : 64 * (rank + 1)].T)
        )
    for rank in range(8):
        _upload(worker, fields["bias"][rank], np.asarray(inputs["bias"], "<f4").tobytes())
    for slot, members in enumerate(EXPERT_UP):
        for lane, rank in enumerate(members):
            _upload(
                worker,
                fields["slot_meta"][rank],
                np.asarray((slot + 1, lane, len(routes[slot]), len(ext_q)), "<u4").tobytes(),
            )
        root = members[0]
        requests = np.zeros((cap, 2), "<u4")
        requests[: len(routes[slot])] = np.asarray(routes[slot], "<u4").reshape(-1, 2)
        _upload(worker, fields["routes"][root], requests.tobytes())
        if slot < 3:
            _upload(worker, fields["external_q"][root], np.ascontiguousarray(ext_q).tobytes())
            _upload(worker, fields["external_s"][root], np.ascontiguousarray(ext_s).tobytes())
    cursor = global_offset
    relocation = None
    if edges:
        relocation = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        cursor = relocation.next_global_offset
    observations, cursor = _observations(worker, range(80), arenas, memories, 80, cursor)
    peers, publication = native.prepare_publication(
        worker,
        fields["scores"][:80],
        memories,
        consumer_devices=device_ids,
        global_offset=cursor,
        device_ids=device_ids,
    )
    cursor = publication.next_global_offset
    envelope = offsets["selection"] + 48
    sources = [arena.slice(0, envelope) for arena in arenas]
    root_spans = {}
    for root in ROOTS:
        segments = []
        for token in range(8):
            segments.append((token, offsets["selection"], offsets["table"] + 48 * token, 48))
            for src in range(80):
                segments.append(
                    (src, offsets["x"] + 128 * token, offsets["x_full"] + 2 * (5120 * token + 64 * src), 128)
                )
        root_spans[root] = segments
    # Source gather_blocks binds every ordered owner through max(src,dst)+1,
    # including zero-span members. This source has last owner 90, hence 91.
    root_members = 1 + max([*root_spans, *(span[0] for spans in root_spans.values() for span in spans)])
    receivers = [(rank, arenas[rank], arenas[rank], root_spans.get(rank, [])) for rank in range(root_members)]
    to_roots = native.prepare(
        worker,
        [dict(kind="segments", sources=sources[:root_members], receivers=receivers)],
        memories,
        device_ids=device_ids,
        global_offset=cursor,
        local_barriers=True,
    )
    cursor = to_roots.next_global_offset
    receivers = []
    for slot, members in enumerate(EXPERT_UP):
        root = members[0]
        for rank in members:
            segments = []
            if rank != root:
                for name in ("count", "map", "pair"):
                    segments.append((root, offsets[name], offsets[name], sizes[name]))
            if slot < 3:
                for source, destination in (("packed_q", "input_q"), ("packed_s", "input_s")):
                    segments.append((root, offsets[source], offsets[destination], sizes[source]))
            elif rank != root:
                segments.append((root, offsets["x_full"], offsets["x_full"], sizes["x_full"]))
            if segments:
                receivers.append((rank, arenas[rank], arenas[rank], segments))
    receiver_spans = {rank: spans for rank, _reference, _destination, spans in receivers}
    dispatch_members = 1 + max([*receiver_spans, *(span[0] for spans in receiver_spans.values() for span in spans)])
    receivers = [(rank, arenas[rank], arenas[rank], receiver_spans.get(rank, [])) for rank in range(dispatch_members)]
    dispatch = native.prepare(
        worker,
        [dict(kind="segments", sources=arenas[:dispatch_members], receivers=receivers)],
        memories,
        device_ids=device_ids,
        global_offset=cursor,
        local_barriers=True,
    )
    result = Binding(
        cap,
        tuple(device_ids),
        tuple(arenas),
        tuple(metadata),
        fields,
        peers,
        observations,
        publication,
        to_roots,
        dispatch,
        relocation,
        dispatch.next_global_offset,
    )
    if reservations is None:
        return result
    outputs = dict(result.resident_outputs(), capacity=result.capacity)
    routing = dict(
        selected=tuple(e.slice(0, 24) for e in outputs["selection"]),
        weights=tuple(e.slice(24, 24) for e in outputs["selection"]),
    )
    for slot, members in enumerate(EXPERT_UP):
        routing[f"slot{slot}_count"] = tuple(outputs["slot_count"][rank] for rank in members)
        if slot == 3:
            continue
        root = members[0]
        routing[f"slot{slot}_map"] = (outputs["slot_map"][root],)
        for row in range(result.capacity):
            pair = outputs["route_pair"][root].slice(8 * row, 8)
            routing[f"slot{slot}_index_{row}"] = (pair.slice(0, 4),)
            routing[f"slot{slot}_weight_{row}"] = (pair.slice(4, 4),)
    outputs["routing"] = routing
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
                # A reducing owner writes only its own common-allocated publication.
                # Binding the complete shared transport once per Core would repeat
                # overlapping INOUT ranges in the enclosing Chip TaskArgs.
                publication = None if peers is None else peers.publications[logical]
                transport = (
                    (metadata.address + metadata.nbytes + 128).tensor(shapes=(32,), dtype=DataType.UINT8)
                    if publication is None
                    else publication[child].tensor(
                        shapes=(binding.fields["scores"][logical].nbytes,), dtype=DataType.UINT8
                    )
                )
                for tensor, direction in (
                    (arena.tensor(), TensorArgType.INOUT),
                    (metadata.tensor(), TensorArgType.INPUT),
                    (endpoints, TensorArgType.INPUT),
                    (observation, TensorArgType.INOUT),
                    (transport, TensorArgType.INOUT),
                ):
                    args.add_tensor(tensor, direction)
                packed[index // 12] |= arena.core << (5 * (index % 12))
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
    result = dict(records=0, local=0, foreign=0)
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
                    or not count
                    or relative + count > extent
                    or foreign != int(device != consumer)
                    or address != (published if foreign else sram) + relative
                ):
                    raise AssertionError("executed collective address differs from its actual source Endpoint")
                result["records"] += 1
                result["foreign" if foreign else "local"] += 1
    return result
