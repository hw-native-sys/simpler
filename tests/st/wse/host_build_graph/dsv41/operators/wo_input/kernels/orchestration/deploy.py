# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original deployment slicing with native physical bindings and explicit communication phases."""

from dataclasses import dataclass

import numpy as np
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType

from .....common import host_binding, tensor_transfer
from .....common.deployment import require_die
from .....common.exchange import native as exchange
from .....common.exchange.native import upload
from .....common.host_binding import encode_bf16 as _bf
from .....common.host_binding import resident_dependencies
from .....common.orchestration.prepared import pending_outputs
from .....common.peer_binding import prepare_peers as bind_peers
from . import layout as L

DEVICE_IDS = (0, 1, 2, 3)


def _bytes(value, dtype=None):
    value = getattr(value, "data", value) if not isinstance(value, np.ndarray) else value
    return np.asarray(value, dtype=dtype).tobytes()


@dataclass
class Deployment:
    worker: object
    addresses: tuple
    placement: tuple
    tables: tuple
    transport: tuple
    bindings: tuple
    outputs: dict
    next_global_offset: int
    device_ids: tuple = DEVICE_IDS
    transfers: object = None
    transfer_program: object = None
    dependencies: tuple = ()
    gather: object = None
    gather_program: object = None

    def _phase(self, orch, entry, config, phase, dependencies=()):
        arguments = []
        for child in range(4):
            args = TaskArgs()
            ranks = [rank for rank, place in enumerate(self.placement[:64]) if place[0] == child]
            for rank in ranks:
                args.add_tensor(
                    tensor_transfer.Endpoint(
                        self.addresses[rank],
                        L.ARENA,
                        child,
                        self.placement[rank][1],
                        self.device_ids[child],
                    ).tensor(),
                    TensorArgType.INOUT,
                )
                args.add_tensor(self.tables[rank], TensorArgType.INPUT)
            args.add_tensor(self.transport[child], TensorArgType.INOUT)
            args.add_scalar(phase)
            args.add_scalar(child)
            for dep in dependencies:
                args.add_dep(dep)
            arguments.append(args)
        return orch.submit_next_level_group(entry, arguments, config, workers=list(range(4)))

    def output_bindings(self):
        return {
            name: [(self.addresses[rank] + offset, size) for rank, offset, size in records]
            for name, records in self.outputs.items()
        }

    def resident_outputs(self, completion):
        return {
            name: {
                "endpoints": tuple(
                    tensor_transfer.Endpoint(
                        self.addresses[rank] + offset,
                        size,
                        self.placement[rank][0],
                        self.placement[rank][1],
                        self.device_ids[self.placement[rank][0]],
                    )
                    for rank, offset, size in records
                ),
                "completion": completion,
            }
            for name, records in self.outputs.items()
        }

    def launch(self, entry, *, config=None):
        config = config or CallConfig()
        handles = self.transfer_program.register(self.worker, self.transfers.counts) if self.transfers else None
        gather_handles = self.gather_program.register(self.worker, self.gather.counts) if self.gather else None

        def orchestration(orch, _args, _config):
            previous = self.dependencies
            if self.transfers:
                previous = self.transfers.launch(orch, handles, config, dependencies=previous)
            if self.gather:
                previous = self.gather.launch(orch, gather_handles, config, dependencies=previous)
            previous = (self._phase(orch, entry, config, 27, previous),)
            previous = (self._phase(orch, entry, config, 28, previous),)

        return self.worker.submit(orchestration)


def prepare(  # noqa: PLR0912
    worker,
    inputs,
    *,
    device_ids=DEVICE_IDS,
    arena_offset=0,
    reservations=None,
    global_offset=0,
    build_dir=None,
    pto_isa_root=None,
):  # noqa: PLR0912
    dependencies = list(resident_dependencies(inputs))
    memories = require_die(worker, device_ids)
    placement = tuple(
        ((r // 8) % 4, (r // 32) * 8 + r % 8) if r < 64 else ((r - 64) % 4, 16 + (r - 64) // 4) for r in range(120)
    )
    if reservations is not None:
        reservations.check_devices(device_ids)
        if arena_offset or global_offset:
            raise ValueError("reserved preparation owns its SRAM and GM offsets")
        arena_offset = reservations.reserve(
            "wo_input",
            L.ARENA,
            placement,
            reason="native frame/peer layout retained; mandatory staging and internal gaps are not subtracted",
        )
        global_offset = reservations.global_offset
    addresses = tuple(memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement)
    edges = []

    def endpoint(rank, offset, size):
        child, core = placement[rank]
        return tensor_transfer.Endpoint(addresses[rank] + offset, size, child, core, device_ids[child])

    def put(rank, offset, value, size=None):
        if isinstance(value, tensor_transfer.Endpoint):
            if size is not None and size != value.nbytes:
                raise ValueError("source resident extent differs from declared field")
            target = endpoint(rank, offset, value.nbytes)
            if value.address.base != target.address.base or value.device_id != target.device_id:
                edges.append(tensor_transfer.Edge(value, target))
        else:
            if size is not None and len(value) != size:
                raise ValueError("encoded field extent differs from original deployment")
            upload(worker, addresses[rank] + offset, value)

    def resident(name):
        value = inputs[name]
        if isinstance(value, dict) and "endpoints" in value:
            return value["endpoints"]
        return value

    live, writes = [], []
    attention = resident("attention")
    bound_attention = (
        isinstance(attention, (tuple, list)) and attention and isinstance(attention[0], tensor_transfer.Endpoint)
    )
    if bound_attention:
        if len(attention) != 16 or any(
            not isinstance(source, tensor_transfer.Endpoint) or source.nbytes < 32768 for source in attention
        ):
            raise ValueError("WO input requires sixteen complete token/half FA roots")
        live.extend((f"attention[{rank}]", source) for rank, source in enumerate(attention))
    rotation = resident("rotation")
    bound_rotation = (
        isinstance(rotation, (tuple, list)) and rotation and isinstance(rotation[0], tensor_transfer.Endpoint)
    )
    if bound_rotation and len(rotation) != 64:
        raise ValueError("rotation requires sixty-four original head owners")
    for rank in range(120):
        writes.append((f"observations[{rank}]", endpoint(rank, L.OBS, 26880)))
    for rank in range(64):
        for name, offset, size in (
            ("heads", L.HEADS, 8192),
            ("packet", L.PACKET, 33792),
            ("prefix", L.PREFIX, 36),
            ("codes", L.CODES, 32768),
            ("scales", L.SCALES, 1024),
        ):
            writes.append((f"{name}[{rank}]", endpoint(rank, offset, size)))
        target = endpoint(rank, L.ROTATION, 2048)
        if bound_rotation:
            source = rotation[rank]
            if source.nbytes != 2048:
                raise ValueError("rotation endpoint must contain its original 2048 bytes")
            live.append((f"rotation[{rank}]", source))
            if host_binding.same_span(source, target):
                continue
        writes.append((f"rotation[{rank}]", target))
    if not bound_attention:
        for token in range(8):
            for half in range(2):
                root = (token // 2) * 30 + 3 * (token % 2) + half
                rank = next(rank for rank, place in enumerate(placement) if place == (root // 30, root % 30))
                writes.append((f"attention_root[{root}]", endpoint(rank, L.ROOT, 32768)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    for address in addresses:
        upload(worker, address + L.OBS, bytes(26880))

    roots = [(t // 2) * 30 + 3 * (t % 2) + half for t in range(8) for half in range(2)]
    source = resident("attention")
    if isinstance(source, (tuple, list)) and source and isinstance(source[0], tensor_transfer.Endpoint):
        if len(source) != 16:
            raise ValueError("WO input requires sixteen token/half FA roots")
        source_endpoints = tuple(source)
    else:
        data = np.asarray(getattr(source, "data", source) if not isinstance(source, np.ndarray) else source).reshape(
            16, 32, 512
        )
        source_endpoints = []
        for index, root in enumerate(roots):
            # The root's field is distinct from every head destination arena.
            rank = next(r for r, p in enumerate(placement) if p == (root // 30, root % 30))
            put(rank, L.ROOT, _bf(data[index]), 32768)
            source_endpoints.append(endpoint(rank, L.ROOT, 32768))
    sources = [endpoint(0, L.HEADS, 8192)] * 120
    for root, source in zip(roots, source_endpoints, strict=True):
        sources[root] = source
    receivers = []
    for head in range(120):
        segments = (
            tuple((roots[2 * t + head // 32], 1024 * (head % 32), 1024 * t, 1024) for t in range(8))
            if head < 64
            else ()
        )
        target = endpoint(head, L.HEADS, 8192)
        receivers.append((head, target, target, segments))
    gather = exchange.prepare(
        worker,
        [dict(kind="segments", sources=sources, receivers=receivers)],
        memories,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    cursor = gather.next_global_offset
    tables = [None] * 120
    bindings = []
    for group in range(8):
        child = group % 4
        binding = bind_peers(
            worker,
            [endpoint(r, L.PACKET, 33792) for r in range(group * 8, group * 8 + 8)],
            memories,
            consumer_devices=[device_ids[child]],
            global_offset=cursor,
            device_ids=device_ids,
        )
        bindings.append(binding)
        cursor = binding.next_global_offset
        for rank in range(group * 8, group * 8 + 8):
            tables[rank] = binding.endpoints[child]
    transport = tuple(bindings[child].endpoints[child] for child in range(4))
    rotation = resident("rotation")
    for rank in range(64):
        value = (
            rotation[rank]
            if isinstance(rotation, (tuple, list)) and rotation and isinstance(rotation[0], tensor_transfer.Endpoint)
            else _bytes(rotation, "<f4")
        )
        put(rank, L.ROTATION, value, 2048)
        put(rank, L.PREFIX, np.arange(9, dtype="<u4").__mul__(4224).tobytes(), 36)
    outputs = {
        "codes": [(r, L.CODES, 32768) for r in range(64)],
        "scales": [(r, L.SCALES, 1024) for r in range(64)],
    }

    result = Deployment(
        worker,
        addresses,
        placement,
        tuple(tables),
        tuple(transport),
        tuple(bindings),
        outputs,
        cursor,
        tuple(device_ids),
        dependencies=tuple(dependencies),
    )
    if edges:
        result.transfers = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        result.next_global_offset = result.transfers.next_global_offset
        result.transfer_program = tensor_transfer.build(build_dir=build_dir, pto_isa_root=pto_isa_root)
    result.gather = gather
    result.gather_program = exchange.build(build_dir=build_dir, pto_isa_root=pto_isa_root)
    if reservations is not None:
        return reservations.finish(result, pending_outputs(result.resident_outputs(None)))
    return result
