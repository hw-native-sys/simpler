# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native source allocations, bindings and explicit completion dependencies."""

from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import CallConfig, DataType, TaskArgs, TaskHandle, TensorArgType

from .....common import host_binding, peer_binding, tensor_transfer
from .....common.deployment import pack_core_list, place_blocks, require_die
from .....common.exchange import native as exchange
from . import layout as L
from .upstream_input import transfers, validate_source


def _upload(worker, address, payload):
    buffer = worker.create_buffer(len(payload))
    try:
        buffer.host_view()[:] = payload
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def _packed(values, width, per_word, words):
    result = [0] * words
    for i, value in enumerate(values):
        result[i // per_word] |= int(value) << (width * (i % per_word))
    return result


def _native(worker, images, members, devices, global_offset, arena_offset, *, core_rows, input_offset, live=()):
    memories = require_die(worker, devices)
    if len(members) != 80 or len(set(members)) != 80 or any(type(o) is not int or not 0 <= o < 120 for o in members):
        raise ValueError("requires eighty distinct source logical owners")
    placement = list(place_blocks(((owner % 4, owner // 4) for owner in members), core_rows))
    ranks = [[r for r, p in enumerate(placement) if p[0] == child] for child in range(4)]
    if any(len(r) != 20 for r in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    addresses = [memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement]
    sources = [
        tensor_transfer.Endpoint(address, L.ARENA, child, core, devices[child])
        for address, (child, core) in zip(addresses, placement, strict=True)
    ]
    host_binding.validate(
        memories,
        devices,
        live=live,
        writes=[(f"weights_arena[{rank}]", source) for rank, source in enumerate(sources)],
    )
    binding = peer_binding.prepare_peers(
        worker,
        sources,
        memories,
        consumer_devices=devices,
        global_offset=global_offset,
        device_ids=devices,
    )
    for address, image in zip(addresses, images, strict=True):
        _upload(worker, address + input_offset, bytes(image))
    transport = binding.transport
    return memories, placement, ranks, addresses, transport, binding


@dataclass
class Deployment:
    worker: object
    device_ids: tuple
    placement: list
    ranks: list
    addresses: list
    transport: list
    binding: object
    outputs: dict
    options: dict
    transfers: object = None
    transfer_program: object = None
    metadata: dict = field(default_factory=dict)
    input_dependencies: tuple = ()
    deferred_input: bool = False

    def _phase(self, orch, entry, config, phase, options, dependencies):
        bindings = []
        for child, ranks in enumerate(self.ranks):
            args = TaskArgs()
            for rank in ranks:
                args.add_tensor(
                    self.addresses[rank].tensor(shapes=(L.ARENA,), dtype=DataType.UINT8),
                    TensorArgType.INOUT,
                )
            args.add_tensor(self.binding.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.transport[child], TensorArgType.INOUT)
            for value in (self.options["kernel_id"], phase, *options):
                args.add_scalar(int(value))
            for value in pack_core_list(self.placement[r][1] for r in ranks) + _packed(ranks, 7, 9, 3):
                args.add_scalar(value)
            for dep in dependencies:
                args.add_dep(dep)
            bindings.append(args)
        return orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

    @property
    def weight(self):
        rank = self.options["owner"]
        child, core = self.placement[rank]
        return tensor_transfer.Endpoint(self.addresses[rank] + L.RESULT, 512, child, core, self.device_ids[child])

    @property
    def next_global_offset(self):
        return (self.transfers or self.binding).next_global_offset

    def output_bindings(self):
        return {
            name: [(self.addresses[rank] + offset, nbytes) for rank, offset, nbytes in views]
            for name, views in self.outputs.items()
        }

    def _resident(self, source, members, memories, count, kernel_id, *, build_dir, pto_isa_root):
        self.input_dependencies = source["dependencies"]
        self.deferred_input = source.get("producer_stage") is not None
        regions, spans = transfers(source, members, memories, count)
        receivers = []
        occupied = set(self.placement)
        free = iter((child, core) for core in range(30) for child in range(4) if (child, core) not in occupied)
        for owner in range(count):
            if owner in members:
                rank = members.index(owner)
                child, core = self.placement[rank]
                address = self.addresses[rank] + L.XP
            else:
                child, core = next(free)
                address = memories[child].get_base_addr(coreid=core)
            dst = tensor_transfer.Endpoint(address, 1024, child, core, self.device_ids[child])
            receivers.append((owner, dst, dst, spans[owner]))
        self.transfers = exchange.prepare_regions(
            self.worker,
            regions,
            receivers,
            memories,
            members=count,
            global_offset=self.binding.next_global_offset,
            device_ids=self.device_ids,
            kernel_id=kernel_id,
        )
        self.transfer_program = exchange.build(build_dir=build_dir, pto_isa_root=pto_isa_root)

    def register_transport(self):
        """Register static common transport before entering an orchestration callback."""
        if self.transfers is None:
            return None
        return self.transfer_program.register(self.worker, self.transfers.counts, kernel_id=self.transfers.kernel_id)

    def launch_into(
        self, orch, entry, config=None, *, dependencies=(), producer_dependencies=(), transfer_handles=None
    ):
        """Append original transport and three phases to the caller's native task stream."""
        config = config or CallConfig()
        dependencies = tuple(dependencies)
        producer_dependencies = tuple(producer_dependencies)
        if any(not isinstance(handle, TaskHandle) for handle in (*dependencies, *producer_dependencies)):
            raise TypeError("weights dependencies must be actual native TaskHandles")
        if self.deferred_input and not producer_dependencies:
            raise ValueError("weights producer stage requires explicit producer TaskHandles")
        previous = (*producer_dependencies, *dependencies, *self.input_dependencies)
        if self.transfers is not None:
            if transfer_handles is None:
                raise ValueError("weights resident input requires pre-registered common transport handles")
            previous = self.transfers.launch(orch, transfer_handles, config, dependencies=previous)
        for phase in range(3):
            previous = (
                self._phase(orch, entry, config, phase, (self.options["mode"], self.options["owner"]), previous),
            )
        return previous

    def launch(self, entry, *, config=None):
        config = config or CallConfig()
        handles = self.register_transport()
        return self.worker.submit(
            lambda orch, _args, _config: self.launch_into(orch, entry, config, transfer_handles=handles)
        )


OWNER = 37


def pack_projection_input(data):
    x = np.asarray(data["x"], dtype="<u2")
    w = np.asarray(data["w"], dtype="<u2")
    if x.shape != (8, 64) or w.shape != (64, 32):
        raise ValueError("expected BF16 X[8,64] and W[64,32]")
    packed = np.zeros((64, 64), "<u2")
    packed[:8] = x
    return dict(xp=packed, wt=w.T.copy())


def mapping(config):
    members = list(config.get("weight_members", range(80)))
    owner = config.get("weight_owner", OWNER)
    if len(members) != 80 or len(set(members)) != 80 or owner not in members:
        raise ValueError("invalid weights membership/owner")
    return members, owner


def prepare(  # noqa: PLR0912
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    global_offset=8 * 1024 * 1024,
    arena_offset=16 * 1024 * 1024,
    build_dir=None,
    pto_isa_root=None,
):
    members, owner = mapping(inputs)
    count = inputs.get("resident_cores", 120)
    if type(count) is not int or not 80 <= count <= 120 or max(members) >= count:
        raise ValueError("weights membership exceeds the resident scope")
    pipeline = inputs["mode"] == "projection_pipeline"
    if inputs["mode"] not in ("projection_pipeline", "sum_fixture"):
        raise ValueError("unknown weights mode")
    fixtures = inputs["fixtures"]
    if len(fixtures) != 80:
        raise ValueError("one logical input per member required")
    start, end = (L.XP, L.PARTIAL) if pipeline else (L.PARTIAL, L.RESULT)
    images = [bytearray(end - start) for _ in range(80)]
    for image, data in zip(images, fixtures, strict=True):
        if pipeline:
            if np.shape(data["w"]) != (64, 32):
                raise ValueError("expected BF16 W[64,32]")
            packed = (
                pack_projection_input(data)
                if inputs.get("input_source") is None
                else dict(
                    xp=np.zeros((64, 64), "<u2"),
                    wt=np.asarray(data["w"], "<u2").T.copy(),
                )
            )
            image[L.XP : L.XP + 8192] = packed["xp"].tobytes()
            image[L.WT : L.WT + 4096] = packed["wt"].tobytes()
        else:
            image[:] = np.ascontiguousarray(data, dtype="<f4").reshape(8, 32).tobytes()
    live = []
    if inputs.get("input_source") is not None:
        if not pipeline:
            raise ValueError("bound X requires projection_pipeline")
        source = validate_source(worker, inputs["input_source"])
        live = [(f"norm[{rank}]", shard["endpoint"]) for rank, shard in enumerate(source["shards"])]
    core_rows = placement
    memories, placement, ranks, addresses, transport, binding = _native(
        worker,
        images,
        members,
        tuple(device_ids),
        global_offset,
        arena_offset,
        live=live,
        core_rows=core_rows,
        input_offset=start,
    )
    result = Deployment(
        worker,
        tuple(device_ids),
        placement,
        ranks,
        addresses,
        transport,
        binding,
        {"weights": [(members.index(owner), L.RESULT, 512)]},
        dict(mode=pipeline, owner=members.index(owner), kernel_id=inputs.get("kernel_id", 0)),
    )
    if inputs.get("input_source") is not None:
        result._resident(
            source,
            members,
            memories,
            count,
            inputs.get("gather_kernel_id", 1),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        )
    return result
