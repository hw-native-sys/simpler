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
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from .....common import host_binding, peer_binding, tensor_transfer
from .....common.c1_cache import cache_slots
from .....common.deployment import require_die
from .....common.host_binding import encode_bf16, resident_dependencies
from . import layout as L


def _upload(worker, address, payload):
    buffer = worker.create_buffer(len(payload))
    try:
        buffer.shm.buf[:] = payload
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def _packed(values, width, per_word, words):
    result = [0] * words
    for i, value in enumerate(values):
        result[i // per_word] |= int(value) << (width * (i % per_word))
    return result


def _bind_hidden(images, offset, values, *, weight=False):
    for rank, image in enumerate(images):
        shard = np.asarray(values)[:, rank * 64 : (rank + 1) * 64]
        payload = encode_bf16(shard.T if weight else shard)
        image[offset : offset + len(payload)] = payload


def _batch_binding(source, query=None):
    shards = ()
    completion = None
    if isinstance(source, dict):
        if tuple(source.get("shape", ())) != (8, 5120) or source.get("dtype") != "bf16":
            raise ValueError("requires native BF16 [8,5120] source")
        completion = source.get("completion")
        if completion is None or not callable(getattr(completion, "wait", None)):
            raise ValueError("resident activation requires its producer completion")
        shards = tuple(source.get("shards", ()))
        if len(shards) != 80:
            raise ValueError("requires eighty K64 shards")
        for rank, shard in enumerate(shards):
            endpoint = shard.get("endpoint")
            stride = shard.get("row_stride_bytes", 128)
            if (
                not isinstance(endpoint, tensor_transfer.Endpoint)
                or shard.get("column") != rank * 64
                or type(stride) is not int
                or stride < 128
                or 7 * stride + 128 > endpoint.nbytes
            ):
                raise ValueError("invalid resident K64 shard")
    elif np.asarray(source).shape != (8, 5120):
        raise ValueError("activation requires [8,5120]")
    return dict(source=source, query=query, shards=shards, completion=completion, transfer=None)


def _preflight_resident(worker, batches, memories, placement, devices, arena_offsets):
    live = []
    for batch, binding in enumerate(batches):
        if binding["shards"] and binding["source"].get("worker", worker) is not worker:
            raise ValueError("resident activation belongs to a different Worker")
        live.extend((f"batch_{batch}.hidden_{rank}", shard["endpoint"]) for rank, shard in enumerate(binding["shards"]))
    writes = [
        (
            f"arena_{batch}.owner_{rank}",
            tensor_transfer.Endpoint(
                memories[child].get_base_addr(coreid=core) + offset, L.ARENA, child, core, devices[child]
            ),
        )
        for rank, (child, core) in enumerate(placement)
        for batch, offset in enumerate(arena_offsets)
    ]
    host_binding.validate(memories, devices, live=live, writes=writes)


def _native(worker, images, members, devices, global_offset, arena_offset, *, batches, arena_offsets):
    memories = require_die(worker, devices)
    if len(members) != 80 or len(set(members)) != 80 or any(type(o) is not int or not 0 <= o < 120 for o in members):
        raise ValueError("requires eighty distinct source logical owners")
    placement = [(owner % 4, owner // 4) for owner in members]
    ranks = [[r for r, p in enumerate(placement) if p[0] == child] for child in range(4)]
    if any(len(r) != 20 for r in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    _preflight_resident(worker, batches, memories, placement, devices, arena_offsets)
    addresses = [memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement]
    sources = [
        tensor_transfer.Endpoint(address, L.ARENA, child, core, devices[child])
        for address, (child, core) in zip(addresses, placement, strict=True)
    ]
    observations = {rank: source.slice(L.OBS, 4 * 80 * 56) for rank, source in enumerate(sources)}
    binding = peer_binding.prepare_peers(
        worker,
        sources,
        memories,
        consumer_devices=devices,
        global_offset=global_offset,
        device_ids=devices,
        observations=observations,
    )
    for address, image in zip(addresses, images, strict=True):
        _upload(worker, address, bytes(image))
    transport = binding.transport
    return memories, placement, ranks, addresses, transport, binding


@dataclass
class Deployment:
    worker: object
    images: list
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
    auxiliary: tuple = ()
    metadata: dict = field(default_factory=dict)

    def _phase(self, orch, entry, config, phase, options, dependencies):
        bindings = []
        for child, ranks in enumerate(self.ranks):
            args = TaskArgs()
            for rank in ranks:
                args.add_tensor(
                    self.addresses[rank].tensor(shapes=(L.ARENA,), dtype=DataType.UINT8), TensorArgType.INOUT
                )
            args.add_tensor(self.binding.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.transport[child], TensorArgType.INOUT)
            args.add_tensor(self.auxiliary[child], TensorArgType.INOUT)
            for value in (child, phase, *options):
                args.add_scalar(int(value))
            for value in _packed([self.placement[r][1] for r in ranks], 5, 12, 2) + _packed(ranks, 7, 9, 3):
                args.add_scalar(value)
            for dep in dependencies:
                args.add_dep(dep)
            bindings.append(args)
        return orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

    def output_bindings(self):
        return {
            name: [(self.addresses[rank] + offset, nbytes) for rank, offset, nbytes in views]
            for name, views in self.outputs.items()
        }

    def resident_outputs(self, completion):
        owners = tuple(range(8))
        addresses = {owner: self.addresses[owner] + L.LATENT for owner in owners}
        endpoints = {
            owner: tensor_transfer.Endpoint(
                addresses[owner], 1024, *self.placement[owner], self.device_ids[self.placement[owner][0]]
            )
            for owner in owners
        }
        latent = dict(
            worker=self.worker,
            memory="sram",
            device_ids=self.device_ids,
            owners=owners,
            shape=(4, 64),
            dtype="bf16",
            addresses=addresses,
            endpoints=endpoints,
            nbytes=1024,
            backing_bytes=1024,
            completion=completion,
        )
        return dict(
            latent_k64=latent,
            c2_state=dict(
                worker=self.worker,
                memory="sram",
                device_ids=self.device_ids,
                owners=owners,
                shape=(2, 64),
                dtype="fp32",
                addresses={o: self.addresses[o] + L.STATE for o in owners},
                endpoints={
                    o: tensor_transfer.Endpoint(
                        self.addresses[o] + L.STATE, 512, *self.placement[o], self.device_ids[self.placement[o][0]]
                    )
                    for o in owners
                },
                nbytes=512,
                completion=completion,
            ),
        )

    def _resident(self, memories, *, build_dir, pto_isa_root):
        cursor = self.binding.next_global_offset + 64
        for batch, binding in enumerate(self.metadata["batch_bindings"]):
            edges = []
            addresses = self.addresses
            offset = L.X if batch == 0 else L.FOLLOWING
            for rank, shard in enumerate(binding["shards"]):
                endpoint = shard["endpoint"]
                stride = shard.get("row_stride_bytes", 128)
                child, core = self.placement[rank]
                target = tensor_transfer.Endpoint(addresses[rank] + offset, 1024, child, core, self.device_ids[child])
                for row in range(8):
                    edges.append(tensor_transfer.Edge(endpoint.slice(row * stride, 128), target.slice(row * 128, 128)))
            if edges:
                binding["transfer"] = tensor_transfer.prepare(
                    self.worker, edges, memories, global_offset=cursor, device_ids=self.device_ids
                )
                cursor = binding["transfer"].next_global_offset
        plans = tuple(binding["transfer"] for binding in self.metadata["batch_bindings"])
        self.metadata["batch_transfers"] = plans
        self.metadata["next_global_offset"] = cursor
        self.transfers = next((plan for plan in plans if plan is not None), None)
        if self.transfers is not None:
            self.transfer_program = tensor_transfer.build(build_dir=build_dir, pto_isa_root=pto_isa_root)

    def launch(self, entry, *, config=None, consumers=()):
        if self.metadata.get("completion") is not None:
            self.metadata["completion"].wait()
        for consumer in consumers:
            consumer.wait()
        for binding in self.metadata["batch_bindings"]:
            if binding["completion"] is not None:
                binding["completion"].wait()
        config = config or CallConfig()
        counts = set().union(*(plan.counts for plan in self.metadata["batch_transfers"] if plan is not None))
        handles = self.transfer_program.register(self.worker, counts) if counts else None
        self.metadata["transfer_registrations"] = () if handles is None else tuple(handles.values())

        def orchestration(orch, _args, _config):
            previous = ()
            for batch, binding in enumerate(self.metadata["batch_bindings"]):
                transfer = binding["transfer"]
                if transfer is not None:
                    previous = transfer.launch(orch, handles, config, dependencies=previous)
                opts = (self.options["start"], self.options["main"], batch, batch + 1 == self.options["batches"])
                for phase in range(4):
                    previous = (self._phase(orch, entry, config, phase, opts, previous),)

        completion = self.worker.submit(orchestration)
        self.metadata["completion"] = completion
        return completion


def _encode_weight(values):
    return encode_bf16(np.asarray(values).T)


def _bind_main_writeback(images, inputs, batches, members):
    cache = inputs["main_cache"]
    pool = cache["pool"]
    if pool.get("memory") != "global":
        raise ValueError("C2 main pool must bind native external GM")
    start = inputs["start"]
    rows = 4 * len(batches)
    if type(start) is not int or not 0 <= start <= 131072 - 2 * rows:
        raise ValueError("invalid C2 cache range")

    cache_slots(cache["table"], pool["shape"][0], start // 2, rows)
    rotation = np.asarray(inputs["main_rotation"], "<f4")
    if rotation.shape != (rows, 32, 2):
        raise ValueError("main_rotation shape")
    pages = np.asarray(cache["table"], "<u4").ravel()
    if pages.nbytes > L.MAIN - L.PAGES:
        raise ValueError("main page table exceeds arena")
    for rank, image in enumerate(images):
        image[L.PAGES : L.PAGES + pages.nbytes] = pages.tobytes()
        image[L.ROTATION : L.ROTATION + rotation.nbytes] = rotation.tobytes()
        image[L.MAIN : L.MAIN + 16] = np.asarray(
            [
                pool["addresses"][next(owner for owner in pool["owners"] if owner % 4 == members[rank] % 4)].base,
                pool["shape"][0],
            ],
            "<u8",
        ).tobytes()


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    members=None,
    global_offset=8 * 1024 * 1024,
    arena_offset=16 * 1024 * 1024,
    build_dir=None,
    pto_isa_root=None,
):
    """Bind the source scope's ordered physical members while retaining logical K64 ranks."""
    members = list(range(80)) if members is None else list(members)
    sources = [inputs["norm"] if "norm" in inputs else inputs["x"]]
    if "following" in inputs:
        sources.append(inputs["following"])
    batch_bindings = tuple(_batch_binding(source) for source in sources)
    resident_dependencies(
        {
            f"batch_{batch}": dict(
                endpoints=tuple(shard["endpoint"] for shard in binding["shards"]),
                completion=binding["completion"],
            )
            for batch, binding in enumerate(batch_bindings)
            if binding["shards"]
        }
    )
    images = [bytearray(L.ARENA) for _ in range(80)]
    for batch, binding in enumerate(batch_bindings):
        if not binding["shards"]:
            _bind_hidden(images, L.X if batch == 0 else L.FOLLOWING, binding["source"])
    _bind_hidden(images, L.WK, inputs["wk"], weight=True)
    _bind_hidden(images, L.WG, inputs["wg"], weight=True)
    for image in images:
        image[L.GAMMA : L.GAMMA + 2048] = np.asarray(inputs["gamma"], "<f4").tobytes()
    if inputs["start"] & 1:
        images[0][L.CARRY : L.CARRY + 4096] = np.asarray(inputs["state"], "<f4").tobytes()
    if "main_cache" in inputs:
        _bind_main_writeback(images, inputs, batch_bindings, members)
    memories, placement, ranks, addresses, transport, binding = _native(
        worker,
        images,
        members,
        tuple(device_ids),
        global_offset,
        arena_offset,
        batches=batch_bindings,
        arena_offsets=(arena_offset,),
    )
    result = Deployment(
        worker,
        images,
        tuple(device_ids),
        placement,
        ranks,
        addresses,
        transport,
        binding,
        {"c2_state": [(r, L.STATE, 512) for r in range(8)], "latent_k64": [(r, L.LATENT, 512) for r in range(8)]},
        dict(
            batches=len(batch_bindings),
            start=inputs["start"],
            main="main_cache" in inputs,
        ),
    )
    cache = inputs.get("main_cache")
    if cache is None:
        result.auxiliary = tuple(
            (m.get_base_addr(memory="global") + binding.next_global_offset).tensor(shapes=(64,), dtype=DataType.UINT8)
            for m in memories
        )
    else:
        pool = cache["pool"]
        if pool.get("worker") is not worker:
            raise ValueError("main pool belongs to a different Worker")
        result.auxiliary = tuple(pool["home_tensors"][child] for child in range(4))
    result.metadata["batch_bindings"] = batch_bindings
    result._resident(memories, build_dir=build_dir, pto_isa_root=pto_isa_root)
    return result
