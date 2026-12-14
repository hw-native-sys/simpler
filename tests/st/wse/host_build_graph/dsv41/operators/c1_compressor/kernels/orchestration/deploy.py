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

    def output_bindings(self, batch=None):
        addresses = (
            self.addresses if batch is None or not self.options["collect"] else self.metadata["batch_storage"][batch][2]
        )
        return {
            name: [(addresses[rank] + offset, nbytes) for rank, offset, nbytes in views]
            for name, views in self.outputs.items()
        }

    def resident_outputs(self, completion):
        owners = tuple(range(8))
        row_records = []
        for row in owners:
            child, core = self.placement[row]
            row_records.append(
                dict(
                    owner=row,
                    row=row,
                    ready_after_task=completion,
                    endpoint=tensor_transfer.Endpoint(
                        self.addresses[row] + L.PARTIAL + row * 2048, 2048, child, core, self.device_ids[child]
                    ),
                )
            )
        result = dict(
            compressor_k=dict(
                worker=self.worker,
                memory="sram",
                device_ids=self.device_ids,
                owners=owners,
                shape=(8, 512),
                dtype="fp32",
                addresses={o: self.addresses[o] + L.PARTIAL for o in owners},
                endpoints={
                    o: tensor_transfer.Endpoint(
                        self.addresses[o] + L.PARTIAL, 16384, *self.placement[o], self.device_ids[self.placement[o][0]]
                    )
                    for o in owners
                },
                nbytes=16384,
                row_records=row_records,
                completion=completion,
            )
        )
        if self.options["main"]:
            result["k_source"] = dict(
                rows=8,
                cols=512,
                dtype="bf16",
                completion=completion,
                row_records=[
                    dict(
                        owner=o,
                        row=o,
                        ready_after_task=completion,
                        endpoint=tensor_transfer.Endpoint(
                            self.addresses[o] + L.NORMALIZED,
                            1024,
                            *self.placement[o],
                            self.device_ids[self.placement[o][0]],
                        ),
                    )
                    for o in owners
                ],
            )
        return result

    def _resident(self, memories, *, build_dir, pto_isa_root):
        cursor = (
            max(
                (storage[4].next_global_offset for storage in self.metadata.get("batch_storage", ())),
                default=self.binding.next_global_offset,
            )
            + 64
        )
        for batch, binding in enumerate(self.metadata["batch_bindings"]):
            edges = []
            addresses = self.metadata["batch_storage"][batch][2] if self.options["collect"] else self.addresses
            offset = L.X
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

    def launch_batch(self, entry, batch=0, *, config=None, consumers=()):
        # The completed consumer invocation acknowledges reuse of the arena.
        if self.metadata.get("completion") is not None:
            self.metadata["completion"].wait()
        for consumer in consumers:
            consumer.wait()
        if self.options["collect"]:
            self.placement, self.ranks, self.addresses, self.transport, self.binding, self.auxiliary = self.metadata[
                "batch_storage"
            ][batch]
        binding = self.metadata["batch_bindings"][batch]
        if binding["completion"] is not None:
            binding["completion"].wait()
        self.transfers = binding["transfer"]
        x, q = binding["source"], binding["query"]
        if not binding["shards"]:
            _bind_hidden(self.images, L.X, x)
        for rank, image in enumerate(self.images):
            if q is not None:
                packed = np.zeros((2, 8, 17), "u1")
                shards = q[:, rank::80].transpose(1, 0, 2)
                packed[: len(shards)] = shards
                image[L.Q_SOURCE : L.Q_SOURCE + 272] = packed.tobytes()
            _upload(self.worker, self.addresses[rank], bytes(image))
        config = config or CallConfig()
        handles = self.transfer_program.register(self.worker, self.transfers.counts) if self.transfers else None
        self.metadata["transfer_registrations"] = () if handles is None else tuple(handles.values())

        def orchestration(orch, _args, _config):
            previous = self.transfers.launch(orch, handles, config) if self.transfers else ()
            opts = (self.options["collect"], self.options["main"], self.options["start"])
            for phase in range(4 if self.options["collect"] else 3):
                previous = (self._phase(orch, entry, config, phase, opts, previous),)

        completion = self.worker.submit(orchestration)
        self.metadata["completion"] = completion
        return completion

    def launch(self, entry, *, config=None):
        completion = None
        for batch in range(len(self.options["batches"])):
            completion = self.launch_batch(entry, batch, config=config)
        return completion


def _pack_weight(values):
    return encode_bf16(np.asarray(values).T)


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    global_offset=8 * 1024 * 1024,
    arena_offset=16 * 1024 * 1024,
    build_dir=None,
    pto_isa_root=None,
):
    collect = "batches" in inputs
    members = list(inputs.get("members", range(80)))
    main = inputs.get("main_cache")
    if main is not None and (collect or "following" in inputs):
        raise ValueError("main-cache requires explicit batch start/rotation")
    batches = inputs["batches"] if collect else [(inputs["norm"] if "norm" in inputs else inputs["x"], None)]
    if not collect and "following" in inputs:
        batches.append((inputs["following"], None))
    batch_bindings = tuple(_batch_binding(source, query) for source, query in batches)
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
    if not batch_bindings:
        raise ValueError("C1 requires at least one batch")
    arena_offsets = (
        tuple(arena_offset + batch * L.ARENA for batch in range(len(batches))) if collect else (arena_offset,)
    )
    images = [bytearray(L.ARENA) for _ in range(80)]
    _bind_hidden(images, L.W, inputs["wk"], weight=True)
    if "gamma" in inputs:
        for image in images:
            image[L.GAMMA : L.GAMMA + 2048] = np.asarray(inputs["gamma"], "<f4").tobytes()
    if main is not None:
        pool = main["pool"]
        if pool.get("memory") != "global" or pool.get("worker") is not worker:
            raise ValueError("main pool must be this Worker's native external GM")

        cache_slots(main["table"], pool["shape"][0], inputs["start"], 8)
        pages = np.asarray(main["table"], "<u4").ravel()
        if pages.nbytes > L.MAIN - L.PAGES:
            raise ValueError("main page table exceeds arena")
        for rank, image in enumerate(images):
            image[L.PAGES : L.PAGES + pages.nbytes] = pages.tobytes()
            image[L.ROTATION : L.ROTATION + 2048] = np.asarray(inputs["rotation"], "<f4").reshape(8, 64).tobytes()
            image[L.MAIN : L.MAIN + 16] = np.asarray(
                [
                    pool["addresses"][next(owner for owner in pool["owners"] if owner % 4 == members[rank] % 4)].base,
                    pool["shape"][0],
                ],
                "<u8",
            ).tobytes()
    memories, placement, ranks, addresses, transport, binding = _native(
        worker,
        images,
        members,
        tuple(device_ids),
        global_offset,
        arena_offset,
        batches=batch_bindings,
        arena_offsets=arena_offsets,
    )
    outputs = (
        {
            "latent": [(r, L.PARTIAL + r * 2048, 2048) for r in range(8)],
            "latent_out": [(r, L.LATENT, 8192) for r in range(80)],
            "q_gather": [(r, L.Q_GATHER, 17408) for r in range(80)],
        }
        if collect
        else {"compressor_k": [(r, L.PARTIAL, 16384) for r in range(8)]}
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
        outputs,
        dict(batches=batches, collect=collect, main=main is not None, start=inputs.get("start", 0)),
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
    if collect:
        plans = [(placement, ranks, addresses, transport, binding, result.auxiliary)]
        cursor = binding.next_global_offset + 64
        for batch in range(1, len(batches)):
            _, batch_placement, batch_ranks, batch_addresses, batch_transport, batch_binding = _native(
                worker,
                images,
                members,
                tuple(device_ids),
                cursor,
                arena_offsets[batch],
                batches=batch_bindings,
                arena_offsets=arena_offsets,
            )
            auxiliary = tuple(
                (m.get_base_addr(memory="global") + batch_binding.next_global_offset).tensor(
                    shapes=(64,), dtype=DataType.UINT8
                )
                for m in memories
            )
            plans.append((batch_placement, batch_ranks, batch_addresses, batch_transport, batch_binding, auxiliary))
            cursor = batch_binding.next_global_offset + 64
        result.metadata["batch_storage"] = tuple(plans)
    result.metadata["batch_bindings"] = batch_bindings
    result._resident(memories, build_dir=build_dir, pto_isa_root=pto_isa_root)
    return result
