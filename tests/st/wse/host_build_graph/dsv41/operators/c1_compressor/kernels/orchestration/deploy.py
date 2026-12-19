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
from typing import NamedTuple

import numpy as np
from simpler.task_interface import CallConfig, DataType

from .....common import host_binding, peer_binding, tensor_transfer
from .....common.c1_cache import cache_slots
from .....common.deployment import place_blocks, require_die
from .....common.exchange import native as exchange
from .....common.host_binding import encode_bf16, resident_dependencies
from .....common.operator_tasks import Pipeline
from . import layout as L


def _upload(worker, address, payload):
    buffer = worker.create_buffer(len(payload))
    try:
        buffer.host_view()[:] = payload
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def _batch_binding(source, query=None):
    shards = ()
    completion = None
    if isinstance(source, dict):
        if tuple(source.get("shape", ())) != (8, 5120) or source.get("dtype") != "bf16":
            raise ValueError("requires native BF16 [8,5120] source")
        completion = source.get("completion")
        if completion is None:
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


def _layout(members, placement):
    if len(members) != 80 or len(set(members)) != 80 or any(type(o) is not int or not 0 <= o < 120 for o in members):
        raise ValueError("requires eighty distinct source logical owners")
    placement = place_blocks(((owner % 4, owner // 4) for owner in members), placement)
    ranks = tuple(tuple(r for r, p in enumerate(placement) if p[0] == child) for child in range(4))
    if any(len(r) != 20 for r in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    return placement, ranks


def _native(worker, images, memories, placement, devices, global_offset, arena_offset):
    addresses = [memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement]
    sources = [
        tensor_transfer.Endpoint(address, L.ARENA, child, core, devices[child])
        for address, (child, core) in zip(addresses, placement, strict=True)
    ]
    binding = peer_binding.prepare_peers(
        worker,
        sources,
        memories,
        consumer_devices=devices,
        global_offset=global_offset,
        device_ids=devices,
    )
    if images is not None:
        for address, image in zip(addresses, images, strict=True):
            for offset, payload in image.items():
                if offset + len(payload) > L.ARENA:
                    raise ValueError("compressor input exceeds the private data region")
                _upload(worker, address + offset, payload)
    transport = binding.transport
    return addresses, transport, binding


class _BatchStorage(NamedTuple):
    addresses: list
    transport: list
    binding: object
    auxiliary: tuple


@dataclass
class Deployment:
    worker: object
    device_ids: tuple
    placement: tuple
    ranks: tuple
    addresses: list
    transport: list
    binding: object
    outputs: dict
    options: dict
    transfers: object = None
    auxiliary: tuple = ()
    metadata: dict = field(default_factory=dict)

    def _register_batch(self, worker, program, batch):
        plan, kernels = self.native_tasks(program, batch)
        return plan.register(self, worker, kernels)

    def native_tasks(self, program, batch):
        plan = Pipeline(self.device_ids, program)
        transfer = self.metadata["batch_transfers"][batch]
        if transfer is not None:
            plan.gather(transfer)
        storage = self.metadata.get("batch_storage")
        placement, ranks = self.placement, self.ranks
        if storage:
            _, transport, peers, auxiliary = storage[batch]
            bases = storage[0].addresses
        else:
            bases = self.addresses
            transport, peers, auxiliary = self.transport, self.binding, self.auxiliary
        plan.retain.append(peers)
        # Collected batches share W and gamma at the start of the first arena.
        extent = L.ARENA * (len(storage) if storage else 1)
        opts = (self.options["collect"], self.options["main"], self.options["start"], batch if storage else 0)
        for phase in range(4 if storage else 3):
            if phase:
                plan.fence()
            for child, chip in enumerate(plan.chips):
                blocks = []
                for rank in ranks[child]:
                    arena = bases[rank].tensor(shapes=(extent,), dtype=DataType.UINT8)
                    tensors = (arena, peers.endpoints[child], transport[child], auxiliary[child])
                    blocks.append((placement[rank][1], tensors, (rank, self.device_ids[child], phase, *opts)))
                chip.add(0, blocks, writes=(0, 2, 3), groups=4)
        return plan, {0: program.core}

    def register(self, worker, program):
        submissions = []
        try:
            for batch in range(len(self.options["batches"])):
                submissions.append(self._register_batch(worker, program, batch))
        except BaseException:
            for entry in reversed(submissions):
                worker.unregister(entry.handle)
            raise
        return tuple(submissions)

    def output_bindings(self, batch=None):
        addresses = (
            self.addresses
            if batch is None or not self.options["collect"]
            else self.metadata["batch_storage"][batch].addresses
        )
        return {
            name: [(addresses[rank] + offset, nbytes) for rank, offset, nbytes in views]
            for name, views in self.outputs.items()
        }

    def resident_outputs(self, completion):
        owners = self.options["owners"]
        result = {}
        if self.options["main"]:
            result["k_source"] = dict(
                rows=8,
                cols=512,
                dtype="bf16",
                completion=completion,
                row_records=[
                    dict(
                        owner=owners[o],
                        row=o,
                        ready_after_task=completion,
                        endpoint=tensor_transfer.Endpoint(
                            self.addresses[o] + L.NORMALIZED,
                            1024,
                            *self.placement[o],
                            self.device_ids[self.placement[o][0]],
                        ),
                    )
                    for o in range(8)
                ],
            )
        return result

    def _resident(self, memories):
        cursor = (
            max(
                (storage.binding.next_global_offset for storage in self.metadata.get("batch_storage", ())),
                default=self.binding.next_global_offset,
            )
            + 64
        )
        for batch, binding in enumerate(self.metadata["batch_bindings"]):
            if not binding["shards"]:
                continue
            addresses = self.metadata["batch_storage"][batch].addresses if self.options["collect"] else self.addresses
            offset = L.X
            targets = [
                tensor_transfer.Endpoint(address + offset, 1024, child, core, self.device_ids[child])
                for address, (child, core) in zip(addresses, self.placement, strict=True)
            ]
            binding["transfer"] = exchange.prepare_strided_rows(
                self.worker,
                [(shard["endpoint"], shard.get("row_stride_bytes", 128)) for shard in binding["shards"]],
                targets,
                memories,
                rows=8,
                width=128,
                global_offset=cursor,
                device_ids=self.device_ids,
            )
            cursor = binding["transfer"].next_global_offset
        plans = tuple(binding["transfer"] for binding in self.metadata["batch_bindings"])
        self.metadata["batch_transfers"] = plans
        self.metadata["next_global_offset"] = cursor
        self.transfers = next((plan for plan in plans if plan is not None), None)

    def launch_into(self, orch, submission, config, dependencies=()):
        binding = self.metadata["batch_bindings"][0]
        if not binding["shards"] or len(submission) != 1 or self.options["collect"]:
            raise ValueError("in-run compression requires one resident batch")
        return self._submit_batch(orch, submission, config, 0, dependencies)

    def _submit_batch(self, orch, submission, config, batch, dependencies=()):
        binding = self.metadata["batch_bindings"][batch]
        entry = submission[batch]
        entry.validate(self, orch)
        if binding.get("deferred_input") and not dependencies:
            raise ValueError("C1 batch requires fresh producer dependencies")
        prepared = binding["dependencies"]
        result = entry.launch(self, orch, config, (*prepared, *dependencies))
        if prepared:
            binding["dependencies"] = ()
            binding["deferred_input"] = True
        return result

    def launch_batch(self, entry, batch=0, *, config=None, consumers=()):
        # The completed consumer invocation acknowledges reuse of the arena.
        if self.metadata.get("completion") is not None:
            self.metadata["completion"].wait()
        for consumer in consumers:
            consumer.wait()
        if self.options["collect"]:
            self.addresses, self.transport, self.binding, self.auxiliary = self.metadata["batch_storage"][batch]
        binding = self.metadata["batch_bindings"][batch]
        self.transfers = binding["transfer"]
        x, q = binding["source"], binding["query"]
        for rank, address in enumerate(self.addresses):
            if q is not None:
                shards = q[:, rank::80].transpose(1, 0, 2)
                _upload(self.worker, address + L.Q_SOURCE, np.asarray(shards, "u1").tobytes())
            if not binding["shards"]:
                shard = np.asarray(x)[:, rank * 64 : (rank + 1) * 64]
                _upload(self.worker, address + L.X, encode_bf16(shard))
        config = config or CallConfig()
        completion = self.worker.submit(lambda orch, _args, _config: self._submit_batch(orch, entry, config, batch))
        self.metadata["completion"] = completion
        return completion

    def launch(self, entry, *, config=None):
        completion = None
        for batch in range(len(self.options["batches"])):
            completion = self.launch_batch(entry, batch, config=config)
        return completion


def _prepare_batches(batches):
    batch_bindings = tuple(_batch_binding(source, query) for source, query in batches)
    dependencies = resident_dependencies(
        {
            f"batch_{batch}": dict(
                endpoints=tuple(shard["endpoint"] for shard in binding["shards"]),
                completion=binding["completion"],
            )
            for batch, binding in enumerate(batch_bindings)
            if binding["shards"]
        }
    )
    for binding in batch_bindings:
        binding["dependencies"] = tuple(dep for dep in dependencies if dep is binding["completion"])
    if not batch_bindings:
        raise ValueError("C1 requires at least one batch")
    return batch_bindings


def prepare(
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
    collect = "batches" in inputs
    members = list(inputs.get("members", range(80)))
    main = inputs.get("main_cache")
    if main is not None and (collect or "following" in inputs):
        raise ValueError("main-cache requires explicit batch start/rotation")
    batches = inputs["batches"] if collect else [(inputs["norm"] if "norm" in inputs else inputs["x"], None)]
    if not collect and "following" in inputs:
        batches.append((inputs["following"], None))
    batch_bindings = _prepare_batches(batches)
    arena_offsets = (
        tuple(arena_offset + batch * L.ARENA for batch in range(len(batches))) if collect else (arena_offset,)
    )
    devices = tuple(device_ids)
    memories = require_die(worker, devices)
    placement, ranks = _layout(members, placement)
    _preflight_resident(worker, batch_bindings, memories, placement, devices, arena_offsets)
    images = [{} for _ in range(80)]
    weight = np.asarray(inputs["wk"]).reshape(512, 5120)
    for rank, image in enumerate(images):
        image[L.W] = encode_bf16(weight[:, rank * 64 : (rank + 1) * 64].T)
    if "gamma" in inputs:
        for image in images[:8]:
            image[L.GAMMA] = np.asarray(inputs["gamma"], "<f4").reshape(512).tobytes()
    if main is not None:
        pool = main["pool"]
        if pool.get("memory") != "global" or pool.get("worker") is not worker:
            raise ValueError("main pool must be this Worker's native external GM")

        cache_slots(main["table"], pool["shape"][0], inputs["start"], 8)
        pages = np.asarray(main["table"], "<u4").ravel()
        if pages.nbytes > L.MAIN - L.PAGES:
            raise ValueError("main page table exceeds arena")
        for rank, image in enumerate(images[:8]):
            image[L.PAGES] = pages.tobytes()
            offset = L.ROTATION + 256 * rank
            image[offset] = np.asarray(inputs["rotation"], "<f4").reshape(8, 64)[rank].tobytes()
            image[L.MAIN] = np.asarray(
                [
                    pool["addresses"][next(owner for owner in pool["owners"] if owner % 4 == members[rank] % 4)].base,
                    pool["shape"][0],
                ],
                "<u8",
            ).tobytes()
    addresses, transport, binding = _native(worker, images, memories, placement, devices, global_offset, arena_offset)
    outputs = (
        {
            "latent": [(r, L.PARTIAL + r * 2048, 2048) for r in range(8)],
            "latent_out": [(r, L.LATENT, 8192) for r in range(80)],
            "q_gather": [(r, L.Q_GATHER, 17408) for r in range(80)],
        }
        if collect
        else ({"normalized": [(r, L.NORMALIZED, 1024) for r in range(8)]} if main is not None else {})
    )
    result = Deployment(
        worker,
        devices,
        placement,
        ranks,
        addresses,
        transport,
        binding,
        outputs,
        dict(
            owners=tuple(members[:8]),
            batches=batches,
            collect=collect,
            main=main is not None,
            start=inputs.get("start", 0),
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
    if collect:
        plans = [_BatchStorage(addresses, transport, binding, result.auxiliary)]
        cursor = binding.next_global_offset + 64
        for batch in range(1, len(batches)):
            batch_addresses, batch_transport, batch_binding = _native(
                worker, None, memories, placement, devices, cursor, arena_offsets[batch]
            )
            auxiliary = tuple(
                (m.get_base_addr(memory="global") + batch_binding.next_global_offset).tensor(
                    shapes=(64,), dtype=DataType.UINT8
                )
                for m in memories
            )
            plans.append(_BatchStorage(batch_addresses, batch_transport, batch_binding, auxiliary))
            cursor = batch_binding.next_global_offset + 64
        result.metadata["batch_storage"] = tuple(plans)
    result.metadata["batch_bindings"] = batch_bindings
    result._resident(memories)
    return result
