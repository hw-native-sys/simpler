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
from simpler.task_interface import CallConfig, DataType

from .....common import host_binding, tensor_transfer
from .....common.deployment import place_blocks, require_die
from .....common.exchange.native import upload
from .....common.host_binding import resident_dependencies
from .....common.operator_tasks import Pipeline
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
    producer_ranks: tuple
    activations: tuple
    next_global_offset: int
    device_ids: tuple = DEVICE_IDS
    transfers: object = None
    input_dependencies: tuple = ()
    deferred_input: bool = False

    def register(self, worker, program):
        plan, kernels = self.native_tasks(program)
        return plan.register(self, worker, kernels)

    def native_tasks(self, program):
        plan = Pipeline(self.device_ids, program)
        plan.transfer(self.transfers)
        plan.retain.extend(self.bindings)
        phases = (101, 1101)
        for phase in phases:
            if phase == 1101:
                plan.fence()
            for child, chip in enumerate(plan.chips):
                blocks = []
                for rank, (owner, core) in enumerate(self.placement):
                    if owner != child:
                        continue
                    arena = self.addresses[rank].tensor(shapes=(L.ARENA,), dtype=DataType.UINT8)
                    codes, scales = self.activations[rank]
                    tensors = (arena, self.tables[rank], self.transport[child], codes.tensor(), scales.tensor())
                    logical = self.producer_ranks[rank] if phase == 101 else rank
                    blocks.append((core, tensors, (phase, logical, self.device_ids[child])))
                chip.add(phase, blocks, writes=(0, 2), groups=4)
        return plan, dict.fromkeys(phases, program.core)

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

    def launch_into(self, orch, submission, config, dependencies=()):
        return submission.launch(self, orch, config, dependencies)

    def launch(self, submission, *, config=None):
        return self.worker.submit(
            lambda orch, _args, _config: self.launch_into(orch, submission, config or CallConfig())
        )


def _producer_slots(codes, placement):
    """Match projection work to WO Input while leaving ReduceScatter owners fixed."""
    slots = {location: rank for rank, location in enumerate(placement[:64])}
    if (
        isinstance(codes, (list, tuple))
        and len(codes) == 64
        and all(isinstance(source, tensor_transfer.Endpoint) for source in codes)
    ):
        locations = [(source.child, source.core) for source in codes]
        if set(locations) == slots.keys():
            return tuple(slots[location] for location in locations)
    return tuple(range(64))


def prepare(  # noqa: PLR0912
    worker,
    inputs,
    *,
    device_ids=DEVICE_IDS,
    placement=None,
    arena_offset=0,
    global_offset=0,
    build_dir=None,
    pto_isa_root=None,
):  # noqa: PLR0912
    dependencies = list(resident_dependencies(inputs))
    memories = require_die(worker, device_ids)
    placement = place_blocks(((r % 4, r // 4) for r in range(80)), placement)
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
            if offset in activations[rank]:
                target = activations[rank][offset]
            if not host_binding.same_span(value, target):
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

    # Only permute the producer phase when the complete cohort can stay in place.
    # All weight shards and the peer table remain indexed by logical producer.
    slots = _producer_slots(resident("codes"), placement)
    producers = list(range(80))
    for producer, slot in enumerate(slots):
        producers[slot] = producer
    activations = [
        {L.CODES: endpoint(rank, L.CODES, 32768), L.SCALES: endpoint(rank, L.SCALES, 1024)} for rank in range(80)
    ]
    live, writes = [], []
    # Source input bindings are read-only; private outputs are writable.
    for name, offset, size in [
        ("codes", L.CODES, 32768),
        ("scales", L.SCALES, 1024),
        ("wa", L.WA, 524288),
        ("sa", L.SA, 16384),
        ("wb", L.WB, 655360),
        ("sb", L.SB, 20480),
    ]:
        value = resident(name)
        endpoints = isinstance(value, (tuple, list)) and value and isinstance(value[0], tensor_transfer.Endpoint)
        if endpoints and len(value) != 64:
            raise ValueError(f"{name}: resident owner count differs from the source deployment")
        for rank in range(64):
            target = endpoint(slots[rank], offset, size)
            if endpoints:
                source = value[rank]
                if not isinstance(source, tensor_transfer.Endpoint) or source.nbytes != size:
                    raise ValueError(f"{name}: resident field extent differs from the source deployment")
                live.append((f"{name}[{rank}]", source))
                if offset in activations[slots[rank]] and (source.child, source.core) == (target.child, target.core):
                    activations[slots[rank]][offset] = source
                    continue
                if host_binding.same_span(source, target):
                    continue
            writes.append((f"{name}[{rank}]", target))
    for rank in range(80):
        for name, offset, size in [
            ("partial", L.PARTIAL, 163840),
            ("out", L.OUT, 1024),
        ]:
            if name != "partial" or rank < 64:
                writes.append((f"{name}[{rank}]", endpoint(rank, offset, size)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)

    for rank in range(64):
        group, part = divmod(rank, 8)
        for name, offset, size in (
            ("codes", L.CODES, 32768),
            ("scales", L.SCALES, 1024),
            ("wa", L.WA, 524288),
            ("sa", L.SA, 16384),
            ("wb", L.WB, 655360),
            ("sb", L.SB, 20480),
        ):
            value = resident(name)
            if isinstance(value, (tuple, list)) and value and isinstance(value[0], tensor_transfer.Endpoint):
                put(slots[rank], offset, value[rank], size)
                continue
            value = getattr(value, "data", value) if not isinstance(value, np.ndarray) else value
            if name == "codes":
                payload = np.asarray(value).reshape(8, 8, 4096)[:, group, :].copy().tobytes()
            elif name == "scales":
                payload = np.asarray(value).reshape(8, 8, 128)[:, group, :].copy().tobytes()
            elif name == "wa":
                payload = np.asarray(value)[group, 4 * part : 4 * part + 4].transpose(1, 0, 2).copy().tobytes()
            elif name == "sa":
                payload = (
                    np.asarray(value)[group, :, 128 * part : 128 * part + 128, :].transpose(1, 0, 2).copy().tobytes()
                )
            elif name == "wb":
                payload = np.asarray(value)[:, 128 * rank : 128 * rank + 128, :].transpose(1, 0, 2).copy().tobytes()
            else:
                payload = np.asarray(value)[2 * rank : 2 * rank + 2].transpose(1, 0, 2).copy().tobytes()
            put(slots[rank], offset, payload, size)
    binding = bind_peers(
        worker,
        [endpoint(slot, L.PARTIAL, 8 * 5120 * 4) for slot in slots],
        memories,
        consumer_devices=device_ids,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    bindings = [binding]
    cursor = binding.next_global_offset
    tables = [binding.endpoints[child] for child, core in placement]
    transport = binding.transport
    outputs = {"attention_out": [(r, L.OUT, 1024) for r in range(80)]}

    result = Deployment(
        worker,
        addresses,
        placement,
        tuple(tables),
        tuple(transport),
        tuple(bindings),
        outputs,
        tuple(producers),
        tuple((a[L.CODES], a[L.SCALES]) for a in activations),
        cursor,
        tuple(device_ids),
        input_dependencies=tuple(dependencies),
    )
    if edges:
        result.transfers = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        result.next_global_offset = result.transfers.next_global_offset

    return result
