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
from .....common.exchange.native import upload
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
            ranks = [rank for rank, place in enumerate(self.placement[:80]) if place[0] == child]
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
            previous = (self._phase(orch, entry, config, 101, previous),)
            previous = (self._phase(orch, entry, config, 1101, previous),)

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
    placement = tuple((r % 4, r // 4) for r in range(80))
    if reservations is not None:
        reservations.check_devices(device_ids)
        if arena_offset or global_offset:
            raise ValueError("reserved preparation owns its SRAM and GM offsets")
        arena_offset = reservations.reserve(
            "wo_projection",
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
    # Source input bindings are read-only; private outputs and observations are writable.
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
            target = endpoint(rank, offset, size)
            if endpoints:
                source = value[rank]
                if not isinstance(source, tensor_transfer.Endpoint) or source.nbytes != size:
                    raise ValueError(f"{name}: resident field extent differs from the source deployment")
                live.append((f"{name}[{rank}]", source))
                if host_binding.same_span(source, target):
                    continue
            writes.append((f"{name}[{rank}]", target))
    for rank in range(80):
        for name, offset, size in [
            ("partial", L.PARTIAL, 163840),
            ("out", L.OUT, 1024),
            ("observations", L.OBS, 14336),
        ]:
            if name != "partial" or rank < 64:
                writes.append((f"{name}[{rank}]", endpoint(rank, offset, size)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    for address in addresses:
        upload(worker, address + L.OBS, bytes(14336))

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
                put(rank, offset, value[rank], size)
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
            put(rank, offset, payload, size)
    binding = bind_peers(
        worker,
        [endpoint(r, L.PARTIAL, 8 * 5120 * 4) for r in range(64)],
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
        cursor,
        tuple(device_ids),
        dependencies=tuple(dependencies),
    )
    if edges:
        result.transfers = tensor_transfer.prepare(worker, edges, memories, global_offset=cursor, device_ids=device_ids)
        result.next_global_offset = result.transfers.next_global_offset
        result.transfer_program = tensor_transfer.build(build_dir=build_dir, pto_isa_root=pto_isa_root)

    if reservations is not None:
        return reservations.finish(result, pending_outputs(result.resident_outputs(None)))
    return result
