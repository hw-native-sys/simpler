# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Bind complete operands or existing SRAM views. No upload or execution here."""

from dataclasses import dataclass

from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.tensor_transfer import Endpoint
from . import layout as L

DEVICE_IDS = (0, 1, 2, 3)
# Whole encoded operands in panel-major order. The last two dimensions
# are exactly the contiguous rows/columns consumed by the original kernel.
SHAPES = {
    "codes": (8, 8, 4096),
    "scales": (8, 8, 128),
    "wa": (8, 8, 4096, 128),
    "sa": (8, 8, 128, 128),
    "wb": (64, 128, 5120),
    "sb": (64, 5120, 4),
}


@dataclass
class Deployment:
    worker: object
    addresses: tuple
    placement: tuple
    operands: tuple
    outputs: dict
    device_ids: tuple
    dependencies: tuple
    bindings: tuple = ()
    next_global_offset: int = 0

    def arguments(self, group_id):
        if type(group_id) is not int or not 0 <= group_id < 8:
            raise ValueError("WO requires one Group ID in [0, 7]")
        arguments = []
        for child, fields in enumerate(self.operands):
            args = TaskArgs()
            for address in self.addresses[child::4]:
                args.add_tensor(address.tensor((L.ARENA,), DataType.UINT8), TensorArgType.INOUT)
            args.add_tensor(self.bindings[0].endpoints[child], TensorArgType.INPUT)
            # A fixed Chip signature supports any mixture of whole and resident
            # fields. Repeated whole descriptors refer to one allocation.
            for field in fields:
                for tensor in field:
                    args.add_tensor(tensor, TensorArgType.INPUT)
            for value in (child, *self.device_ids, group_id):
                args.add_scalar(value)
            for dep in self.dependencies:
                args.add_dep(dep)
            arguments.append(args)
        return arguments

    def output_bindings(self):
        return {
            name: [(self.addresses[rank] + offset, size) for rank, offset, size in records]
            for name, records in self.outputs.items()
        }

    def resident_outputs(self, completion):
        return {
            name: {
                "endpoints": tuple(
                    Endpoint(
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

    def launch(self, entry, *, config=None, group_id=2):
        calls = self.arguments(group_id)
        config = config or CallConfig()

        def orchestration(orch, _args, _config):
            orch.submit_next_level_group(entry, calls, config, workers=[0, 1, 2, 3])

        return self.worker.submit(orchestration)


def prepare(worker, fields, *, memories, device_ids, arena_offset, dependencies):
    """Reserve the original caller-owned arenas and return pending output views."""
    placement = tuple((r % 4, r // 4) for r in range(80))
    addresses = tuple(memories[child].get_base_addr(coreid=core) + arena_offset for child, core in placement)
    live, writes = [], []
    for rank, (child, core) in enumerate(placement):
        address = addresses[rank]
        if L.ARENA > address.nbytes:
            raise ValueError("WO arena exceeds application SRAM")
        start = L.PARTIAL if rank < 64 else L.OUT
        writes.append(("WO result", Endpoint(address + start, L.ARENA - start, child, core, device_ids[child])))
    for name, value in fields.items():
        if isinstance(value, tuple):
            if len(value) != 64:
                raise ValueError(f"{name}: expected 64 resident producers")
            rows, cols = SHAPES[name][-2:]
            for endpoint in value:
                if not isinstance(endpoint, Endpoint) or endpoint.nbytes != rows * cols:
                    raise ValueError(f"{name}: incorrect resident extent")
                live.append((name, endpoint))
    host_binding.validate(memories, device_ids, live=live, writes=writes)

    operands = []
    for child, memory in enumerate(memories):
        bound = []
        for name, shape in SHAPES.items():
            value = fields[name]
            if isinstance(value, tuple):
                bound.append(
                    tuple(
                        memory.bind_input(ep.tensor(shapes=shape[-2:]), shape=shape[-2:], dtype=DataType.UINT8)
                        for ep in value[child::4]
                    )
                )
            else:
                bound.append((memory.bind_input(value, shape=shape, dtype=DataType.UINT8),) * 16)
        operands.append(tuple(bound))
    outputs = {"attention_out": [(r, L.OUT, 1024) for r in range(80)]}
    return Deployment(worker, addresses, placement, tuple(operands), outputs, tuple(device_ids), dependencies)
