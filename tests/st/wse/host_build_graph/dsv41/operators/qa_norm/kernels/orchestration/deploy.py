# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind the original eighty QA normalization owners to resident SRAM."""

from dataclasses import dataclass

from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import require_die
from .....common.host_binding import encode_bf16
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS


@dataclass
class Binding:
    device_ids: tuple
    arenas: tuple
    arguments: tuple
    outputs: dict

    @property
    def inputs(self):
        return {
            name: {
                4 * local + child: self.arenas[20 * child + local] + FIELDS[name][0]
                for child in range(4)
                for local in range(20)
            }
            for name in ("qa", "gamma")
        }

    @property
    def input_endpoints(self):
        return {
            name: {
                rank: Endpoint(address, FIELDS[name][1], rank % 4, rank // 4, self.device_ids[rank % 4])
                for rank, address in owners.items()
            }
            for name, owners in self.inputs.items()
        }

    @property
    def output_endpoints(self):
        return {
            name: {
                rank: Endpoint(address, FIELDS[name][1], rank % 4, rank // 4, self.device_ids[rank % 4])
                for rank, address in owners.items()
            }
            for name, owners in self.outputs.items()
        }

    def launch(self, orch, handle, config, *, dependencies=()):
        arguments = []
        for child, blueprint in enumerate(self.arguments):
            task = TaskArgs()
            for index in range(blueprint.tensor_count()):
                task.add_tensor(blueprint.tensor(index), blueprint.tag(index), transfer=blueprint.transfer(index))
            task.add_scalar(child)
            if dependencies:
                task.add_dep(*dependencies)
            arguments.append(task)
        return orch.submit_next_level_group(handle, arguments, config, workers=list(range(4)))


def bind_qa_norm(worker, inputs, memories, *, workspace_offset=0):
    arenas, arguments = [], []
    outputs = {name: {} for name in ("qr", "qr_codes", "qr_scales")}
    for child, memory in enumerate(memories):
        args = TaskArgs()
        for local_core in range(20):
            rank = 4 * local_core + child
            arena = memory.get_base_addr(coreid=local_core) + workspace_offset
            assert ARENA_BYTES <= arena.nbytes
            host = worker.create_buffer(ARENA_BYTES)
            try:
                host.shm.buf[:] = bytes(ARENA_BYTES)
                for name, values in (
                    ("qa", inputs["qa"]),
                    ("gamma", inputs["gamma"][128 * (rank % 10) : 128 * (rank % 10 + 1)]),
                ):
                    if values is None:
                        continue
                    offset, size = FIELDS[name]
                    raw = encode_bf16(values)
                    assert len(raw) == size
                    host.shm.buf[offset : offset + size] = raw
                worker.copy_to(arena, host)
            finally:
                worker.release_buffer(host)
            args.add_tensor(arena.tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
            arenas.append(arena)
            for name, owners in outputs.items():
                owners[rank] = arena + FIELDS[name][0]
        args.add_scalar(child)
        arguments.append(args)
    return tuple(arenas), tuple(arguments), outputs


def deploy(worker, inputs, *, device_ids=(0, 1, 2, 3), workspace_offset=0):
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("QA normalization workspace offset must be nonnegative and aligned")
    arenas, arguments, outputs = bind_qa_norm(worker, inputs, memories, workspace_offset=workspace_offset)
    return Binding(tuple(device_ids), arenas, arguments, outputs)


def prepare_resident(worker, gamma, *, device_ids=(0, 1, 2, 3), workspace_offset=0):
    """Bind gamma and expose resident QA fields to a device transfer predecessor."""
    return deploy(worker, dict(qa=None, gamma=gamma), device_ids=device_ids, workspace_offset=workspace_offset)


def launch(worker, handle, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handle, config))
