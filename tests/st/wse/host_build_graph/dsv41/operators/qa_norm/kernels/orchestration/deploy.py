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

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.deployment import core_lists, pack_core_list, require_die
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS, OWNERS


@dataclass
class Binding:
    device_ids: tuple
    cores: tuple
    arenas: tuple
    arguments: tuple
    qa_endpoints: dict
    outputs: dict
    publish_bf16: bool

    @property
    def inputs(self):
        return {
            "qa": {rank: endpoint.address for rank, endpoint in self.qa_endpoints.items()},
            "gamma": {rank: arena + FIELDS["gamma"][0] for rank, arena in enumerate(self.arenas)},
        }

    @property
    def input_endpoints(self):
        _, gamma_size = FIELDS["gamma"]
        gamma = {
            rank: Endpoint(address, gamma_size, rank % 4, self.cores[rank % 4][rank // 4], self.device_ids[rank % 4])
            for rank, address in self.inputs["gamma"].items()
        }
        return {"qa": self.qa_endpoints, "gamma": gamma}

    @property
    def output_endpoints(self):
        return {
            name: {
                rank: Endpoint(
                    address, FIELDS[name][1], rank % 4, self.cores[rank % 4][rank // 4], self.device_ids[rank % 4]
                )
                for rank, address in owners.items()
            }
            for name, owners in self.outputs.items()
        }

    def add_norm(self, plan):
        offset = FIELDS["gamma"][0]
        for child, chip in enumerate(plan.chips):
            blocks = []
            for local, core in enumerate(self.cores[child]):
                rank = 4 * local + child
                arena = (self.arenas[rank] + offset).tensor(shapes=(ARENA_BYTES - offset,), dtype=DataType.UINT8)
                blocks.append((core, (self.qa_endpoints[rank].tensor(), arena), (rank, self.publish_bf16)))
            chip.add(14, blocks, writes=(1,))

    def launch(self, orch, handles, config, *, dependencies=()):
        counts = [len(row) for row in self.cores]
        missing = sorted(set(counts) - handles.keys())
        if missing:
            raise KeyError(f"missing QA normalization handles for Core counts {missing}")
        arguments = {}
        for child, (blueprint, count) in enumerate(zip(self.arguments, counts, strict=True)):
            task = host_binding.invocation_args(blueprint, dependencies)
            task.add_scalar(child)
            task.add_scalar(int(self.publish_bf16))
            task.add_scalar(count)
            for word in pack_core_list(self.cores[child]):
                task.add_scalar(word)
            arguments.setdefault(count, {})[child] = task
        return tuple(
            orch.submit_next_level_group(handles[count], list(group.values()), config, workers=list(group))
            for count, group in arguments.items()
        )


def bind_qa_norm(
    worker, inputs, memories, device_ids, *, workspace_offset, publish_bf16, live, token_count, qa_endpoints, cores
):
    if type(token_count) is not int or not 1 <= token_count <= OWNERS // 10:
        raise ValueError("QA normalization requires 1 to 8 tokens")
    qa = inputs["qa"]
    gamma = np.asarray(inputs["gamma"])
    if (qa_endpoints is None and np.shape(qa) != (8, 1280)) or gamma.shape != (1280,):
        raise ValueError("QA normalization requires BF16 QA [8,1280] and gamma [1280]")
    qa_offset, qa_size = FIELDS["qa"]
    gamma_offset, gamma_size = FIELDS["gamma"]
    qa_bytes = None if qa_endpoints is not None else host_binding.encode_bf16(qa)
    gamma_bytes = host_binding.encode_bf16(gamma)
    if (qa_bytes is not None and len(qa_bytes) != qa_size) or len(gamma_bytes) != 10 * gamma_size:
        raise ValueError("QA normalization inputs must encode to their declared BF16 sizes")

    owners = 10 * token_count
    cores = core_lists(cores, tuple(len(range(child, owners, 4)) for child in range(4)))
    locations = tuple((rank % 4, cores[rank % 4][rank // 4]) for rank in range(owners))
    arenas = tuple(memories[child].get_base_addr(coreid=core) + workspace_offset for child, core in locations)
    write_offset = gamma_offset if qa_endpoints is not None else 0
    if qa_endpoints is None:
        qa_endpoints = {
            rank: Endpoint(arena + qa_offset, qa_size, *locations[rank], device_ids[rank % 4])
            for rank, arena in enumerate(arenas)
        }
    else:
        if set(qa_endpoints) != set(range(len(arenas))):
            raise ValueError("resident QA requires one Endpoint per logical rank")
        for rank, endpoint in qa_endpoints.items():
            if (
                not isinstance(endpoint, Endpoint)
                or (endpoint.child, endpoint.core) != locations[rank]
                or endpoint.nbytes != qa_size
                or endpoint.address.base % 2
            ):
                raise ValueError(f"resident QA rank {rank} must match its Core, extent and BF16 alignment")
        live = (*live, *((f"resident QA rank {rank}", endpoint) for rank, endpoint in qa_endpoints.items()))
    host_binding.validate(
        memories,
        device_ids,
        live=live,
        writes=[
            (
                f"QA normalization arena rank {rank}",
                Endpoint(arena + write_offset, ARENA_BYTES - write_offset, *locations[rank], device_ids[rank % 4]),
            )
            for rank, arena in enumerate(arenas)
        ],
    )
    arguments = tuple(TaskArgs() for _ in device_ids)
    for rank, arena in enumerate(arenas):
        args = arguments[rank % 4]
        args.add_tensor(qa_endpoints[rank].tensor(shapes=(8, 1280), dtype=DataType.BFLOAT16), TensorArgType.INPUT)
        args.add_tensor(
            (arena + gamma_offset).tensor(shapes=(ARENA_BYTES - gamma_offset,), dtype=DataType.UINT8),
            TensorArgType.INOUT,
        )

    host_size = ARENA_BYTES - write_offset
    host = worker.create_buffer(host_size)
    try:
        host.host_view()[:] = bytes(host_size)
        if qa_bytes is not None:
            host.shm.buf[qa_offset : qa_offset + qa_size] = qa_bytes
        gamma_start = gamma_offset - write_offset
        for rank, arena in enumerate(arenas):
            start = (rank % 10) * gamma_size
            host.shm.buf[gamma_start : gamma_start + gamma_size] = gamma_bytes[start : start + gamma_size]
            worker.copy_to(arena + write_offset, host)
    finally:
        worker.release_buffer(host)

    names = ("qr", "qr_codes", "qr_scales") if publish_bf16 else ("qr_codes", "qr_scales")
    outputs = {name: {rank: arena + FIELDS[name][0] for rank, arena in enumerate(arenas)} for name in names}
    return Binding(device_ids, cores, arenas, arguments, dict(sorted(qa_endpoints.items())), outputs, publish_bf16)


def deploy(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    publish_bf16=True,
    live=(),
    token_count=8,
    cores=None,
):
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("QA normalization workspace offset must be nonnegative and aligned")
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    return bind_qa_norm(
        worker,
        inputs,
        memories,
        device_ids,
        workspace_offset=workspace_offset,
        publish_bf16=publish_bf16,
        live=live,
        token_count=token_count,
        qa_endpoints=None,
        cores=cores,
    )


def prepare_resident(
    worker, gamma, *, qa_endpoints, device_ids=(0, 1, 2, 3), workspace_offset=0, publish_bf16=True, live=(), cores=None
):
    """Bind QA on its producing Core. Launch depends on the producer's completion."""
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("QA normalization workspace offset must be nonnegative and aligned")
    device_ids = tuple(device_ids)
    return bind_qa_norm(
        worker,
        dict(qa=None, gamma=gamma),
        require_die(worker, device_ids),
        device_ids,
        workspace_offset=workspace_offset,
        publish_bf16=publish_bf16,
        live=live,
        token_count=8,
        qa_endpoints=qa_endpoints,
        cores=cores,
    )


def launch(worker, handles, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handles, config))
