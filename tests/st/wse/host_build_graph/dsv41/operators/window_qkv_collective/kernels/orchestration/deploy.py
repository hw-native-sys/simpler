# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original Q64/KV40 slicing and independent native projection submissions."""

from dataclasses import dataclass

from simpler.task_interface import TaskArgs, TensorArgType

from .....common.deployment import COLUMNS, ROWS, core_lists, pack_core_list, require_die
from .....common.host_binding import validate
from .....common.rotation import bf16_rotation
from .....common.tensor_transfer import Endpoint
from ....window_qkv.kernels.orchestration.deploy import (
    KV_CORES_PER_DEVICE,
    KV_FIELDS,
    KV_OFFSET,
    KV_RANKS,
    QUERY_FIELDS,
    QUERY_RANKS,
    bind_kv_projection,
    bind_q_projection,
    capture_projection_inputs,
)
from ....window_qkv.kernels.orchestration.layout import ARENA_BYTES, FIELDS

INBOX_BYTES = KV_RANKS * 512
PARTIAL_BYTES = FIELDS["kv_sum"][1]


@dataclass
class Binding:
    device_ids: tuple
    query_cores: tuple
    kv_cores: tuple
    query_arenas: tuple[Endpoint, ...]
    kv_arenas: tuple[Endpoint, ...]
    partials: dict
    inputs: dict
    outputs: dict

    @property
    def input_endpoints(self):
        return self.inputs

    @property
    def output_endpoints(self):
        return self.outputs

    def add_core_tensors(self, args, child, *, kv):
        arenas = self.kv_arenas if kv else self.query_arenas
        for rank, arena in enumerate(arenas[child::4]):
            args.add_tensor(arena.tensor(), TensorArgType.INOUT)
            if kv:
                partial = self.partials[4 * rank + child]
                args.add_tensor(partial.tensor(), TensorArgType.INOUT)

    def _launch(self, orch, handles, config, mode, members, dependencies):
        kv = mode == 18
        arguments = []
        for child in range(4):
            args = TaskArgs()
            self.add_core_tensors(args, child, kv=kv)
            cores = self.kv_cores if kv else self.query_cores
            for value in (child, members, mode, *pack_core_list(cores[child])):
                args.add_scalar(value)
            if kv:
                # Each KV row fits in one packed word. All children declare identical physical members.
                for device, row in zip(self.device_ids, cores, strict=True):
                    args.add_scalar(device)
                    args.add_scalar(pack_core_list(row)[0])
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(handles[mode], arguments, config, workers=list(range(4)))

    def launch_query(self, orch, handles, config, *, dependencies=(), compensated=False):
        return self._launch(orch, handles, config, 137 if compensated else 17, 0, dependencies)

    def launch_kv(self, orch, handles, config, *, dependencies=()):
        projected = self._launch(orch, handles, config, 18, 0, dependencies)
        return self.finish_kv(orch, handles, config, dependencies=(projected,))

    def finish_kv(self, orch, handles, config, *, dependencies, members=KV_RANKS):
        return self._launch(orch, handles, config, 18, members, dependencies)

    def launch(self, orch, handles, config, *, dependencies=(), compensated=True):
        query = self.launch_query(orch, handles, config, dependencies=dependencies, compensated=compensated)
        kv = self.launch_kv(orch, handles, config, dependencies=dependencies)
        return query, kv


def deploy_window_qkv(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    query_cores=None,
    kv_cores=None,
):
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("QKV workspace must be aligned")
    query_cores = core_lists(query_cores, QUERY_RANKS // 4)
    kv_cores = core_lists(kv_cores, KV_CORES_PER_DEVICE, first_core=ROWS * COLUMNS - KV_CORES_PER_DEVICE)
    if "options" in inputs:
        q, kv, rotation = capture_projection_inputs(inputs["options"])
        inputs = dict(inputs, **q, **kv, rotation=rotation)

    def region(rank, cores, offset, size):
        child = rank % 4
        core = cores[child][rank // 4]
        address = memories[child].get_base_addr(coreid=core) + workspace_offset + offset
        return Endpoint(address, size, child, core, device_ids[child])

    query_arenas = tuple(region(rank, query_cores, 0, KV_OFFSET) for rank in range(QUERY_RANKS))
    kv_arenas = tuple(
        region(rank, kv_cores, KV_OFFSET, ARENA_BYTES + INBOX_BYTES - KV_OFFSET) for rank in range(KV_RANKS)
    )
    partials = {rank: region(rank, kv_cores, ARENA_BYTES + INBOX_BYTES, PARTIAL_BYTES) for rank in range(KV_RANKS)}
    validate(
        memories,
        device_ids,
        live=(),
        writes=(
            *((f"Q arena {rank}", arena) for rank, arena in enumerate(query_arenas)),
            *((f"KV arena {rank}", arena) for rank, arena in enumerate(kv_arenas)),
            *((f"KV partials {rank}", endpoint) for rank, endpoint in partials.items()),
        ),
    )

    rotation = bf16_rotation(inputs["rotation"]).tobytes()
    encoded = []
    exposed = {name: {} for name in FIELDS}
    for arenas, fields, base_offset, bind in (
        (query_arenas, QUERY_FIELDS, 0, lambda rank: bind_q_projection(inputs, rank, rotation)),
        (kv_arenas, KV_FIELDS, KV_OFFSET, lambda rank: bind_kv_projection(inputs, rank, rotation)),
    ):
        for rank, arena in enumerate(arenas):
            parts = bind(rank)
            for name in fields:
                offset, size = FIELDS[name]
                if name != "kv_rotation" or rank < 32:
                    exposed[name][rank] = arena.slice(offset - base_offset, size)
            for name, payload in parts.items():
                if payload is not None and len(payload) != FIELDS[name][1]:
                    raise ValueError(f"QKV {name} bytes differ from source shape")
            encoded.append((arena, base_offset, parts))

    for arena, base_offset, parts in encoded:
        host = worker.create_buffer(arena.nbytes)
        try:
            host.host_view()[:] = bytes(arena.nbytes)
            for name, payload in parts.items():
                if payload is not None:
                    offset, size = FIELDS[name]
                    first = offset - base_offset
                    host.host_view()[first : first + size] = payload
            worker.copy_to(arena.address, host)
        finally:
            worker.release_buffer(host)

    return Binding(
        tuple(device_ids),
        query_cores,
        kv_cores,
        query_arenas,
        kv_arenas,
        partials,
        {name: exposed[name] for name in ("hidden", "qr_input", "qr_scales")},
        {name: exposed[name] for name in ("query", "kv_codes", "kv_scales", "kv_sum", "rotation", "kv_rotation")},
    )


def deploy(worker, inputs, **kwargs):
    return deploy_window_qkv(worker, inputs, **kwargs)


def prepare_resident(worker, projection_inputs, **kwargs):
    return deploy_window_qkv(
        worker,
        dict(projection_inputs, hidden=None, qr_input=None, qr_scales=None),
        **kwargs,
    )


def launch(worker, handles, binding, config, *, compensated=True):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handles, config, compensated=compensated))
