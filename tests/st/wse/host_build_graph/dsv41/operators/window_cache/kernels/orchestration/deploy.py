# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original cache-shard preparation and latest-slot replica gather."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import host_binding
from .....common.deployment import FA_GROUPS, core_lists, pack_core_list, require_die
from .....common.exchange.native import prepare as prepare_gathers
from .....common.host_binding import encode_bf16
from .....common.rotation import bf16_rotation
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS

FA_BLOCKS = tuple(sorted(block for members in FA_GROUPS for block in members))
CACHE_INPUTS = {
    "kv_sum": ((8, 512), DataType.FLOAT32, 4),
    "rotation": ((8, 32, 2), DataType.FLOAT32, 4),
    "gamma": ((128,), DataType.BFLOAT16, 2),
}


def cache_gamma(paths):
    return np.fromfile(Path(paths["kv_norm"]) / "gamma.bin", "<u2").reshape(4, 128)


def cache_inputs(paths):
    root = Path(paths["cache_capture"])
    return dict(
        slots=np.fromfile(root / "slots.bin", "<u4"), window=np.fromfile(root / "initial.bin", "u1").reshape(256, 544)
    )


def bind_kv_cache(inputs, resident):
    for name in CACHE_INPUTS:
        if name not in resident and inputs.get(name) is None:
            raise ValueError(f"window cache requires {name}")
    payloads = {}
    if "kv_sum" not in resident:
        partial = np.asarray(getattr(inputs["kv_sum"], "data", inputs["kv_sum"]), "<f4")
        if partial.shape != CACHE_INPUTS["kv_sum"][0]:
            raise ValueError("cache kv_sum requires FP32 [8, 512]")
        payloads["kv_sum"] = (partial.tobytes(),) * 4
    if "rotation" not in resident:
        rotation = bf16_rotation(inputs["rotation"])
        if rotation.shape != CACHE_INPUTS["rotation"][0]:
            raise ValueError("cache rotation requires FP32 [8, 32, 2]")
        payloads["rotation"] = (rotation.tobytes(),) * 4
    if "gamma" not in resident:
        gamma = np.asarray(inputs["gamma"]).reshape(4, 128)
        payloads["gamma"] = tuple(encode_bf16(shard) for shard in gamma)
    return payloads


@dataclass
class Binding:
    inputs: dict
    outputs: dict
    replicas: object
    transfer_handles: dict
    resident_dependencies: tuple
    requires_producer_dependency: bool
    rms_epsilon_bits: int
    cores: tuple

    @property
    def input_endpoints(self):
        return self.inputs

    @property
    def output_endpoints(self):
        return self.outputs

    def add_prepare(self, plan):
        for child, chip in enumerate(plan.chips):
            blocks = []
            for local, core in enumerate(self.cores[child]):
                rank = 4 * local + child
                inputs = tuple(self.inputs[name][rank].tensor() for name in CACHE_INPUTS)
                tensors = (*inputs, self.outputs["shard"][rank].tensor())
                blocks.append((core, tensors, (rank, self.rms_epsilon_bits)))
            chip.add(20, blocks, writes=(3,))

    def launch_prepare(self, orch, handle, config, *, dependencies=()):
        dependencies = tuple(dependencies)
        if self.requires_producer_dependency and not dependencies:
            raise ValueError("deferred window cache inputs require a producer task dependency")
        dependencies = self.resident_dependencies + dependencies
        arguments = []
        for child in range(4):
            args = TaskArgs()
            for local in range(8):
                rank = 4 * local + child
                for name, (shape, dtype, _) in CACHE_INPUTS.items():
                    args.add_tensor(self.inputs[name][rank].tensor(shapes=shape, dtype=dtype), TensorArgType.INPUT)
                args.add_tensor(self.outputs["shard"][rank].tensor(), TensorArgType.INOUT)
            args.add_scalar(child)
            args.add_scalar(self.rms_epsilon_bits)
            for word in pack_core_list(self.cores[child]):
                args.add_scalar(word)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(handle, arguments, config, workers=list(range(4)))

    def launch_replicas(self, orch, config, *, dependencies=()):
        return self.replicas.launch(orch, self.transfer_handles, config, dependencies=dependencies)

    def launch(self, orch, handle, config, *, dependencies=()):
        prepared = self.launch_prepare(orch, handle, config, dependencies=dependencies)
        return self.launch_replicas(orch, config, dependencies=(prepared,))


def gather_window_replicas(
    worker, shards, slots, windows, references, memories, *, device_ids, global_offset, local_barriers
):
    slots = np.asarray(slots)
    if slots.shape != (8,) or np.any(slots >= 256) or np.any(slots < 0):
        raise ValueError("window cache requires eight valid slot IDs")
    latest = {int(slot): token for token, slot in enumerate(slots)}
    spans = []
    for slot, token in latest.items():
        for chunk in range(4):
            spans.append((80 + 4 * token + chunk, 0, slot * 544 + 128 * chunk, 128))
            spans.append((80 + 4 * token + chunk, 128, slot * 544 + 512 + 8 * chunk, 8))
    sources = tuple(shards[owner - 80] if 80 <= owner < 112 else shards[0] for owner in range(120))
    receivers = tuple(
        (owner, reference, reference, spans if owner in windows else ()) for owner, reference in references.items()
    )
    return prepare_gathers(
        worker,
        [dict(kind="segments", sources=sources, receivers=receivers)],
        memories,
        device_ids=device_ids,
        global_offset=global_offset,
        group_base=0,
        local_barriers=local_barriers,
    )


def initialize_arenas(worker, arenas, windows, initial_window, payloads, cores, init_offset):
    host = worker.create_buffer(ARENA_BYTES - init_offset)
    try:
        empty = bytes(ARENA_BYTES - init_offset)
        for owner, arena in arenas.items():
            host.host_view()[:] = empty
            if arena.core in cores[arena.child]:
                for name, parts in payloads.items():
                    offset, size = FIELDS[name]
                    start = offset - init_offset
                    host.shm.buf[start : start + size] = parts[arena.child]
            if owner in windows:
                offset, size = FIELDS["window"]
                start = offset - init_offset
                host.shm.buf[start : start + size] = initial_window
            worker.copy_to(arena.address + init_offset, host)
    finally:
        worker.release_buffer(host)


def deploy_window_cache(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    global_offset=128 * 1024 * 1024,
    gather_program=None,
    composed=False,
    resident=None,
    rms_epsilon=1e-6,
    cores=None,
):
    rms_epsilon = np.float32(rms_epsilon)
    if not np.isfinite(rms_epsilon) or rms_epsilon <= 0:
        raise ValueError("window cache RMS epsilon must be finite and positive")
    if gather_program is None and not composed:
        raise ValueError("cache deploy requires an independently built common native exchange program")
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("cache workspace must be aligned")
    cores = core_lists(cores, 8, first_core=20)
    if "paths" in inputs:
        inputs = dict(
            inputs, **cache_inputs(inputs["paths"]), gamma=cache_gamma(inputs["paths"]), kv_sum=inputs.get("kv")
        )
    resident = {} if resident is None else resident
    payloads = bind_kv_cache(inputs, resident)
    init_offset = min(FIELDS[name][0] for name in (*payloads, "shard"))
    initial_window = np.asarray(getattr(inputs["window"], "data", inputs["window"]), "u1").tobytes()
    if len(initial_window) != FIELDS["window"][1]:
        raise ValueError("initial window extent differs from source")

    bound = {name: {} for name in CACHE_INPUTS}
    dependencies = host_binding.resident_dependencies(
        {name: binding for name, binding in resident.items() if binding["completion"] is not None}
    )
    shards = {}
    windows = {}
    references = {}
    arenas = {}
    live = []
    memories = require_die(worker, device_ids)
    for child in range(4):
        for core in range(30):
            arena = memories[child].get_base_addr(coreid=core) + workspace_offset
            owner = 30 * child + core
            arenas[owner] = Endpoint(arena, ARENA_BYTES, child, core, device_ids[child])
            offset, size = FIELDS["window"]
            references[owner] = Endpoint(arena + offset, size, child, core, device_ids[child])
            if owner in FA_BLOCKS:
                windows[owner] = references[owner]
    for rank in range(32):
        child = rank % 4
        core = cores[child][rank // 4]
        arena = arenas[30 * child + core]
        offset, size = FIELDS["shard"]
        shards[rank] = arena.slice(offset, size)
        for name, (_, _, alignment) in CACHE_INPUTS.items():
            offset, size = FIELDS[name]
            if name in resident:
                endpoint = resident[name]["endpoints"][rank]
                if (
                    not isinstance(endpoint, Endpoint)
                    or (endpoint.child, endpoint.core) != (child, core)
                    or endpoint.nbytes != size
                    or endpoint.address.base % alignment
                ):
                    raise ValueError(f"resident {name}[{rank}] must match the cache Core, extent and alignment")
                live.append((f"{name}[{rank}]", endpoint))
            else:
                endpoint = arena.slice(offset, size)
            bound[name][rank] = endpoint

    host_binding.validate(
        memories,
        device_ids,
        live=live,
        writes=[
            (f"cache arena owner {owner}", arena.slice(init_offset, ARENA_BYTES - init_offset))
            for owner, arena in arenas.items()
        ],
    )
    replicas = gather_window_replicas(
        worker,
        shards,
        inputs["slots"],
        windows,
        references,
        memories,
        device_ids=device_ids,
        global_offset=global_offset,
        local_barriers=not composed,
    )
    initialize_arenas(worker, arenas, windows, initial_window, payloads, cores, init_offset)
    return Binding(
        bound,
        {"shard": shards, "window": windows},
        replicas,
        {} if composed else gather_program.register(worker, replicas.counts),
        dependencies,
        any(binding["completion"] is None for binding in resident.values()),
        rms_epsilon.view(np.uint32).item(),
        cores,
    )


def deploy(worker, inputs, **kwargs):
    return deploy_window_cache(worker, inputs, **kwargs)


def prepare_resident(worker, inputs, *, resident, **kwargs):
    """Bind rank-indexed input Endpoints. A None completion is supplied at launch."""
    if not resident or set(resident) - CACHE_INPUTS.keys():
        raise ValueError("resident window cache requires known input bindings")
    for name, binding in resident.items():
        if set(binding["endpoints"]) != set(range(32)):
            raise ValueError(f"resident {name} requires one endpoint for each of 32 ranks")
    return deploy_window_cache(worker, inputs, resident=resident, **kwargs)


def launch(worker, handle, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handle, config))
