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

from .....common.deployment import FA_GROUPS, require_die
from .....common.exchange.native import prepare as prepare_gathers
from .....common.host_binding import encode_bf16
from .....common.rotation import bf16_rotation
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS

FA_BLOCKS = tuple(sorted(block for members in FA_GROUPS for block in members))


def cache_gamma(paths):
    return np.fromfile(Path(paths["kv_norm"]) / "gamma.bin", "<u2").reshape(4, 128)


def cache_inputs(paths):
    root = Path(paths["cache_capture"])
    return dict(
        slots=np.fromfile(root / "slots.bin", "<u4"), window=np.fromfile(root / "initial.bin", "u1").reshape(256, 544)
    )


def bind_kv_cache(inputs, rank):
    partial = inputs.get("kv_sum")
    gamma = np.asarray(inputs["gamma"]).reshape(4, 128)[rank % 4]
    return dict(
        kv_sum=None if partial is None else np.asarray(getattr(partial, "data", partial), "<f4").tobytes(),
        rotation=bf16_rotation(inputs["rotation"]).tobytes(),
        gamma=encode_bf16(gamma),
    )


@dataclass
class Binding:
    device_ids: tuple
    producers: dict
    inputs: dict
    outputs: dict
    replicas: object
    gather_program: object
    transfer_handles: dict
    producer_core_offset: int = 20

    @property
    def input_endpoints(self):
        return self.inputs

    @property
    def output_endpoints(self):
        return self.outputs

    def launch_prepare(self, orch, handle, config, *, dependencies=()):
        arguments = []
        for child in range(4):
            args = TaskArgs()
            for local in range(8):
                args.add_tensor(
                    self.producers[4 * local + child].tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8),
                    TensorArgType.INOUT,
                )
            args.add_scalar(child)
            args.add_scalar(self.producer_core_offset)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(handle, arguments, config, workers=list(range(4)))

    def launch_replicas(self, orch, config, *, dependencies=()):
        return self.replicas.launch(orch, self.transfer_handles, config, dependencies=dependencies)

    def launch(self, orch, handle, config, *, dependencies=()):
        prepared = self.launch_prepare(orch, handle, config, dependencies=dependencies)
        return self.launch_replicas(orch, config, dependencies=(prepared,))


def gather_window_replicas(worker, shards, slots, windows, references, memories, *, device_ids, global_offset):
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
        local_barriers=True,
    )


def deploy_window_cache(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    workspace_offset=0,
    global_offset=128 * 1024 * 1024,
    gather_program=None,
    producer_core_offset=20,
):
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("cache workspace must be aligned")
    if "paths" in inputs:
        inputs = dict(
            inputs, **cache_inputs(inputs["paths"]), gamma=cache_gamma(inputs["paths"]), kv_sum=inputs.get("kv")
        )
    if producer_core_offset != 20:
        raise ValueError("source window cache producers occupy [80:112], Core20–27 per Device")
    producers = {}
    exposed = {name: {} for name in ("kv_sum", "shard")}
    windows = {}
    locations = {}
    references = {}
    for child in range(4):
        for core in range(30):
            arena = memories[child].get_base_addr(coreid=core) + workspace_offset
            if ARENA_BYTES > arena.nbytes:
                raise ValueError("cache arena exceeds application SRAM")
            locations[child, core] = arena
            offset, size = FIELDS["window"]
            references[30 * child + core] = Endpoint(arena + offset, size, child, core, device_ids[child])
            host = worker.create_buffer(ARENA_BYTES)
            try:
                host.shm.buf[:] = bytes(ARENA_BYTES)
                if producer_core_offset <= core < producer_core_offset + 8:
                    rank = 4 * (core - producer_core_offset) + child
                    producers[rank] = arena
                    for name, payload in bind_kv_cache(inputs, rank).items():
                        if payload is None:
                            continue
                        offset, size = FIELDS[name]
                        if len(payload) != size:
                            raise ValueError("cache input extent differs from source")
                        host.shm.buf[offset : offset + size] = payload
                    for name, owners in exposed.items():
                        offset, size = FIELDS[name]
                        owners[rank] = Endpoint(arena + offset, size, child, core, device_ids[child])
                owner = 30 * child + core
                if owner in FA_BLOCKS:
                    offset, size = FIELDS["window"]
                    payload = np.asarray(getattr(inputs["window"], "data", inputs["window"]), "u1").tobytes()
                    if len(payload) != size:
                        raise ValueError("initial window extent differs from source")
                    host.shm.buf[offset : offset + size] = payload
                    windows[owner] = Endpoint(arena + offset, size, child, core, device_ids[child])
                worker.copy_to(arena, host)
            finally:
                worker.release_buffer(host)
    replicas = gather_window_replicas(
        worker,
        exposed["shard"],
        inputs["slots"],
        windows,
        references,
        memories,
        device_ids=device_ids,
        global_offset=global_offset,
    )
    if gather_program is None:
        raise ValueError("cache deploy requires an independently built common native exchange program")
    handles = gather_program.register(worker, replicas.counts)
    return Binding(
        tuple(device_ids),
        producers,
        {"kv_sum": exposed["kv_sum"]},
        {"shard": exposed["shard"], "window": windows},
        replicas,
        gather_program,
        handles,
        producer_core_offset=producer_core_offset,
    )


def deploy(worker, inputs, **kwargs):
    return deploy_window_cache(worker, inputs, **kwargs)


def prepare_resident(worker, inputs, **kwargs):
    return deploy_window_cache(worker, inputs, **kwargs)


def launch(worker, handle, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handle, config))
