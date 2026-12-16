# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original Q64/KV40 slicing and independent native projection submissions."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common.deployment import require_die
from .....common.host_binding import encode_bf16
from .....common.peer_binding import prepare_peers as bind_peers
from .....common.rotation import bf16_rotation
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS

OBSERVATION_BYTES = 4 * 40 * 56


def checked(root, meta, name):
    raw = (root / (name + ".bin")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"][name]:
        raise ValueError("capture hash mismatch " + name)
    return raw


def capture(path):
    root = Path(path)
    meta = json.loads((root / "source.json").read_text())

    def read(name, dtype, shape):
        return np.frombuffer(checked(root, meta, name), dtype).reshape(shape)

    return read


def capture_projection_inputs(opts):
    q, kv, rot = [capture(opts[key]) for key in ("projection", "kv_projection", "rotation")]
    rotation = np.stack([rot(n, "<f4", (8, 64))[:, ::2] for n in ("cos", "sin")], axis=2)
    return (
        dict(wq=q("w_nz", "u1", (1024, 1280, 32)), sq=q("w_scale", "u1", (20, 32768, 2))),
        dict(
            wkv=kv("w_nz", "u1", (16, 5120, 32)),
            skv=kv("w_scale", "u1", (80, 512, 2)).transpose(1, 0, 2).reshape(512, 160),
        ),
        rotation,
    )


def bind_q_projection(inputs, rank, rotation):
    return {
        "wq": np.asarray(inputs["wq"])[16 * rank : 16 * (rank + 1)].transpose(1, 0, 2).tobytes(),
        "sq": np.asarray(inputs["sq"])[:, 512 * rank : 512 * (rank + 1)].transpose(1, 0, 2).tobytes(),
        "rotation": bf16_rotation(rotation).tobytes(),
        "qr_input": None
        if inputs.get("qr_input") is None
        else np.asarray(getattr(inputs["qr_input"], "data", inputs["qr_input"]), "u1").tobytes(),
        "qr_scales": None
        if inputs.get("qr_scales") is None
        else np.asarray(getattr(inputs["qr_scales"], "data", inputs["qr_scales"]), "u1").tobytes(),
    }


def bind_kv_projection(inputs, rank):
    hidden = inputs.get("hidden")
    hidden = (
        None if hidden is None else np.asarray(getattr(hidden, "data", hidden)).reshape(8, 80, 64).transpose(1, 0, 2)
    )
    return {
        "hidden": None if hidden is None else encode_bf16(hidden[2 * rank : 2 * (rank + 1)]),
        "wkv": np.asarray(inputs["wkv"])[:, 128 * rank : 128 * (rank + 1)].transpose(1, 0, 2).tobytes(),
        "skv": np.asarray(inputs["skv"])[:, 4 * rank : 4 * (rank + 1)].tobytes(),
    }


@dataclass
class Binding:
    device_ids: tuple
    arenas: dict
    observations: dict
    peers: object
    inputs: dict
    outputs: dict
    kv_core_offset: int = 0
    kv_arenas: object = None
    query_observations: object = None

    @property
    def input_endpoints(self):
        return self.inputs

    @property
    def output_endpoints(self):
        return self.outputs

    def _launch(self, orch, handles, config, mode, phase, dependencies):
        count = 10 if mode == 18 else 16
        arguments = []
        arenas = self.kv_arenas if mode == 18 else self.arenas
        observations = self.observations if mode == 18 else self.query_observations
        for child in range(4):
            args = TaskArgs()
            for local in range(count):
                rank = 4 * local + child
                args.add_tensor(arenas[rank].tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
                observation = observations[rank]
                args.add_tensor(observation.tensor(), TensorArgType.INOUT)
            args.add_tensor(self.peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.peers.transport[child], TensorArgType.INOUT)
            for value in (child, phase, mode, self.kv_core_offset if mode == 18 else 0):
                args.add_scalar(value)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(handles[mode], arguments, config, workers=list(range(4)))

    def launch_query(self, orch, handles, config, *, dependencies=(), compensated=False):
        return self._launch(orch, handles, config, 137 if compensated else 17, 0, dependencies)

    def launch_kv(self, orch, handles, config, *, dependencies=()):
        projected = self._launch(orch, handles, config, 18, 0, dependencies)
        reduced = self._launch(orch, handles, config, 18, 1, (projected,))
        return self._launch(orch, handles, config, 18, 2, (reduced,))

    def launch(self, orch, handles, config, *, dependencies=(), compensated=False):
        query = self.launch_query(orch, handles, config, dependencies=dependencies, compensated=compensated)
        kv = self.launch_kv(orch, handles, config, dependencies=dependencies)
        return query, kv


def deploy_window_qkv(
    worker, inputs, *, device_ids=(0, 1, 2, 3), workspace_offset=0, global_offset=96 * 1024 * 1024, kv_core_offset=0
):
    memories = require_die(worker, device_ids)
    if workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("QKV workspace must be aligned")
    if "options" in inputs:
        q, kv, rotation = capture_projection_inputs(inputs["options"])
        inputs = dict(inputs, **q, **kv, rotation=rotation)
    if kv_core_offset not in (0, 20):
        raise ValueError("QKV supports source standalone Core0 or layer KV Core20 placement")
    kv_fields = {"hidden", "kv_codes", "kv_scales", "wkv", "skv", "kv_sum"}
    exposed = {name: {} for name in FIELDS}

    def allocate(rank, core, parts, names):
        child = rank % 4
        arena = memories[child].get_base_addr(coreid=core) + workspace_offset
        if ARENA_BYTES + OBSERVATION_BYTES > arena.nbytes:
            raise ValueError("QKV arena exceeds application SRAM")
        host = worker.create_buffer(ARENA_BYTES)
        try:
            host.shm.buf[:] = bytes(ARENA_BYTES)
            for name, payload in parts.items():
                if payload is None:
                    continue
                offset, size = FIELDS[name]
                if len(payload) != size:
                    raise ValueError(f"QKV {name} bytes differ from source shape")
                host.shm.buf[offset : offset + size] = payload
            worker.copy_to(arena, host)
        finally:
            worker.release_buffer(host)
        for name in names:
            offset, size = FIELDS[name]
            exposed[name][rank] = Endpoint(arena + offset, size, child, core, device_ids[child])
        observation = Endpoint(arena + ARENA_BYTES, OBSERVATION_BYTES, child, core, device_ids[child])
        return arena, observation

    arenas, query_observations = {}, {}
    for rank in range(64):
        parts = bind_q_projection(inputs, rank, inputs["rotation"])
        names = set(FIELDS) - kv_fields
        if not kv_core_offset and rank < 40:
            parts.update(bind_kv_projection(inputs, rank))
            names |= kv_fields
        arenas[rank], query_observations[rank] = allocate(rank, rank // 4, parts, names)
    if kv_core_offset:
        kv_arenas, observations = {}, {}
        for rank in range(40):
            kv_arenas[rank], observations[rank] = allocate(
                rank, kv_core_offset + rank // 4, bind_kv_projection(inputs, rank), kv_fields
            )
    else:
        kv_arenas, observations = arenas, query_observations
    sources = tuple(
        Endpoint(kv_arenas[rank], ARENA_BYTES, rank % 4, kv_core_offset + rank // 4, device_ids[rank % 4])
        for rank in range(40)
    )
    peers = bind_peers(
        worker,
        sources,
        memories,
        consumer_devices=device_ids,
        global_offset=global_offset,
        observations=observations,
        device_ids=device_ids,
    )
    return Binding(
        tuple(device_ids),
        arenas,
        observations,
        peers,
        {name: exposed[name] for name in ("hidden", "qr_input", "qr_scales")},
        {name: exposed[name] for name in ("query", "kv_codes", "kv_scales", "kv_sum", "rotation")},
        kv_core_offset=kv_core_offset,
        kv_arenas=kv_arenas,
        query_observations=query_observations,
    )


def deploy(worker, inputs, **kwargs):
    return deploy_window_qkv(worker, inputs, **kwargs)


def prepare_resident(worker, projection_inputs, **kwargs):
    return deploy_window_qkv(worker, dict(projection_inputs, hidden=None, qr_input=None, qr_scales=None), **kwargs)


def launch(worker, handles, binding, config):
    return worker.submit(lambda orch, _args, _config: binding.launch(orch, handles, config))
