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
from simpler.task_interface import TaskArgs, TensorArgType

from .....common.deployment import COLUMNS, RETICLES, ROWS, core_lists, pack_core_list, require_die
from .....common.host_binding import encode_bf16, validate
from .....common.peer_binding import prepare_peers as bind_peers
from .....common.rotation import bf16_rotation
from .....common.tensor_transfer import Endpoint
from .layout import ARENA_BYTES, FIELDS

QUERY_RANKS = 64
KV_RANKS = 40
KV_CORES_PER_DEVICE = KV_RANKS // RETICLES
KV_OFFSET = FIELDS["hidden"][0]
KV_FIELDS = ("hidden", "kv_codes", "kv_scales", "wkv", "skv", "kv_sum", "kv_rotation")
QUERY_FIELDS = tuple(name for name in FIELDS if name not in KV_FIELDS)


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
        "rotation": rotation,
        "qr_input": None
        if inputs.get("qr_input") is None
        else np.asarray(getattr(inputs["qr_input"], "data", inputs["qr_input"]), "u1").tobytes(),
        "qr_scales": None
        if inputs.get("qr_scales") is None
        else np.asarray(getattr(inputs["qr_scales"], "data", inputs["qr_scales"]), "u1").tobytes(),
    }


def bind_kv_projection(inputs, rank, rotation):
    hidden = inputs.get("hidden")
    hidden = (
        None if hidden is None else np.asarray(getattr(hidden, "data", hidden)).reshape(8, 80, 64).transpose(1, 0, 2)
    )
    return {
        "hidden": None if hidden is None else encode_bf16(hidden[2 * rank : 2 * (rank + 1)]),
        "wkv": np.asarray(inputs["wkv"])[:, 128 * rank : 128 * (rank + 1)].transpose(1, 0, 2).tobytes(),
        "skv": np.asarray(inputs["skv"])[:, 4 * rank : 4 * (rank + 1)].tobytes(),
        "kv_rotation": rotation if rank < 32 else None,
    }


@dataclass
class Binding:
    device_ids: tuple
    query_cores: tuple
    kv_cores: tuple
    query_arenas: tuple[Endpoint, ...]
    kv_arenas: tuple[Endpoint, ...]
    peers: object
    inputs: dict
    outputs: dict

    @property
    def input_endpoints(self):
        return self.inputs

    @property
    def output_endpoints(self):
        return self.outputs

    @property
    def next_global_offset(self):
        return self.peers.next_global_offset

    def add_kv(self, plan, phase):
        for child, chip in enumerate(plan.chips):
            blocks = []
            for local, core in enumerate(self.kv_cores[child]):
                rank = 4 * local + child
                tensors = (self.kv_arenas[rank].tensor(), self.peers.endpoints[child], self.peers.transport[child])
                blocks.append((core, tensors, (rank, phase, self.device_ids[child])))
            chip.add(18, blocks, writes=(0, 2), groups=4 if phase else 0)

    def add_query(self, plan, mode):
        for child, chip in enumerate(plan.chips):
            blocks = [(arena.core, (arena.tensor(),), ()) for arena in self.query_arenas[child::4]]
            chip.add(mode, blocks, writes=(0,))

    def add_core_tensors(self, args, child, *, kv):
        arenas = self.kv_arenas if kv else self.query_arenas
        for arena in arenas[child::4]:
            args.add_tensor(arena.tensor(), TensorArgType.INOUT)
        if kv:
            args.add_tensor(self.peers.endpoints[child], TensorArgType.INPUT)
            args.add_tensor(self.peers.transport[child], TensorArgType.INOUT)

    def _launch(self, orch, handles, config, mode, phase, dependencies):
        kv = mode == 18
        arguments = []
        for child in range(4):
            args = TaskArgs()
            self.add_core_tensors(args, child, kv=kv)
            cores = self.kv_cores if kv else self.query_cores
            for value in (child, phase, mode, *pack_core_list(cores[child])):
                args.add_scalar(value)
            for dependency in dependencies:
                args.add_dep(dependency)
            arguments.append(args)
        return orch.submit_next_level_group(handles[mode], arguments, config, workers=list(range(4)))

    def launch_query(self, orch, handles, config, *, dependencies=(), compensated=False):
        return self._launch(orch, handles, config, 137 if compensated else 17, 0, dependencies)

    def launch_kv(self, orch, handles, config, *, dependencies=()):
        projected = self._launch(orch, handles, config, 18, 0, dependencies)
        return self.finish_kv(orch, handles, config, dependencies=(projected,))

    def finish_kv(self, orch, handles, config, *, dependencies):
        reduced = self._launch(orch, handles, config, 18, 1, dependencies)
        return self._launch(orch, handles, config, 18, 2, (reduced,))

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
    global_offset=96 * 1024 * 1024,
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
    kv_arenas = tuple(region(rank, kv_cores, KV_OFFSET, ARENA_BYTES - KV_OFFSET) for rank in range(KV_RANKS))
    validate(
        memories,
        device_ids,
        live=(),
        writes=(
            *((f"Q arena {rank}", arena) for rank, arena in enumerate(query_arenas)),
            *((f"KV arena {rank}", arena) for rank, arena in enumerate(kv_arenas)),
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

    peers = bind_peers(
        worker,
        tuple(exposed["kv_sum"].values()),
        memories,
        consumer_devices=device_ids,
        global_offset=global_offset,
        device_ids=device_ids,
    )
    for arena, base_offset, parts in encoded:
        host = worker.create_buffer(arena.nbytes)
        try:
            host.host_view()[:] = bytes(arena.nbytes)
            for name, payload in parts.items():
                if payload is not None:
                    offset, size = FIELDS[name]
                    first = offset - base_offset
                    host.shm.buf[first : first + size] = payload
            worker.copy_to(arena.address, host)
        finally:
            worker.release_buffer(host)

    return Binding(
        tuple(device_ids),
        query_cores,
        kv_cores,
        query_arenas,
        kv_arenas,
        peers,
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
