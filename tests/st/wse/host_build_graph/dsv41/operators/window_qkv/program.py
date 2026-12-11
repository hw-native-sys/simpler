# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import hashlib
import json
from math import prod
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from .kernels.orchestration.deploy import (
    DEVICES,
    GATHER_KV,
    KV_CORES,
    LAYOUT,
    PROJECT_KV,
    QUERY,
    QUERY_CORES,
    SUM_KV,
    build,
    owner_location,
)


def capture(path):
    root = Path(path)
    checksums = json.loads((root / "source.json").read_text())["sha256"]

    def read(name, shape, dtype):
        raw = (root / f"{name}.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksums[name]:
            raise ValueError(f"capture hash mismatch {name}")
        return np.frombuffer(raw, dtype).reshape(shape)

    return read


def encode_bf16(values):
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    special = (bits & 0x7F800000) == 0x7F800000
    return np.where(special, bits >> 16, rounded).astype("<u2")


def bind_rotation(root):
    read = capture(root)
    angles = np.stack([read(name, (8, 64), "<f4")[:, ::2] for name in ("cos", "sin")], axis=-1)
    return (encode_bf16(angles).astype("<u4") << 16).view("<f4")


def bind_q_projection(inputs, captures):
    read = capture(captures["projection"])
    weights = read("w_nz", (1024, 1280, 32), "u1")
    scales = read("w_scale", (20, 32768, 2), "u1")
    rotation = bind_rotation(captures["rotation"])
    for rank in range(LAYOUT["QueryOwners"]):
        yield {
            "Qr": inputs["qr_input"],
            "Qs": inputs["qr_scales"],
            "Wq": weights[rank * 16 : (rank + 1) * 16].transpose(1, 0, 2),
            "Sq": scales[:, rank * 512 : (rank + 1) * 512].transpose(1, 0, 2),
            "Rotation": rotation,
        }


def bind_kv_projection(hidden, root):
    read = capture(root)
    weights = read("w_nz", (16, 5120, 32), "u1")
    scales = read("w_scale", (80, 512, 2), "u1").transpose(1, 0, 2).reshape(512, 160)
    # Each KV owner gets two consecutive K64 shards of all eight tokens.
    norm = encode_bf16(hidden).reshape(8, 80, 64).transpose(1, 0, 2)
    for rank in range(LAYOUT["KvOwners"]):
        yield {
            "Norm": norm[2 * rank : 2 * rank + 2],
            "Wkv": weights[:, rank * 128 : (rank + 1) * 128].transpose(1, 0, 2),
            "Skv": scales[:, rank * 4 : (rank + 1) * 4],
        }


def pack_arenas(inputs):
    captures = inputs["options"]
    kv = list(bind_kv_projection(inputs["hidden"], captures["kv_projection"]))
    for rank, fields in enumerate(bind_q_projection(inputs, captures)):
        arena = bytearray(LAYOUT["ArenaBytes"])
        if rank < len(kv):
            fields.update(kv[rank])
        for name, values in fields.items():
            offset = LAYOUT[name]
            raw = values.tobytes()
            arena[offset : offset + len(raw)] = raw
        yield arena


def upload(worker, address, raw):
    buffer = worker.create_buffer(len(raw))
    try:
        buffer.shm.buf[:] = raw
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def download(worker, address, shape, dtype):
    buffer = worker.create_buffer(prod(shape) * np.dtype(dtype).itemsize)
    try:
        worker.copy_from(buffer, address)
        return np.frombuffer(bytes(buffer.shm.buf), dtype).reshape(shape)
    finally:
        worker.release_buffer(buffer)


def launch_group(worker, entry, args):
    def launch(orch, _args, _config):
        orch.submit_next_level_group(entry, args, CallConfig(), workers=list(range(len(args))))

    worker.submit(launch).wait(timeout=600)


def deploy_window_qkv(inputs, *, device_ids, build_dir):
    device_ids = tuple(sorted(device_ids))
    if (
        len(device_ids) != DEVICES
        or device_ids[0] % DEVICES
        or device_ids != tuple(range(device_ids[0], device_ids[0] + DEVICES))
    ):
        raise ValueError("select an aligned quartet of WSE devices sharing a home GM domain")

    callables = build(build_dir)
    with Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids,
        num_sub_workers=0,
    ) as worker:
        entries = {name: worker.register(callable_) for name, callable_ in callables.items()}
        worker.init()
        memories = [worker.device_memory(worker_id=device) for device in range(DEVICES)]
        arenas = [[memory.get_base_addr(coreid=core) for core in range(QUERY_CORES)] for memory in memories]
        for rank, arena in enumerate(pack_arenas(inputs)):
            device, core = owner_location(rank)
            upload(worker, arenas[device][core], arena)

        query_args, project_args, sum_args, gather_args = [], [], [], []
        for device, addresses in enumerate(arenas):
            query, project, sum_kv, gather = TaskArgs(), TaskArgs(), TaskArgs(), TaskArgs()
            for core, address in enumerate(addresses):
                tensor = address.tensor((LAYOUT["ArenaBytes"],), DataType.UINT8)
                query.add_tensor(tensor, TensorArgType.INOUT)
                if core < KV_CORES:
                    project.add_tensor(tensor, TensorArgType.INOUT)
                    gather.add_tensor(tensor, TensorArgType.INOUT)
            gm = memories[device].get_base_addr(memory="global") + LAYOUT["GmOffset"]
            partials = gm.tensor((LAYOUT["KvOwners"], 8, 512), DataType.FLOAT32)
            total = (gm + LAYOUT["ReduceOffset"]).tensor((8, 512), DataType.FLOAT32)
            project.add_tensor(partials, TensorArgType.INOUT)
            project.add_scalar(device)
            sum_kv.add_tensor(partials, TensorArgType.INPUT)
            sum_kv.add_tensor(total, TensorArgType.INOUT)
            sum_kv.add_scalar(device)
            gather.add_tensor(total, TensorArgType.INPUT)
            query_args.append(query)
            project_args.append(project)
            sum_args.append(sum_kv)
            gather_args.append(gather)

        launch_group(worker, entries[QUERY], query_args)
        launch_group(worker, entries[PROJECT_KV], project_args)
        launch_group(worker, entries[SUM_KV], sum_args)
        launch_group(worker, entries[GATHER_KV], gather_args)

        result = {name: {} for name in ("query", "kv_codes", "kv_scales", "kv_sum")}
        for rank in range(LAYOUT["QueryOwners"]):
            device, core = owner_location(rank)
            address = arenas[device][core]
            query = download(worker, address + LAYOUT["Query"], (8, 512), "<u2")
            result["query"][rank] = (query.astype("<u4") << 16).view("<f4")
            if rank < LAYOUT["KvOwners"]:
                result["kv_codes"][rank] = download(worker, address + LAYOUT["X"], (8, 128), "u1")
                result["kv_scales"][rank] = download(worker, address + LAYOUT["Xs"], (8, 4), "u1")
                result["kv_sum"][rank] = download(worker, address + LAYOUT["Partial"], (8, 512), "<f4")
        return result
