# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from math import prod

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from ...cases.window_cache.reference.numerics import bf16
from .kernels.orchestration.deploy import GATHER, LAYOUT, PREPARE, build, producer_core, receiver_core, slot_plan


def pack_cache_shard(partial, rotation, gamma, chunk):
    arena = bytearray(LAYOUT["ArenaBytes"])
    width = LAYOUT["CodeBytes"]
    gamma_shard = (gamma[width * chunk : width * (chunk + 1)].view("<u4") >> 16).astype("<u2")
    for field, raw in (
        ("Partial", partial.tobytes()),
        ("Rotation", rotation.tobytes()),
        ("Gamma", gamma_shard.tobytes()),
    ):
        start = LAYOUT[field]
        arena[start : start + len(raw)] = raw
    return arena


def upload(worker, address, raw):
    buffer = worker.create_buffer(len(raw))
    try:
        buffer.shm.buf[:] = raw
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def download(worker, address, shape):
    buffer = worker.create_buffer(prod(shape))
    try:
        worker.copy_from(buffer, address)
        return np.frombuffer(bytes(buffer.shm.buf), "u1").reshape(shape)
    finally:
        worker.release_buffer(buffer)


def launch_group(worker, entry, args):
    def launch(orch, _args, _config):
        orch.submit_next_level_group(entry, args, CallConfig(), workers=list(range(len(args))))

    worker.submit(launch).wait(timeout=600)


def deploy_window_cache(*, kv, gamma, cos, sin, initial, slots, device_ids, build_dir):
    table = slot_plan(slots)
    device_ids = tuple(sorted(device_ids))
    devices = LAYOUT["Devices"]
    if (
        len(device_ids) != devices
        or device_ids[0] % devices
        or device_ids != tuple(range(device_ids[0], device_ids[0] + devices))
    ):
        raise ValueError("select an aligned quartet of WSE devices sharing a home GM domain")
    tokens = LAYOUT["Tokens"]
    width = LAYOUT["CodeBytes"] * LAYOUT["ShardsPerToken"]
    window_shape = (LAYOUT["WindowSlots"], LAYOUT["RecordBytes"])
    if kv.shape != (tokens, width) or gamma.shape != (width,):
        raise ValueError("window cache requires FP32 KV [8,512] and BF16 gamma [512]")
    if cos.shape != (tokens, 32) or sin.shape != cos.shape:
        raise ValueError("window cache requires [8,32] cos and sin tables")
    if initial.shape != window_shape or initial.dtype != np.dtype("u1"):
        raise ValueError("window cache requires an initial uint8 window [256,544]")
    kv = np.asarray(kv, dtype="<f4")
    gamma = bf16(gamma).astype("<f4", copy=False)
    rotation = bf16(np.stack((cos, sin), axis=2)).astype("<f4", copy=False)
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
        memories = [worker.device_memory(worker_id=rank) for rank in range(devices)]
        producer_args, gather_args, windows = [], [], {}
        shard_shape = (tokens * LAYOUT["ShardsPerToken"], LAYOUT["GmShardStride"])
        gm = [memory.get_base_addr(memory="global") for memory in memories]
        gm_shards = [address + LAYOUT["GmOffset"] for address in gm]
        gm_slots = [address + prod(shard_shape) for address in gm_shards]
        upload(worker, gm_slots[0], table.tobytes())
        initial_bytes = initial.tobytes()

        for device, memory in enumerate(memories):
            prepare = TaskArgs()
            for index in range(LAYOUT["ProducerCores"]):
                address = memory.get_base_addr(coreid=producer_core(index))
                chunk = index % LAYOUT["ShardsPerToken"]
                upload(worker, address, pack_cache_shard(kv, rotation, gamma, chunk))
                prepare.add_tensor(address.tensor((LAYOUT["ArenaBytes"],), DataType.UINT8), TensorArgType.INOUT)
            prepare.add_tensor(gm_shards[device].tensor(shard_shape, DataType.UINT8), TensorArgType.INOUT)
            prepare.add_scalar(device)
            producer_args.append(prepare)

            gather = TaskArgs()
            for index in range(LAYOUT["ReceiverCores"]):
                core = receiver_core(index)
                address = memory.get_base_addr(coreid=core)
                upload(worker, address, initial_bytes)
                windows[LAYOUT["ReticleCores"] * device + core] = address
                gather.add_tensor(address.tensor(window_shape, DataType.UINT8), TensorArgType.INOUT)
            gather.add_tensor(gm_shards[device].tensor(shard_shape, DataType.UINT8), TensorArgType.INPUT)
            gather.add_tensor(gm_slots[device].tensor(table.shape, DataType.UINT32), TensorArgType.INPUT)
            gather_args.append(gather)

        launch_group(worker, entries[PREPARE], producer_args)
        launch_group(worker, entries[GATHER], gather_args)
        return {"window": {owner: download(worker, address, window_shape) for owner, address in windows.items()}}
