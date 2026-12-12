# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native translation of C1 hidden partitions and sequential batch lifetimes."""

import numpy as np
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from ....common.deployment import require_die
from . import layout

ROWS, HIDDEN, CHANNELS, SHARD_K = 8, 5120, 512, 64
WORK_CORES, QUERY_SHARDS, QUERY_ROW_BYTES = 80, 128, 17
GM_OFFSET = 64 * 1024 * 1024


def _bf16_bytes(values):
    array = np.asarray(values)
    if array.dtype.kind == "u" and array.dtype.itemsize == 2:
        return array.astype("<u2").tobytes()
    bits = np.asarray(array, "<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return np.where((bits & 0x7F800000) == 0x7F800000, bits >> 16, rounded).astype("<u2").tobytes()


def _pack_weight(values):
    return _bf16_bytes(np.asarray(values).T)


def _bind_hidden(values, rank):
    return np.asarray(values)[..., rank * SHARD_K : (rank + 1) * SHARD_K]


class Deployment:
    """Device result handles and the source owner/region ledger; no result math."""

    def __init__(self, memories, members, arenas, batches, output_views, invocations, publication_views):
        self.memories, self.members, self.arenas = memories, members, arenas
        self.batches, self.output_views, self.invocations = batches, output_views, invocations
        self.publication_views = publication_views


def deploy(worker, handle, inputs, config=None, device_ids=(0, 1, 2, 3)):
    memories = require_die(worker, device_ids)
    collect = "batches" in inputs
    main_cache = inputs.get("main_cache")
    if main_cache is not None:
        raise NotImplementedError("Resident main-cache composition requires explicit bound pool/page/rotation views")
    members = list(inputs.get("physical_members", [30 * (rank % 4) + rank // 4 for rank in range(WORK_CORES)]))
    if len(members) != WORK_CORES or len(set(members)) != WORK_CORES or any(not 0 <= o < 120 for o in members):
        raise ValueError("C1 compressor requires 80 distinct physical owners")
    batches = inputs["batches"] if collect else [(inputs.get("norm", inputs.get("x")), None)]
    if not collect and "following" in inputs:
        batches.append((inputs["following"], None))
    config = config or CallConfig()
    arenas = [[memories[device].get_base_addr(coreid=core) for core in range(30)] for device in range(4)]
    gm = [memory.get_base_addr(memory="global") + GM_OFFSET for memory in memories]
    rank_by_owner = {owner: rank for rank, owner in enumerate(members)}
    outputs, invocations, publication_views = {}, 0, []
    # Each batch has private SRAM and publication storage. Source weights remain resident.
    for batch, (activations, query) in enumerate(batches):
        batch_offset = batch * layout.EXTENT
        publication = [
            (address + batch * 201 * layout.EXTENT).tensor(shapes=(81 * layout.EXTENT,), dtype=DataType.UINT8)
            for address in gm
        ]
        publication_views.append(publication)
        local = [[address + batch_offset for address in device] for device in arenas]

        def upload(address, payload):
            buffer = worker.create_buffer(len(payload))
            try:
                buffer.shm.buf[:] = payload
                worker.copy_to(address, buffer)
            finally:
                worker.release_buffer(buffer)

        for rank, owner in enumerate(members):
            device, core = divmod(owner, 30)
            address = local[device][core]
            upload(address, bytes(layout.EXTENT))
            upload(address + layout.X, _bf16_bytes(_bind_hidden(activations, rank)))
            upload(address + layout.WEIGHT, _pack_weight(_bind_hidden(inputs["wk"], rank)))
            if collect:
                upload(address + layout.GAMMA, np.asarray(inputs["gamma"], "<f4").tobytes())
                lanes = np.zeros((2, ROWS, QUERY_ROW_BYTES), "u1")
                source = np.asarray(query)[:, rank::WORK_CORES].transpose(1, 0, 2)
                lanes[: len(source)] = source
                upload(address + layout.QUERY_SOURCE, lanes.tobytes())
        for phase in range(4 if collect else 3):
            chip_args = []
            for device in range(4):
                args = TaskArgs()
                for core in range(30):
                    args.add_tensor(
                        local[device][core].tensor(shapes=(layout.EXTENT,), dtype=DataType.UINT8), TensorArgType.INOUT
                    )
                args.add_tensor(publication[device], TensorArgType.INOUT)
                for scalar in (phase, int(collect), *(rank_by_owner.get(30 * device + c, 80) for c in range(30))):
                    args.add_scalar(scalar)
                chip_args.append(args)

            def submit(orch, _args, _config, chip_args=chip_args):
                orch.submit_next_level_group(handle, chip_args, config, workers=[0, 1, 2, 3])

            worker.submit(submit).wait(timeout=300)
            invocations += WORK_CORES * 4
        suffix = f"_{batch}" if collect and len(batches) > 1 else ""
        if collect:
            outputs["latent" + suffix] = [
                (local[o // 30][o % 30] + layout.PARTIAL + rank * CHANNELS * 4, 1 * CHANNELS * 4, "<f4", (1, CHANNELS))
                for rank, o in enumerate(members[:ROWS])
            ]
            outputs["latent_out" + suffix] = [
                (local[o // 30][o % 30] + layout.LATENT_OUT, ROWS * CHANNELS * 2, "<u2", (ROWS, CHANNELS))
                for o in members
            ]
            outputs["q_gather" + suffix] = [
                (
                    local[o // 30][o % 30] + layout.QUERY_GATHER,
                    ROWS * QUERY_SHARDS * QUERY_ROW_BYTES,
                    "u1",
                    (ROWS, QUERY_SHARDS * QUERY_ROW_BYTES),
                )
                for o in members
            ]
        else:
            outputs["compressor_k"] = [
                (local[o // 30][o % 30] + layout.PARTIAL, ROWS * CHANNELS * 4, "<f4", (ROWS, CHANNELS))
                for o in members[:ROWS]
            ]
    return Deployment(memories, members, arenas, batches, outputs, invocations, publication_views)
