# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Source group/K slicing, SRAM binding and producer/consumer orchestration."""

from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.operators.common.deployment import require_die

from . import layout as L


def placement(rank, device_ids=(0, 1, 2, 3)):
    return int(device_ids[rank % 4]), rank // 4


def upload(worker, address, payload):
    staging = worker.create_buffer(len(payload))
    try:
        staging.shm.buf[:] = payload
        worker.copy_to(address, staging)
    finally:
        worker.release_buffer(staging)


def deploy(worker, inputs, device_ids=(0, 1, 2, 3)):
    memories = require_die(worker, device_ids)
    arenas = {(rank % 4, rank // 4): memories[rank % 4].get_base_addr(coreid=rank // 4) for rank in range(80)}
    publication = [memory.get_base_addr(memory="global") + L.GMOFFSET for memory in memories]
    # Raw deploy: eight activation groups; eight N128 columns within each group.
    codes = np.asarray(inputs["codes"]).reshape(8, 8, 4096)
    scales = np.asarray(inputs["scales"]).reshape(8, 8, 128)
    for group in range(8):
        for column in range(8):
            rank = 8 * group + column
            base = arenas[rank % 4, rank // 4]
            k0 = 1024 * group + 128 * column
            fields = (
                (L.CODES, codes[:, group, :]),
                (L.SCALES, scales[:, group, :]),
                (L.WA, inputs["wa"][group, 4 * column : 4 * (column + 1)].transpose(1, 0, 2)),
                (L.SA, inputs["sa"][group, :, 128 * column : 128 * (column + 1)].transpose(1, 0, 2)),
                (L.WB, inputs["wb"][:, k0 : k0 + 128].transpose(1, 0, 2)),
                (L.SB, inputs["sb"][k0 // 64 : (k0 + 128) // 64].transpose(1, 0, 2)),
            )
            for offset, value in fields:
                upload(worker, base + offset, np.ascontiguousarray(value).tobytes())
    return {"arenas": arenas, "publication": publication, "device_ids": tuple(device_ids)}


def arguments(deployment, child, phase):
    args = TaskArgs()
    for core in range(20):
        args.add_tensor(
            deployment["arenas"][child, core].tensor(shapes=(L.ARENABYTES,), dtype=DataType.UINT8), TensorArgType.INOUT
        )
    args.add_tensor(
        deployment["publication"][child].tensor(shapes=(L.PUBLISHEDBYTES,), dtype=DataType.UINT8),
        TensorArgType.OUTPUT_EXISTING if phase == 0 else TensorArgType.INPUT,
    )
    args.add_scalar(child)
    args.add_scalar(phase)
    return args


def launch(worker, handles, deployment, *, output=None, chip_level=0, timeout=1200):
    for phase, entry in enumerate(handles):
        bindings = [arguments(deployment, child, phase) for child in range(4)]
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        if output is not None:
            config.output_prefix = str(Path(output) / ("project_publish" if phase == 0 else "reduce"))

        def submit(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

        # All ready reticles submit together; completion publishes the full 64-producer generation.
        worker.submit(submit).wait(timeout=timeout)
    # Returning only after every consumer completes acknowledges this generation before buffer reuse.
    return deployment
