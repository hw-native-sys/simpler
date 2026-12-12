# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""HC-FFN source slicing, native SRAM ownership and collective phase order."""

from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.dsv41.operators.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn.kernels.orchestration.layout import (
    ARENA_BYTES,
    LOCAL_OWNERS,
    REGIONS,
    TRANSPORT_BYTES,
)

STAGES = {34: "post_and_mix_ffn", 35: "reduce_ffn_stats", 36: "normalize_ffn_owner"}
PHASES = ("post_and_mix_ffn", "reduce_ffn_stats_reduce", "reduce_ffn_stats_gather", "normalize_ffn_owner")


def weights(root):
    root = Path(root)
    pre = root / "ffn-hc-950"
    return dict(
        ffn_fn=np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
        ffn_scale=np.fromfile(pre / "scales.bin", "<f4"),
        ffn_bias=np.fromfile(pre / "base.bin", "<f4"),
        ffn_gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
    )


def upload(worker, address, payload):
    staging = worker.create_buffer(len(payload))
    try:
        staging.shm.buf[:] = payload
        worker.copy_to(address, staging)
    finally:
        worker.release_buffer(staging)


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3)):
    memories = require_die(worker, device_ids)
    resident = (
        inputs
        if "residual" not in inputs
        else dict(
            inputs,
            x=inputs["residual"],
            attention_out=inputs["attention"],
            coefficients=inputs["coeff"],
            **weights(inputs["native_root"]),
        )
    )
    addresses = {
        (child, core): memory.get_base_addr(coreid=core)
        for child, memory in enumerate(memories)
        for core in range(LOCAL_OWNERS)
    }
    shared = [memory.get_base_addr(memory="global") for memory in memories]
    for (child, core), address in addresses.items():
        rank = 4 * core + child
        first = 64 * rank
        data = dict(
            residual=np.ascontiguousarray(resident["x"][:, :, first : first + 64]),
            attention=np.ascontiguousarray(resident["attention_out"][:, first : first + 64]),
            coeff=resident["coefficients"],
            scale=resident["ffn_scale"],
            bias=resident["ffn_bias"],
            gamma=resident["ffn_gamma"],
        )
        local_weights = np.array(resident["ffn_fn"][:, :, first : first + 64], copy=True)
        bits = local_weights.view("<u4")
        packed = (bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
        local_weights = np.where((bits & 0x7F800000) == 0x7F800000, bits, packed).view("<f4")
        padded = np.zeros((4, 64, 32), "<f4")
        padded[:, :, :24] = local_weights.transpose(1, 2, 0)
        data["fn"] = padded
        for name, value in data.items():
            payload = np.ascontiguousarray(value).tobytes()
            offset, size = REGIONS[name]
            if len(payload) != size:
                raise ValueError(f"HC-FFN {name} has {len(payload)} bytes, expected {size}")
            upload(worker, address + offset, payload)
    return dict(
        addresses=addresses,
        shared=shared,
        device_ids=tuple(device_ids),
        placement={4 * core + child: (device_ids[child], core) for child, core in addresses},
    )


def deploy(worker, entry, state, *, output=None, chip_level=0, timeout=600):
    for phase, name in enumerate(PHASES):
        bindings = []
        for child in range(4):
            args = TaskArgs()
            for core in range(LOCAL_OWNERS):
                args.add_tensor(
                    state["addresses"][child, core].tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8),
                    TensorArgType.INOUT,
                )
            args.add_tensor(
                state["shared"][child].tensor(shapes=(TRANSPORT_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT
            )
            args.add_scalar(phase)
            args.add_scalar(child)
            bindings.append(args)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        if output is not None:
            config.output_prefix = str(Path(output) / name)

        def launch(orch, _args, _config):
            orch.submit_next_level_group(entry, bindings, config, workers=list(range(4)))

        worker.submit(launch).wait(timeout=timeout)
        state["completed_chip_invocations"] = state.get("completed_chip_invocations", 0) + len(bindings)
    return state
