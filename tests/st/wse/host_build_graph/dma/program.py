# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare complete SRAM operands and submit the C++ two-round DMA graph once."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload


@dataclass(frozen=True)
class Binding:
    inputs: tuple
    sources: tuple
    outputs: tuple
    observations: tuple
    counters: object


def register(worker, platform):
    kernels = Path(__file__).parent / "kernels"
    return worker.register(
        build_callable(
            platform,
            kernels,
            "domain_orchestration.cpp",
            [D.IN] + [D.INOUT] * 10 + [D.OUT] * 2 + [D.INOUT] + [D.SCALAR] * 2,
            [
                ("domain_producer.cpp", [D.IN, D.OUT, D.SCALAR]),
                ("domain_pull.cpp", [D.IN] * 4 + [D.INOUT, D.OUT, D.SCALAR]),
                (str(kernels.parents[1] / "shared_sram/kernels/exchange_sync.cpp"), [D.INOUT, D.SCALAR, D.SCALAR]),
            ],
        )
    )


def prepare(worker, inputs):
    if inputs.shape != (8, 128) or inputs.dtype != np.float32:
        raise ValueError("DMA exchange requires a complete FP32 [8,128] input")
    memories = tuple(worker.device_memory(worker_id=child) for child in range(4))
    binding = Binding(
        tuple(m.get_base_addr(coreid=0) for m in memories),
        tuple(tuple(m.get_base_addr(coreid=core) + 8192 for m in memories) for core in (0, 29)),
        tuple(tuple(m.get_base_addr(coreid=core) + 16384 for core in (0, 29)) for m in memories),
        tuple(tuple(m.get_base_addr(coreid=core) + 131072 for core in (0, 29)) for m in memories),
        memories[0].get_base_addr(memory="global") + 262144,
    )
    for child, memory in enumerate(memories):
        upload(worker, binding.inputs[child], inputs)
        for core in (0, 29):
            upload(worker, memory.get_base_addr(coreid=core) + 8128, np.full(544, -999, dtype=np.float32))
        for output in binding.outputs[child]:
            upload(worker, output, np.full((2, 4, 4, 160), -999, dtype=np.float32))
    upload(worker, binding.counters, np.zeros(2, dtype=np.uint64))
    return binding


def submit(worker, entry, binding, run_id, config):
    arguments = []
    for rank in range(4):
        args = TaskArgs()
        operands = [(binding.inputs[rank], (8, 128), DataType.FLOAT32, TensorArgType.INPUT)]
        operands.extend(
            (source, (4, 128), DataType.FLOAT32, TensorArgType.INOUT) for row in binding.sources for source in row
        )
        operands.extend(
            (output, (2, 4, 4, 160), DataType.FLOAT32, TensorArgType.INOUT) for output in binding.outputs[rank]
        )
        operands.extend(
            (record, (2, 4, 8), DataType.UINT64, TensorArgType.OUTPUT_EXISTING) for record in binding.observations[rank]
        )
        operands.append((binding.counters, (2,), DataType.UINT64, TensorArgType.INOUT))
        for address, shape, dtype, direction in operands:
            args.add_tensor(address.tensor(shapes=shape, dtype=dtype), direction)
        args.add_scalar(run_id)
        args.add_scalar(rank)
        arguments.append(args)

    def root(orch, _args, _config):
        orch.submit_next_level_group(entry, arguments, config, workers=list(range(4)))

    return worker.submit(root)
