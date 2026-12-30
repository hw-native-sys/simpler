# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare complete tensors and submit one single-Device producer/consumer launch."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable


@dataclass(frozen=True)
class Binding:
    inputs: object
    payload: object
    outputs: object
    observations: tuple


def register(worker):
    orch_kinds = [D.INOUT] * 5 + [D.SCALAR] * 2
    kernel_kinds = [D.INOUT] * 4 + [D.SCALAR] * 4
    return worker.register(
        build_callable(
            "wsesim",
            Path(__file__).parent / "kernels",
            "orchestration.cpp",
            orch_kinds,
            [("exchange.cpp", kernel_kinds)],
        )
    )


def prepare(worker, inputs):
    memory = worker.device_memory()
    source = memory.alloc_local((2,), shape=(2, 128), dtype=DataType.FLOAT32)[0]
    # The producer pushes into the consumer's landing buffer; a consumer pull is rejected.
    payload = memory.alloc_local((6,), shape=(128,), dtype=DataType.FLOAT32)[0]
    output = memory.alloc_local((6,), shape=(2, 128), dtype=DataType.FLOAT32)[0]
    observations = (
        memory.alloc_local((2,), shape=(7,), dtype=DataType.UINT64)[0],
        memory.alloc_local((6,), shape=(7,), dtype=DataType.UINT64)[0],
    )
    host = worker.create_buffer(inputs.nbytes)
    try:
        host.host_view()[:] = inputs.tobytes()
        worker.copy_to(source, host)
    finally:
        worker.release_buffer(host)
    return Binding(source, payload, output, observations)


def submit(worker, entry, binding, *, epoch, config, invalid=0):
    args = TaskArgs()
    for address, shape, dtype in (
        (binding.inputs, (2, 128), DataType.FLOAT32),
        (binding.payload, (128,), DataType.FLOAT32),
        (binding.outputs, (2, 128), DataType.FLOAT32),
        (binding.observations[0], (7,), DataType.UINT64),
        (binding.observations[1], (7,), DataType.UINT64),
    ):
        args.add_tensor(address.tensor(shapes=shape, dtype=dtype), TensorArgType.INOUT)
    args.add_scalar(epoch)
    args.add_scalar(invalid)
    return worker.submit(entry, args, config)
