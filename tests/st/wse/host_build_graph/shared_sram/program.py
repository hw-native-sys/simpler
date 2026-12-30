# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host preparation and one root submission for the two-round SRAM exchange."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable


@dataclass(frozen=True)
class Binding:
    inputs: tuple[tuple[FixedMemoryAddress, ...], ...]
    inboxes: tuple[FixedMemoryAddress, ...]
    gm: FixedMemoryAddress
    results: tuple[FixedMemoryAddress, ...]
    observations: tuple[FixedMemoryAddress, ...]
    counters: FixedMemoryAddress


def register(worker, platform):
    """Compile and register the complete native graph on the caller-owned Worker."""
    callable_ = build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN] * 2 + [D.INOUT] * 5 + [D.OUT] * 2 + [D.INOUT] + [D.SCALAR] * 2,
        [
            ("producer.cpp", [D.IN] + [D.OUT] * 5 + [D.SCALAR]),
            ("exchange.cpp", [D.IN] * 9 + [D.OUT] * 2),
            ("exchange_sync.cpp", [D.INOUT, D.SCALAR, D.SCALAR]),
        ],
    )
    return worker.register(callable_)


def upload(worker, address, data):
    """Upload Host bytes to the selected native window without running a kernel."""
    buffer = worker.create_buffer(data.nbytes)
    try:
        buffer.shm.buf[: buffer.nbytes] = data.tobytes()
        worker.copy_to(address, buffer)
    finally:
        worker.release_buffer(buffer)


def prepare(worker, inputs):
    """Bind fixed sample storage and upload the two halves of an FP32 [8,128] input locally.

    The caller initializes a four-Device Worker with the 30-Core profile. Window
    offsets reserve disjoint sample regions; computation views are made in C++.
    Preparing a binding initializes its two counters once, before any submission.
    """
    if inputs.shape != (8, 128) or inputs.dtype != np.float32:
        raise ValueError("SRAM exchange input must be an FP32 array of shape (8, 128)")
    memories = [worker.device_memory(worker_id=i) for i in range(4)]
    binding = Binding(
        inputs=tuple(tuple(m.get_base_addr(coreid=core) + 135168 for core in (0, 29)) for m in memories),
        inboxes=tuple(m.get_base_addr(coreid=29) for m in memories),
        gm=memories[0].get_base_addr(memory="global") + 8192,
        results=tuple(m.get_base_addr(coreid=29) + 16384 for m in memories),
        observations=tuple(m.get_base_addr(coreid=29) + 131072 for m in memories),
        counters=memories[0].get_base_addr(memory="global") + 262144,
    )
    first, second = np.split(inputs, 2)
    for core0, core29 in binding.inputs:
        upload(worker, core0, first)
        upload(worker, core29, second)
    upload(worker, binding.counters, np.zeros(2, dtype=np.uint64))
    return binding


def submit(worker, entry, binding, *, run_id, config):
    """Return the root handle without waiting; both exchange rounds execute in C++.

    Reuse a binding with consecutive run IDs starting at zero, after the previous
    handle completes. This preserves the monotonic ready/consumed counter epochs.
    """
    arguments = []
    for rank in range(4):
        args = TaskArgs()
        for part in binding.inputs[rank]:
            args.add_tensor(part.tensor(shapes=(4, 128), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        for inbox in binding.inboxes:
            args.add_tensor(inbox.tensor(shapes=(2, 4, 4, 128), dtype=DataType.FLOAT32), TensorArgType.INOUT)
        args.add_tensor(binding.gm.tensor(shapes=(2, 4, 4, 128), dtype=DataType.FLOAT32), TensorArgType.INOUT)
        args.add_tensor(
            binding.results[rank].tensor(shapes=(2, 12, 4, 128), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING
        )
        args.add_tensor(
            binding.observations[rank].tensor(shapes=(2, 4, 10), dtype=DataType.UINT64), TensorArgType.OUTPUT_EXISTING
        )
        args.add_tensor(binding.counters.tensor(shapes=(2,), dtype=DataType.UINT64), TensorArgType.INOUT)
        args.add_scalar(run_id)
        args.add_scalar(rank)
        arguments.append(args)

    def launch(orch, _args, _config):
        orch.submit_next_level_group(entry, arguments, config, workers=list(range(4)))

    return worker.submit(worker.register(launch, kind="orch"))


def register_copy(worker, platform):
    return worker.register(
        build_callable(
            platform,
            Path(__file__).parent / "kernels",
            "hold_orch.cpp",
            [D.IN, D.OUT] + [D.SCALAR] * 3,
            [("hold.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR])],
        )
    )


def copy_args(source, destination, core, count=128, *, arrival=-1, gate=-1):
    args = TaskArgs()
    args.add_tensor(source.tensor(shapes=(count,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
    args.add_tensor(destination.tensor(shapes=(count,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    for value in (arrival, gate, core):
        args.add_scalar(value)
    return args
