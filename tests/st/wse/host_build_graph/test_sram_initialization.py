# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native consumption of SRAM prepared on single-Device WSE Cores."""

import os
import selectors
import struct
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]


def copy_in(worker, address, value):
    host = worker.create_buffer(value.nbytes)
    try:
        host.host_view()[:] = value.tobytes()
        worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)


def copy_out(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def prepare_copy(binding, frame, child, device, core, offset, report_fd, gate_fd):
    source, zero, target = frame + offset, frame + offset + 512, frame + 1280
    data = (np.arange(128, dtype=np.float32) + 1000 * device + core).tobytes()
    view = binding.view(source.tensor((128,), DataType.FLOAT32), child=child, core=core, address=source)
    assert (view.device, view.core, view.base) == (device, core, source.base)
    binding.input(view, data=data)
    binding.workspace(zero.tensor((7,), DataType.UINT8), child=child, core=core, address=zero, data=0)
    out = binding.output(target.tensor((128,), DataType.FLOAT32), child=child, core=core, address=target)

    args = TaskArgs()
    args.add_tensor(view.tensor, TensorArgType.INPUT)
    args.add_tensor(out.tensor, TensorArgType.INOUT)
    # The native copy uses Core 6 for stages 2/3 and Core 2 otherwise.
    stage = 3 if view.core == 6 else 0
    for scalar in (report_fd, gate_fd, stage):
        args.add_scalar(scalar)
    expected = bytearray([0xA5] * 2048)
    expected[offset : offset + 519] = data + bytes(7)
    return (view.child, args), (frame, expected, data)


@pytest.mark.device_count(1)
def test_resident_weights_across_core_boundaries(st_device_ids, st_platform):
    cores = (0, 29, 30, 59, 60, 89, 90, 119)
    # One FP32 tile from vector_example, with guard bytes around each field.
    shape = (128, 128)
    values = np.arange(np.prod(shape), dtype=np.float32) % 17
    size = values.nbytes
    stride = size + 1024
    sentinel = np.full(3 * stride, 0xA5, dtype=np.uint8)
    sig = [D.IN, D.IN, D.INOUT]
    with Worker(
        WorkerSpec(2, device_id=st_device_ids[0]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent,
                "local_sram/kernels/resident_mul_orch.cpp",
                [*sig, D.SCALAR],
                [("vector_example/kernels/aiv/kernel_mul.cpp", sig)],
            )
        )
        worker.init()
        memory = worker.device_memory()

        def allocate():
            frames = memory.alloc_local(cores, shape=sentinel.shape, dtype=DataType.UINT8)
            for frame in frames:
                copy_in(worker, frame, sentinel)
            return frames

        def step(frames, index, upload):
            with patch.object(worker, "copy_to", wraps=worker.copy_to) as copies:
                locations, images = run_step(frames, index, upload)
            for _, _, _, base in locations:
                uploaded = 0
                for call in copies.call_args_list:
                    start = call.args[0].base + call.kwargs.get("dst_offset", 0)
                    end = start + call.kwargs["nbytes"]
                    uploaded += max(0, min(base + size, end) - max(base, start))
                assert uploaded == (size if upload else 0)
            return locations, images

        def run_step(frames, index, upload):
            tasks, expected, locations = [], [], []
            activation = values + index
            with SramBinding(worker) as batch:
                for rank, (core, frame) in enumerate(zip(cores, frames, strict=True)):
                    offset = 64 * (rank + 1)
                    weight = values + core + 1
                    w, x, y = (frame + offset + i * stride for i in range(3))
                    operand = batch.input(
                        w.tensor(shape, DataType.FLOAT32),
                        child=0,
                        core=core,
                        address=w,
                        data=weight.tobytes() if upload else None,
                    )
                    locations.append((operand.device, operand.core, operand.tensor.buffer.identity, operand.base))
                    assert locations[-1] == (st_device_ids[0], core, frame.identity, w.base)
                    source = batch.input(
                        x.tensor(shape, DataType.FLOAT32), child=0, core=core, address=x, data=activation.tobytes()
                    )
                    target = batch.output(y.tensor(shape, DataType.FLOAT32), child=0, core=core, address=y)
                    args = TaskArgs()
                    args.add_tensor(operand.tensor, TensorArgType.INPUT)
                    args.add_tensor(source.tensor, TensorArgType.INPUT)
                    args.add_tensor(target.tensor, TensorArgType.INOUT)
                    args.add_scalar(core)
                    tasks.append(args)
                    image = bytearray(sentinel)
                    for i, field in enumerate((weight, activation, weight * activation)):
                        start = offset + i * stride
                        image[start : start + size] = field.tobytes()
                    expected.append(image)

            for args in tasks:
                batch.wait(batch.launch(entry, args), timeout=60)
            batch.close()
            images = [copy_out(worker, frame, sentinel.size) for frame in frames]
            assert images == expected
            return locations, images

        resident = allocate()
        locations, _ = step(resident, 0, True)
        for index in (1, 2):
            current, actual = step(resident, index, False)
            assert current == locations
            fresh = allocate()
            _, reference = step(fresh, index, True)
            assert actual == reference
            memory.free_local(fresh)
        memory.free_local(resident)


@pytest.mark.device_count(1)
def test_direct_sram_wait_and_replay(st_device_ids, st_platform):
    with ExitStack() as stack:
        report, gate = os.pipe(), os.pipe()
        for fd in report + gate:
            stack.callback(os.close, fd)
        device = st_device_ids[0]
        worker = Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph")
        stack.callback(worker.close)
        signature = [D.IN, D.INOUT] + [D.SCALAR] * 3
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "local_sram/kernels",
                "reuse_orchestration.cpp",
                signature,
                [("reuse_copy.cpp", signature)],
            )
        )
        worker.init()
        memory = worker.device_memory()
        frame = memory.alloc_local([2], shape=(2048,), dtype=DataType.UINT8)[0]
        with SramBinding(worker) as batch:
            batch.callback(memory.free_local, [frame])
            (_, args), (_, _, payload) = prepare_copy(batch, frame, 0, device, 2, 64, report[1], gate[0])
        previous = None
        for _ in range(2):
            run = batch.launch(entry, args)
            try:
                with selectors.DefaultSelector() as poller:
                    poller.register(report[0], selectors.EVENT_READ)
                    assert poller.select(30)
                assert struct.unpack("<IIQ", os.read(report[0], 16))[0] == 1
                with pytest.raises(TimeoutError):
                    batch.wait(run, timeout=0)
                if previous is not None:
                    with pytest.raises(ValueError):
                        batch.wait(previous)
                with pytest.raises(RuntimeError):
                    batch.close()
                with pytest.raises(RuntimeError):
                    batch.launch(entry, args)
                with pytest.raises(RuntimeError, match="in-flight"):
                    memory.free_local([frame])
            finally:
                os.write(gate[1], b"G")
                batch.wait(run, timeout=90)
            assert struct.unpack("<IIQ", os.read(report[0], 16))[0] == 2
            batch.wait(run)
            previous = run
            assert copy_out(worker, frame, 2048)[1280:1792] == payload
        batch.close()
