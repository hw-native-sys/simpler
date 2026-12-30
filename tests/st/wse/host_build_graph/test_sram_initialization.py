# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native consumption of SRAM prepared on permuted Devices and Cores."""

import inspect
import os
import selectors
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding, exclusive

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sync.reuse_program import copy_in, copy_out

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]


def prepare_copy(binding, frame, child, device, core, offset, report_fd, gate_fd):
    source, zero, target = frame + offset, frame + offset + 512, frame + 1280
    data = (np.arange(128, dtype=np.float32) + np.float32(1000 * device + core)).tobytes()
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
    for scalar in (report_fd, gate_fd, stage, 0):
        args.add_scalar(scalar)
    expected = bytearray([0xA5] * 2048)
    expected[offset : offset + 519] = data + bytes(7)
    return (view.child, args), (frame, expected, data)


@pytest.fixture
def native_reader(st_device_ids, st_platform):
    devices = [st_device_ids[i] for i in (3, 0, 2, 1)]
    with ExitStack() as stack:
        report, gate = os.pipe(), os.pipe()
        for fd in report + gate:
            stack.callback(os.close, fd)

        worker = Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
            platform=st_platform,
            runtime="host_build_graph",
        )
        stack.callback(worker.close)
        signature = [D.IN, D.INOUT] + [D.SCALAR] * 4
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "shared_sync/kernels",
                "reuse_orchestration.cpp",
                signature,
                [("reuse_copy.cpp", signature)],
            )
        )
        worker.init()
        yield worker, entry, devices, report, gate


def wait_for_reader(fd):
    with selectors.DefaultSelector() as poller:
        poller.register(fd, selectors.EVENT_READ)
        assert poller.select(30), "native reader never reached its gate"
    assert struct.unpack("<IIQ", os.read(fd, 16))[0] == 1


@pytest.mark.device_count(4, aligned=True)
@pytest.mark.parametrize("boundary", ["cancel", "publish", "return"])
def test_interrupted_submission_keeps_reader_resources(native_reader, boundary):
    worker, entry, devices, report, gate = native_reader
    released = []
    with SramBinding(worker) as binding:
        frame = worker.device_memory(worker_id=0).alloc_local([2], shape=(2048,), dtype=DataType.UINT8)[0]
        (child, task), _ = prepare_copy(binding, frame, 0, devices[0], 2, 64, report[1], gate[0])
        binding.callback(released.append, "reader")

    def dispatch(orch, _args, config):
        orch.submit_next_level(entry, task, config, worker=child)
        wait_for_reader(report[0])
        if boundary == "cancel":
            wait.side_effect = KeyboardInterrupt
            raise ValueError("graph failed after dispatch")

    def interrupt_handoff():
        statement = 'self._state = "running"' if boundary == "publish" else "return self._run"
        source, start = inspect.getsourcelines(SramBinding.launch)
        target = next(i for i, line in enumerate(source, start) if line.strip() == statement)

        def trace(frame, event, arg):
            if frame.f_code is SramBinding.launch.__code__ and event == "line" and frame.f_lineno == target:
                raise KeyboardInterrupt
            return trace

        previous = sys.gettrace()
        try:
            sys.settrace(trace)
            binding.launch(dispatch)
        finally:
            sys.settrace(previous)

    try:
        with patch.object(worker, "_wait_run_handle", wraps=worker._wait_run_handle) as wait:
            with pytest.raises(KeyboardInterrupt):
                if boundary == "cancel":
                    binding.launch(dispatch)
                else:
                    interrupt_handoff()
            wait.side_effect = KeyboardInterrupt
            with pytest.raises(KeyboardInterrupt):
                binding.close()
        assert released == []
        with pytest.raises(RuntimeError), exclusive(worker):
            pytest.fail("Worker available with an outstanding reader")
    finally:
        os.write(gate[1], b"G")
        binding.close()
    binding.close()
    assert released == ["reader"]
    with exclusive(worker):
        worker.device_memory(worker_id=0).free_local([frame])


@pytest.mark.device_count(4, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
def test_prepared_sram_reaches_native_consumers(native_reader):
    worker, entry, devices, report, gate = native_reader
    memories = [worker.device_memory(worker_id=i) for i in range(4)]
    # The first query comes from a peer. The physical owner is still child 0.
    peer = memories[1].get_base_addr(coreid=6, deviceid=devices[0])

    with pytest.raises(ValueError), SramBinding(worker) as invalid:
        invalid.input(peer.tensor((1,), DataType.UINT8), child=1, core=6)
    tasks, outputs = [], []
    with patch.object(worker, "submit", wraps=worker.submit) as submits:
        with SramBinding(worker) as binding:
            for child, device in enumerate(devices):
                cores = (6, 2) if child % 2 == 0 else (2, 6)
                frames = memories[child].alloc_local(cores, shape=(2048,), dtype=DataType.UINT8)
                for core, frame in zip(cores, frames, strict=True):
                    if child == 0 and core == 6:
                        assert frame.base == peer.base
                    copy_in(worker, frame, np.full(2048, 0xA5, dtype=np.uint8))
                    task, output = prepare_copy(
                        binding, frame, child, device, core, 64 * (len(tasks) + 1), report[1], gate[0]
                    )
                    tasks.append(task)
                    outputs.append(output)

        submits.assert_not_called()
        for frame, expected, _ in outputs:
            assert copy_out(worker, frame, 2048) == expected

        def root(orch, _args, config):
            for child, args in tasks:
                orch.submit_next_level(entry, args, config, worker=child)

        with ThreadPoolExecutor(1) as pool:
            handle = pool.submit(binding.launch, root).result(timeout=30)
        try:
            wait_for_reader(report[0])
            with pytest.raises(TimeoutError):
                handle.wait(timeout=0)
            assert not handle.finalized
            with pytest.raises(RuntimeError):
                binding.close()
            with pytest.raises(RuntimeError):
                binding.launch(root)
            with pytest.raises(RuntimeError), exclusive(worker):
                pytest.fail("Worker available before cleanup")
            with pytest.raises(RuntimeError, match="in-flight"):
                memories[0].free_local([outputs[0][0]])
        finally:
            os.write(gate[1], b"G" * len(tasks))
            handle.wait(timeout=90)
        submits.assert_called_once()

    with exclusive(worker):
        for frame, expected, payload in outputs:
            expected[1280:1792] = payload
            assert copy_out(worker, frame, 2048) == expected
    binding.close()


@pytest.mark.device_count(1)
def test_resident_weights_across_core_boundaries(st_device_ids, st_platform):
    cores = (0, 35, 36, 71, 72, 107, 108, 143)
    # One FP32 tile from vector_example, with guard bytes around each field.
    shape = (128, 128)
    values = np.arange(np.prod(shape), dtype=np.float32) % 17
    size = values.nbytes
    stride = size + 1024
    sentinel = np.full(3 * stride, 0xA5, dtype=np.uint8)
    sig = [D.IN, D.IN, D.INOUT]
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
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
        memory = worker.device_memory(worker_id=0)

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

            def root(orch, _args, config):
                for args in tasks:
                    orch.submit_next_level(entry, args, config, worker=0)

            batch.launch(root).wait(timeout=60)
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
        signature = [D.IN, D.INOUT] + [D.SCALAR] * 4
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "shared_sync/kernels",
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
