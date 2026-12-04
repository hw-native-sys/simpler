# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware ST for examples/workers/l3/multi_chip_dispatch."""

import ctypes
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import _task_interface
import pytest
from simpler.mpi_direct_supervisor import _detect_launcher_family
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType, _bind_host_log_session_directory
from simpler.worker import Worker

from simpler_setup.torch_interop import make_tensor_arg

from .main import N_COLS, N_ROWS, build_chip_callable


@pytest.mark.platforms(["a2a3sim", "a2a3", "a5sim", "a5"])
@pytest.mark.manual(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_multi_chip_dispatch(st_platform, st_device_ids):
    # This example exercises fork-inherited tensors, so it needs a fresh process.
    script = (
        "import runpy, sys\n"
        "run = runpy.run_path(sys.argv[1])['run']\n"
        "sys.exit(run(sys.argv[2], [int(device) for device in sys.argv[3:]]))"
    )
    subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).with_name("main.py")), st_platform, *map(str, st_device_ids)],
        check=True,
    )


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a2a3sim", "a5sim", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_exec_chips_compute_from_heap_slices(monkeypatch, st_platform, st_device_ids):
    if st_platform != "a5":
        monkeypatch.setattr(Worker, "_uses_exec_chip", lambda _worker: True)
        _check_exec_heap_slices(st_platform, st_device_ids)
        return

    for _ in range(3):
        direct = Worker(
            level=2, platform=st_platform, runtime="tensormap_and_ringbuffer", device_id=int(st_device_ids[0])
        )
        try:
            direct.init()
        finally:
            direct.close()
        _check_exec_heap_slices(st_platform, st_device_ids)


def _check_exec_heap_slices(st_platform, st_device_ids):
    count = N_ROWS * N_COLS
    inputs = [struct.pack(f"{count}f", *(float(i + offset) for i in range(count))) for offset in (0, 3, 7)]
    expected = [struct.pack(f"{count}f", *(float(2 * i + offset) for i in range(count))) for offset in (3, 7)]
    guard = b"\xa5" * 64

    def verify(args):
        assert bytes(args[0].buffer) == expected[0]
        assert bytes(args[1].buffer) == expected[1]
        assert bytes(args[2].buffer) == bytes(args[3].buffer) == guard
        struct.pack_into("i", args[4].buffer, 0, 1)

    worker = Worker(
        level=3,
        platform=st_platform,
        runtime="tensormap_and_ringbuffer",
        device_ids=[int(device) for device in st_device_ids],
        num_sub_workers=1,
        l2_transport="mailbox",
        heap_ring_size=512 * 1024,
    )
    chip_handle = worker.register(build_chip_callable(st_platform))
    verify_handle = worker.register(verify)
    pids = []
    try:
        worker.init()
        pids = list(worker._chip_pids) + list(worker._sub_pids)
        result = worker.create_buffer(4)
        assert result.shm is not None and result.shm.buf is not None

        def graph(orch, _args, config):
            before = orch.alloc((16,), DataType.FLOAT32)
            a, b0, b1, out0, out1 = [orch.alloc((N_ROWS, N_COLS), DataType.FLOAT32) for _ in range(5)]
            after = orch.alloc((16,), DataType.FLOAT32)
            for slab in (before, after):
                ctypes.memmove(slab.base, guard, len(guard))
            for slab, payload in zip((a, b0, b1), inputs):
                ctypes.memmove(slab.base, payload, len(payload))
            for index, (b, output) in enumerate(zip((b0, b1), (out0, out1))):
                assert int.from_bytes(output.body[8:16], "little") > 0
                ctypes.memset(output.base, 0, output.nbytes)
                args = TaskArgs()
                args.add_tensor(a.tensor((N_ROWS, N_COLS), DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(b.tensor((N_ROWS, N_COLS), DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(output.tensor((N_ROWS, N_COLS), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                orch.submit_next_level(chip_handle, args, config, worker=index)
            args = TaskArgs()
            for slab in (out0, out1, before, after):
                args.add_tensor(slab.tensor((slab.nbytes // 4,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(result.tensor((1,), DataType.INT32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(verify_handle, args)

        for _ in range(3):
            result.shm.buf[:4] = b"\0" * 4
            worker.run(graph, config=CallConfig())
            assert struct.unpack_from("i", result.shm.buf)[0] == 1
    finally:
        worker.close()
    assert len(pids) == 3
    directory = Path(_bind_host_log_session_directory())
    for pid in pids[:2]:
        assert "name=chip.run " in (directory / f"host.{pid}.log").read_text()
    for pid in pids:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


_MPI_DISPATCH_SKIP = "standalone Direct MPI requires Linux, native MPICH and mpi4py"


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_two_default_mpi_workers_run_independently(st_device_ids):
    mpirun = shutil.which("mpirun")
    if (
        sys.platform != "linux"
        or mpirun is None
        or not hasattr(_task_interface, "_MpiDirectProgress")
        or importlib.util.find_spec("mpi4py") is None
        or _detect_launcher_family(mpirun) != "mpich"
    ):
        pytest.skip(_MPI_DISPATCH_SKIP)
    script = (
        "import sys\n"
        "from examples.workers.l3.multi_chip_dispatch.test_multi_chip_dispatch import _check_two_mpi_workers\n"
        "_check_two_mpi_workers(*(int(device) for device in sys.argv[1:]))"
    )
    subprocess.run([sys.executable, "-c", script, *map(str, st_device_ids)], check=True, timeout=150)


def _check_two_mpi_workers(first_id, second_id):
    workers = [
        Worker(level=3, platform="a2a3sim", device_ids=[first_id], collect_across_runs=True),
        Worker(level=3, platform="a2a3sim", device_ids=[second_id], num_sub_workers=1),
    ]
    shape = (N_ROWS, N_COLS)
    payload = struct.Struct(f"<{N_ROWS * N_COLS}f")
    expected_subworker_output = payload.pack(*([11.0] * (N_ROWS * N_COLS)))
    chip = build_chip_callable("a2a3sim")

    def verify_with_subworker(args):
        assert bytes(args[0].buffer) == expected_subworker_output

    def submit(worker, handle, values, verify=None):
        def graph(orch, _args, config):
            task = TaskArgs()
            for index, buffer in enumerate(values):
                access = TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT
                task.add_tensor(buffer.tensor(shape, DataType.FLOAT32), access)
            orch.submit_next_level(handle, task, config, worker=0)
            if verify is not None:
                check = TaskArgs()
                check.add_tensor(values[-1].tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                orch.submit_sub(verify, check)

        return worker.submit(graph)

    try:
        handles = [worker.register(chip) for worker in workers]
        verify_handle = workers[1].register(verify_with_subworker)
        workers[0].init()
        workers[1].init(prewarm_config=CallConfig())
        assert all(worker._mpi_direct_worker_ids == [0] and not worker._chip_pids for worker in workers)
        launch = workers[0]._owned_mpi_launch
        assert launch is not None and launch.topology.executors[0].collect_across_runs
        buffers = []
        for worker, rhs in zip(workers, (5.0, 9.0)):
            values = [worker.create_buffer(payload.size) for _ in range(3)]
            for buffer, value in zip(values, (2.0, rhs, 0.0)):
                ctypes.memmove(buffer.base, payload.pack(*([value] * (N_ROWS * N_COLS))), payload.size)
            buffers.append(values)
        runs = [submit(worker, handle, values) for worker, handle, values in zip(workers, handles, buffers)]
        for run in runs:
            run.wait()
        for values, expected in zip(buffers, (7.0, 11.0)):
            assert payload.unpack(ctypes.string_at(values[-1].base, payload.size)) == (expected,) * (N_ROWS * N_COLS)
        with pytest.raises(RuntimeError, match="no remaining budget"):
            workers[0].flush_diagnostics(timeout=0)
        workers[0].flush_diagnostics(timeout=5)
        workers[0].close()
        ctypes.memset(buffers[1][-1].base, 0, payload.size)
        submit(workers[1], handles[1], buffers[1], verify_handle).wait()
    finally:
        for worker in reversed(workers):
            worker.close()


@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.coverage_skip(platforms=["a2a3"], reason=_MPI_DISPATCH_SKIP)
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
def test_direct_mpi_chip_dispatch(st_platform, st_device_ids):
    mpirun = shutil.which("mpirun")
    if (
        sys.platform != "linux"
        or mpirun is None
        or not hasattr(_task_interface, "_MpiDirectProgress")
        or importlib.util.find_spec("mpi4py") is None
        or _detect_launcher_family(mpirun) != "mpich"
    ):
        pytest.skip(_MPI_DISPATCH_SKIP)
    script = (
        "import sys\n"
        "from examples.workers.l3.multi_chip_dispatch.test_multi_chip_dispatch import _check_direct_mpi_chip_dispatch\n"
        "_check_direct_mpi_chip_dispatch(sys.argv[1], int(sys.argv[2]))"
    )
    subprocess.run(
        [sys.executable, "-c", script, st_platform, str(st_device_ids[0])],
        cwd=Path(__file__).resolve().parents[4],
        check=True,
        timeout=120,
    )


def _check_direct_mpi_chip_dispatch(platform, device_id):
    import torch  # noqa: PLC0415 -- the example configures the process before loading torch

    shape = (N_ROWS, N_COLS)
    lhs = torch.full(shape, 2.0).share_memory_()
    rhs = torch.full(shape, 5.0).share_memory_()
    out = torch.full(shape, -77.0).share_memory_()
    oversized = torch.empty(1024 * 1024 // lhs.element_size() + 1)
    worker = Worker(
        level=3,
        platform=platform,
        runtime="tensormap_and_ringbuffer",
        controller_host="127.0.0.1",
        device_ids=[device_id],
    )
    chip = build_chip_callable(platform)
    first = worker.register(chip)
    second = worker.register(chip)

    def run(handle, left, right, expected, tag=TensorArgType.INPUT):
        out.fill_(-77)

        def graph(orch, _args, config):
            task = TaskArgs()
            task.add_tensor(make_tensor_arg(worker, left), tag)
            task.add_tensor(make_tensor_arg(worker, right), tag)
            task.add_tensor(make_tensor_arg(worker, out))
            orch.submit_next_level(handle, task, config, worker=0)

        worker.run(graph)
        torch.testing.assert_close(out, torch.full_like(out, expected), rtol=0, atol=0)

    try:
        worker.init()
        run(first, lhs, rhs, 7)
        run(first, lhs, lhs, 4, tag=TensorArgType.NO_DEP)
        worker.unregister(first)
        run(second, lhs, rhs, 7)

        def reject(orch, _args, config):
            task = TaskArgs()
            task.add_tensor(make_tensor_arg(worker, oversized), TensorArgType.INPUT)
            orch.submit_next_level(second, task, config, worker=0)

        with pytest.raises(ValueError, match="exceeds the inline byte limit"):
            worker.run(reject)
        run(second, lhs, rhs, 7)
        worker.unregister(second)
        run(worker.register(chip), lhs, rhs, 7)
    finally:
        worker.close()
