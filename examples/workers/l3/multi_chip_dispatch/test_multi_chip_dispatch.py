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
import os
import select
import struct
import subprocess
import sys
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import (
    CallConfig,
    DataType,
    RuntimeEnv,
    TaskArgs,
    TaskCompletion,
    TensorArgType,
    TensorTransfer,
    _bind_host_log_session_directory,
)
from simpler.worker import Worker

from examples.workers.l4.direct_mpi_tasks.main import task_args, transfer
from simpler_setup import SceneTestLevel, scene_level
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
            WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime="tensormap_and_ringbuffer"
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

    chips = [WorkerSpec(2, device_id=int(device)) for device in st_device_ids]
    worker = Worker(
        WorkerSpec(3, children=[*chips, WorkerSpec(kind="sub")]),
        platform=st_platform,
        runtime="tensormap_and_ringbuffer",
        transport="mailbox",
        heap_ring_size=512 * 1024,
    )
    chip_handle = worker.register(build_chip_callable(st_platform))
    verify_handle = worker.register(verify, kind="sub")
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

        graph_entry = worker.register(graph, kind="orch")
        for _ in range(3):
            result.shm.buf[:4] = b"\0" * 4
            worker.run(graph_entry, config=CallConfig())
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


@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.direct_mpi
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
def test_direct_mpi_host_buffer_reuse(st_platform, st_device_ids, capsys, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _check_direct_mpi_host_buffers(
        st_platform, WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]), capsys
    )


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a5"])
@pytest.mark.direct_mpi
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.manual(["a5"])
def test_direct_mpi_a5_mapped_slices(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    shape = (N_ROWS, N_COLS)
    count = N_ROWS * N_COLS
    payload = struct.Struct(f"{count}f")
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        transport="mpi",
    ) as worker:
        chip = worker.register(build_chip_callable(st_platform))
        worker.init()
        source = worker.create_buffer(payload.size)
        result = worker.create_buffer(2 * payload.size)
        shared = source.tensor(shape, DataType.FLOAT32)
        outer = TaskArgs()
        outer.add_tensor(shared, TensorArgType.INPUT, transfer=TensorTransfer.MAP)

        def dispatch(orch, inputs, config):
            for rank in range(2):
                task = TaskArgs()
                task.add_tensor(inputs.tensor(0), TensorArgType.INPUT, transfer=TensorTransfer.MAP)
                task.add_tensor(shared, TensorArgType.INPUT)
                target = result.tensor(shape, DataType.FLOAT32, byte_offset=rank * payload.size)
                task.add_tensor(target, TensorArgType.OUTPUT_EXISTING, transfer=TensorTransfer.MAP)
                orch.submit_next_level(chip, task, config, worker=rank)

        dispatch_entry = worker.register(dispatch, kind="orch")
        for value in (2.0, 7.0):
            with source.host_view() as data:
                data[:] = payload.pack(*([value] * count))
            worker.run(dispatch_entry, outer)
            with result.host_view() as data:
                assert bytes(data) == payload.pack(*([2 * value] * count)) * 2
        for buffer in (source, result):
            worker.release_buffer(buffer)
            assert buffer.closed


@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.direct_mpi
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_direct_mpi_two_local_chips(st_platform, st_device_ids, capsys, require_mpi):
    require_mpi(native=True, default_mpich=True)
    _check_direct_mpi_host_buffers(
        st_platform,
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        capsys,
        transport="mpi",
    )


@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.direct_mpi
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
def test_direct_mpi_subworker_does_not_block_other_ranks(st_platform, st_device_ids, tmp_path, require_mpi):
    require_mpi(native=True, default_mpich=True)

    def increment(args):
        for arg in args:
            value = struct.unpack_from("<q", arg.buffer)[0]
            struct.pack_into("<q", arg.buffer, 0, value + 1)
        if args.scalar(0):
            raise ValueError("injected error after counter update")

    gate, entered = tmp_path / "gate", tmp_path / "entered"
    for path in (gate, entered):
        os.mkfifo(path)
    with (
        Worker(
            WorkerSpec(
                3,
                children=[
                    WorkerSpec(2, device_id=int(st_device_ids[0])),
                    WorkerSpec(kind="sub", name="transfer"),
                    WorkerSpec(kind="sub", name="increment"),
                ],
            ),
            transport="mpi",
            platform=st_platform,
        ) as worker,
        os.fdopen(os.open(gate, os.O_RDWR | os.O_NONBLOCK), "wb", buffering=0) as release,
        os.fdopen(os.open(entered, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0) as started,
    ):
        chip = worker.register(build_chip_callable(st_platform))
        slow = worker.child("transfer").register(transfer, kind="sub")
        fast = worker.child("increment").register(increment, kind="sub")
        worker.init()

        shared = worker.create_buffer(8)
        # A named backing exercises the copy path on the very same SUB.
        copied = worker._create_exportable_host_buffer(8)
        for counter in (shared, copied):
            with counter.host_view() as data:
                struct.pack_into("<q", data, 0, 41)

        def update(fail):
            args = TaskArgs()
            for counter in (shared, copied):
                args.add_tensor(counter.tensor((1,), DataType.INT64), TensorArgType.INOUT)
            args.add_scalar(fail)
            return args

        with pytest.raises(RuntimeError, match="injected error after counter update"):
            worker.run(
                worker.register(lambda orch, _args, _cfg: orch.submit_sub(fast, update(1), worker=1), kind="orch")
            )
        with shared.host_view() as data:
            assert struct.unpack_from("<q", data) == (42,)
            # Restore the visible write before reusing this counter.
            struct.pack_into("<q", data, 0, 41)
        with copied.host_view() as data:
            assert struct.unpack_from("<q", data) == (41,)

        shape = (N_ROWS, N_COLS)
        count = N_ROWS * N_COLS
        lhs, rhs, out = [worker.create_buffer(4 * count) for _ in range(3)]
        for buffer, value in ((lhs, 2.0), (rhs, 3.0), (out, -1.0)):
            with buffer.host_view() as data:
                data[:] = struct.pack("f", value) * count
        add = TaskArgs()
        add.add_tensor(lhs.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
        add.add_tensor(rhs.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
        add.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)

        def graph(orch, _args, config):
            blocked, cpu_done, chip_done = TaskCompletion(), TaskCompletion(), TaskCompletion()
            params = dict(result=str(tmp_path / "result"), value=3, entered=str(entered), gate=str(gate))
            orch.submit_sub(slow, task_args(params), worker=0, completion=blocked)
            try:
                assert select.select([started], [], [], 5)[0] and started.read(1) == b"x"
                orch.submit_sub(fast, update(0), worker=1, completion=cpu_done)
                orch.submit_next_level(chip, add, config, worker=0, completion=chip_done)
                assert cpu_done.wait(5)
                assert chip_done.wait(10)
                assert not blocked.done
            finally:
                release.write(b"x")
            assert blocked.wait(5)

        worker.run(worker.register(graph, kind="orch"))
        assert (tmp_path / "result").read_text() == "3"
        for counter in (shared, copied):
            with counter.host_view() as data:
                assert struct.unpack_from("<q", data) == (42,)
        with out.host_view() as data:
            assert data == struct.pack("f", 5.0) * count
        for buffer in (shared, copied, lhs, rhs, out):
            worker.release_buffer(buffer)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=build_chip_callable)
def test_direct_mpi_remote_host_buffer_reuse(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    capsys,
    require_mpi,
    network1_mpi,
):
    require_mpi(native=True, default_mpich=True)
    local_host, mpi_python = network1_mpi
    remote_host = st_network1_peer.host
    _check_direct_mpi_host_buffers(
        st_platform,
        WorkerSpec(
            3,
            host=local_host,
            children=[
                WorkerSpec(2, device_id=st_device_ids[0]),
                WorkerSpec(2, device_id=st_network1_remote_device_ids[0], host=remote_host),
            ],
        ),
        capsys,
        mpi_python_executable=mpi_python,
        startup_timeout_s=st_network1_peer.session_timeout_s,
    )


def _check_direct_mpi_host_buffers(platform, spec, capsys, **options):
    shape = (N_ROWS, N_COLS)
    count = N_ROWS * N_COLS
    payload = struct.Struct(f"{count}f")
    sentinel = payload.pack(*([-77.0] * count))

    program = build_chip_callable(platform)
    with Worker(spec, platform=platform, **options) as worker:
        chip = worker.register(program)
        worker.init()
        launch = worker._owned_mpi_launch
        assert launch is not None
        hosts = [child.host or spec.host or "127.0.0.1" for child in spec.children]
        device_ids = [child.device_id for child in spec.children]
        routes = {spec.worker_id: (spec.host, spec.device_ids[0]) for spec in launch.topology.executors}
        assert routes == dict(enumerate(zip(hosts, device_ids)))

        lhs, rhs, out = buffers = [worker.create_buffer(payload.size) for _ in range(3)]
        assert lhs.shm is not None and rhs.shm is not None and out.shm is not None
        names = [lhs.shm.name, rhs.shm.name, out.shm.name]

        def submit(orch, request, config):
            task = TaskArgs()
            task.add_tensor(lhs.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
            task.add_tensor(rhs.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
            task.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_next_level(chip, task, config, worker=request.scalar(0))

        submit_entry = worker.register(submit, kind="orch")
        for round_index in range(4):
            for target, (host, device) in routes.items():
                value = float(2 * round_index + target + 1)
                ctypes.memmove(lhs.base, payload.pack(*([value] * count)), payload.size)
                ctypes.memmove(rhs.base, payload.pack(*([3.0] * count)), payload.size)
                ctypes.memmove(out.base, sentinel, payload.size)
                request = TaskArgs()
                request.add_scalar(target)
                worker.run(submit_entry, args=request)
                assert ctypes.string_at(out.base, payload.size) == payload.pack(*([value + 3.0] * count)), (
                    round_index,
                    target,
                )
                print(f"round={round_index + 1} worker={target} host={host} device={device} golden={value + 3:g}")

        # A handle from a retired Run must still be rejected after Host Buffer binding.
        # Without the explicit edge, these tasks use no producer-owned tensor.
        producers = []

        def remember(orch, _args, config):
            task = TaskArgs()
            for index, buffer in enumerate(buffers):
                access = TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT
                task.add_tensor(buffer.tensor(shape, DataType.FLOAT32), access)
            producers.append(orch.submit_next_level(chip, task, config, worker=0))

        worker.run(worker.register(remember, kind="orch"))

        def reject_stale_dep(orch, _args, config):
            task = TaskArgs()
            for index, buffer in enumerate(buffers):
                access = TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT
                task.add_tensor(buffer.tensor(shape, DataType.FLOAT32), access)
            getattr(task, dep_method)(producers[0])
            if submit_group:
                orch.submit_next_level_group(chip, [task], config, workers=[0])
            else:
                orch.submit_next_level(chip, task, config, worker=0)

        reject_stale_dep_entry = worker.register(reject_stale_dep, kind="orch")
        for dep_method in ("add_dep", "add_dep_wait"):
            for submit_group in (False, True):
                with pytest.raises(ValueError, match="explicit dependency belongs to another run"):
                    worker.run(reject_stale_dep_entry)

        for buffer, name in zip(buffers, names):
            worker.release_buffer(buffer)
            assert buffer.closed
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name).close()
        print(f"Released and unlinked {len(buffers)} Host Buffers")

    if len(device_ids) == 2:
        _check_direct_mpi_group_after_restart(platform, spec, program, **options)

    captured = capsys.readouterr()
    assert "Worker.release_buffer(identity=" not in captured.err, captured.err
    with capsys.disabled():
        print(captured.out, end="")


def _check_direct_mpi_group_after_restart(platform, spec, program, **options):
    shape = (N_ROWS, N_COLS)
    count = N_ROWS * N_COLS
    payload = struct.Struct(f"{count}f")
    with Worker(spec, platform=platform, **options) as worker:
        chip = worker.register(program)
        worker.init()
        staging = worker.create_buffer(payload.size)
        memories = [worker.device_memory(worker_id=i) for i in range(2)]
        inputs = [memory.malloc(payload.size) for memory in memories]
        outputs = [memory.malloc(payload.size) for memory in memories]
        for target, buffer in enumerate(inputs):
            ctypes.memmove(staging.base, payload.pack(*([2.0 + target] * count)), payload.size)
            worker.copy_to(buffer, staging)

        def submit_group(orch, _args, config):
            tasks = []
            for target in (1, 0):
                task = TaskArgs()
                task.add_tensor(inputs[target].tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                task.add_tensor(staging.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                task.add_tensor(outputs[target].tensor(shape, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                tasks.append(task)
            orch.submit_next_level_group(chip, tasks, config, workers=[1, 0])

        submit_group_entry = worker.register(submit_group, kind="orch")
        for offset in (5.0, 9.0):
            ctypes.memmove(staging.base, payload.pack(*([offset] * count)), payload.size)
            worker.run(submit_group_entry)
            for target, buffer in enumerate(outputs):
                worker.copy_from(staging, buffer)
                assert ctypes.string_at(staging.base, payload.size) == payload.pack(*([offset + 2.0 + target] * count))
        for memory, source, output in zip(memories, inputs, outputs):
            memory.free(source)
            memory.free(output)
        worker.release_buffer(staging)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
def test_two_default_mpi_workers_run_independently(st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    script = (
        "import sys\n"
        "from examples.workers.l3.multi_chip_dispatch.test_multi_chip_dispatch import _check_two_mpi_workers\n"
        "_check_two_mpi_workers(*(int(device) for device in sys.argv[1:]))"
    )
    subprocess.run([sys.executable, "-c", script, *map(str, st_device_ids)], check=True, timeout=150)


def _check_two_mpi_workers(first_id, second_id):
    workers = [
        Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=first_id)]), platform="a2a3sim", collect_across_runs=True
        ),
        Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=second_id), WorkerSpec(kind="sub")]), platform="a2a3sim"
        ),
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

        return worker.submit(worker.register(graph, kind="orch"))

    try:
        handles = [worker.register(chip) for worker in workers]
        verify_handle = workers[1].register(verify_with_subworker, kind="sub")
        workers[0].init()
        workers[1].init(runtime_env=RuntimeEnv(ring_task_window=64))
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
@pytest.mark.direct_mpi
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
def test_direct_mpi_chip_dispatch(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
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
    # The fixed-size kernel consumes the first tile of a staged input larger than 1 MiB.
    large_lhs = torch.full((1024 * 1024 // (N_COLS * lhs.element_size()) + 1, N_COLS), 3.0)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device_id), WorkerSpec(kind="sub"), WorkerSpec(kind="sub")]),
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )
    chip = build_chip_callable(platform)
    first = worker.register(chip)
    second = worker.register(chip)

    def verify_shared(args):
        values = torch.frombuffer(args[0].buffer, dtype=torch.float32)
        assert bool(torch.all(values == 7.0))

    verify = worker.register(verify_shared, kind="sub")

    def fill_intermediate(args):
        torch.frombuffer(args[0].buffer, dtype=torch.float32).fill_(2.0)

    produce = worker.register(fill_intermediate, kind="sub")

    def run(handle, left, right, expected, *, no_dep=False):
        out.fill_(-77)

        def graph(orch, _args, config):
            task = TaskArgs()
            task.add_tensor(make_tensor_arg(worker, left), TensorArgType.INPUT, no_dep=no_dep)
            task.add_tensor(make_tensor_arg(worker, right), TensorArgType.INPUT, no_dep=no_dep)
            task.add_tensor(make_tensor_arg(worker, out), TensorArgType.OUTPUT_EXISTING)
            orch.submit_next_level(handle, task, config, worker=0)

        worker.run(worker.register(graph, kind="orch"))
        torch.testing.assert_close(out, torch.full_like(out, expected), rtol=0, atol=0)

    try:
        worker.init()
        assert worker._mpi_direct_worker_ids == [0]
        if platform.endswith("sim"):
            with pytest.raises(NotImplementedError, match="device_memory_info"):
                worker.device_memory_info()
        else:
            info = worker.device_memory_info()
            assert 0 <= info.free_bytes <= info.total_bytes and info.total_bytes > 0
            assert tuple(info) == (info.free_bytes, info.total_bytes)
        run(first, lhs, rhs, 7)
        run(first, lhs, lhs, 4, no_dep=True)
        worker.unregister(first)
        run(second, lhs, rhs, 7)

        def read_shared(orch, _args, _cfg):
            check = TaskArgs()
            check.add_tensor(make_tensor_arg(worker, out))
            orch.submit_sub(verify, check)
            orch.submit_sub_group(verify, [check, check])

        worker.run(worker.register(read_shared, kind="orch"))

        def use_heap_intermediate(orch, _args, config):
            shared = worker.alloc_shared_tensor(shape, DataType.FLOAT32).tensor(shape, DataType.FLOAT32)
            producer = TaskArgs()
            producer.add_tensor(shared, TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(produce, producer)
            consumer = TaskArgs()
            consumer.add_tensor(shared, TensorArgType.INPUT)
            consumer.add_tensor(make_tensor_arg(worker, rhs), TensorArgType.INPUT)
            consumer.add_tensor(make_tensor_arg(worker, out), TensorArgType.OUTPUT_EXISTING)
            orch.submit_next_level(second, consumer, config, worker=0)

        out.fill_(-77)
        worker.run(worker.register(use_heap_intermediate, kind="orch"))
        torch.testing.assert_close(out, torch.full_like(out, 7), rtol=0, atol=0)

        private_input = torch.full(shape, 7.0)

        def read_private(orch, _args, _cfg):
            private = TaskArgs()
            private.add_tensor(make_tensor_arg(worker, private_input), TensorArgType.INPUT)
            orch.submit_sub(verify, private)

        worker.run(worker.register(read_private, kind="orch"))

        run(second, large_lhs, rhs, 8)
        run(second, lhs, rhs, 7)
        worker.unregister(second)
        run(worker.register(chip), lhs, rhs, 7)
    finally:
        worker.close()
