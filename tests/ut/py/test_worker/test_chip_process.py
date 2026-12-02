# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Direct MPI host rank registration, tensor access and error propagation."""

import gc
import socket
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from simpler import Worker
from simpler.callable_identity import build_python_import_descriptor, compute_callable_hashid, hashid_to_digest
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle, _Lifecycle

from test_worker._mpi_app import run_mpi_app


def imported(args):
    args[0].buffer[0] += args.scalar(0)


def failing(_args):
    raise ValueError("expected SUB failure marker")


def mpi_sub_registration_application():
    worker = Worker.current()
    stage = worker.create_buffer(4)
    with stage.host_view() as v:
        v[:] = b"\x7e\x03\x00\x7f"
    args = TaskArgs()
    args.add_tensor(stage.tensor((1,), DataType.UINT8, byte_offset=1), TensorArgType.INOUT)
    args.add_scalar(4)
    counter = 3

    def update(values):
        values[0].buffer[0] += counter

    handles = [worker.register(update), worker.register(update)]

    def run_sub(h):
        worker.run(lambda orch, _args, _cfg: orch.submit_sub(h, args))

    run_sub(handles[0])
    worker.unregister(handles[0])
    run_sub(handles[1])
    worker.unregister(handles[1])
    with pytest.raises(KeyError, match="not live"):
        run_sub(handles[0])
    target = "test_chip_process:imported"
    digest = hashid_to_digest(compute_callable_hashid(build_python_import_descriptor(*target.split(":"))))
    h = worker._register_child_python_import(target, digest=digest)
    run_sub(h)
    worker.unregister(h)
    with stage.host_view() as v:
        assert bytes(v) == b"\x7e\x0d\x00\x7f", bytes(v)
    err = worker.register(failing)
    try:
        run_sub(err)
    except RuntimeError as exc:
        assert "sub_worker: ValueError: expected SUB failure marker" in str(exc), str(exc)
    else:
        raise AssertionError("missing remote SUB failure")
    worker.unregister(err)
    worker.release_buffer(stage)
    print(
        "SUB import + repeated cloudpickle registration, offset output/guards, explicit exception checks passed",
        flush=True,
    )


def mpi_sub_scopes_and_allocations():
    worker = Worker.current()
    results = worker.create_buffer(2)

    def write_shared(args):
        assert len(args) == args.tensor_count() == 1
        assert tuple(args[0].shapes) == (4,)
        assert args.scalar_count() == 1 and args.scalar(0) == 42
        args[0].buffer[0] = args.scalar(0)

    def consume_shared(args):
        assert len(args) == 2 and args[0].buffer[0] == 42
        args[1].buffer[0] += 1

    def empty_task(args):
        assert args.tensor_count() == args.scalar_count() == 0

    def count(args):
        args[0].buffer[0] += 1

    writer, reader, empty, counter = map(worker.register, (write_shared, consume_shared, empty_task, count))
    counts = TaskArgs()
    counts.add_tensor(results.tensor((1,), DataType.UINT8, byte_offset=1), TensorArgType.INOUT)

    def graph(orch, _args, _cfg):
        assert orch.submit_sub(empty) is None
        orch.scope_begin()
        orch.scope_end()
        with orch.scope():
            for allocate in (orch.alloc, worker.alloc_shared_tensor):
                empty_buffer = allocate((0,), DataType.FLOAT32)
                assert empty_buffer.nbytes == empty_buffer.base == 0
                with pytest.raises(ValueError):
                    allocate((1073741823, 1073741825, 16), DataType.UINT8)
            unused = orch.alloc((16,), DataType.FLOAT32)
            assert unused.nbytes == 64 and unused.base != 0
            heap = orch.alloc((4,), DataType.UINT8)
            tensor = heap.tensor((4,), DataType.UINT8)
            write = TaskArgs()
            write.add_tensor(tensor, TensorArgType.INOUT)
            write.add_scalar(42)
            read = TaskArgs()
            read.add_tensor(tensor, TensorArgType.INPUT)
            read.add_tensor(results.tensor((1,), DataType.UINT8), TensorArgType.INOUT)
            orch.submit_sub(writer, write)
            orch.submit_sub(reader, read)

            def nested(depth):
                orch.submit_sub(counter, counts)
                if depth > 0:
                    with orch.scope():
                        nested(depth - 1)

            nested(4)

    try:
        for turn in range(1, 9):
            worker.run(graph)
            with results.host_view() as view:
                assert bytes(view) == bytes((turn, turn * 5))
    finally:
        worker.release_buffer(results)


def mpi_next_duplicate_dispatch(context):
    worker = context.create_worker(num_sub_workers=0)
    worker.init()
    with tempfile.TemporaryDirectory() as directory:
        trace = str(Path(directory) / "runs")

        def callback(_orch, args, _config):
            with open(trace, "ab") as trace_file:
                trace_file.write(bytes([args.scalar(0)]))

        first = worker.register(callback)
        second = worker.register(callback)

        def run(target, number):
            args = TaskArgs()
            args.add_scalar(number)
            worker.run(lambda orch, *_: orch.submit_next_level(target, args, worker=0))

        run(first, 1)
        worker.unregister(first)
        run(second, 2)
        worker.unregister(second)
        with pytest.raises(KeyError, match="not live"):
            run(second, 3)
        assert Path(trace).read_bytes() == bytes((1, 2))


def mpi_sub_startup_snapshot(context):
    worker = context.create_worker(num_sub_workers=1)
    first = worker.register(imported)
    worker.init()
    result = worker.create_buffer(1)
    args = TaskArgs()
    args.add_tensor(result.tensor((1,), DataType.UINT8), TensorArgType.INOUT)
    args.add_scalar(7)

    def run(handle):
        worker.run(lambda orch, _args, _cfg: orch.submit_sub(handle, args))

    try:
        run(first)
        worker.unregister(first)
        with pytest.raises(KeyError, match="not live"):
            run(first)
        replacement = worker.register(imported)
        run(replacement)
        with result.host_view() as view:
            assert view[0] == 14
        worker.unregister(replacement)
    finally:
        worker.release_buffer(result)


def mpi_sub_run_handles():
    worker = Worker.current()
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as listener:
        address = str(Path(directory) / "sub")
        listener.bind(address)
        listener.listen(2)
        listener.settimeout(10)

        def blocked(args):
            with socket.socket(socket.AF_UNIX) as peer:
                peer.settimeout(10)
                peer.connect(address)
                peer.sendall(bytes([args.scalar(0)]))
                assert peer.recv(1) == b"D"

        target = worker.register(blocked)

        def receive(expected):
            peer, _ = listener.accept()
            peer.settimeout(10)
            assert peer.recv(1) == bytes([expected])
            return peer

        def graph(number, held=None):
            def run(orch, _args, _cfg):
                assert number == 2 or held is not None
                args = TaskArgs()
                args.add_scalar(number)
                orch.submit_sub(target, args)

            return run

        class Token:
            pass

        held = Token()
        reference = weakref.ref(held)
        first = worker.submit(graph(1, held))
        del held
        with receive(1) as peer, ThreadPoolExecutor(max_workers=1) as pool:
            try:
                gc.collect()
                assert reference() is not None and not first.done
                assert isinstance(first, RunHandle)
                with pytest.raises(TimeoutError, match="timed out"):
                    first.wait(0)
                second = worker.submit(graph(2))
                third_entered = threading.Event()
                third_future = pool.submit(worker.submit, lambda *_: third_entered.set())
                native = worker._orch._o
                deadline = time.monotonic() + 10
                while native._begin_run_waiter_count_for_test() != 1:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("third submission did not reach capacity wait")
                    time.sleep(0.001)
                assert not third_entered.is_set()
            finally:
                peer.sendall(b"D")
            with receive(2) as second_peer:
                assert third_entered.wait(10)
                second_peer.sendall(b"D")
            first.wait()
            second.wait()
            third_future.result(timeout=10).wait()
        assert first.done and first.result() is None
        gc.collect()
        assert reference() is None
        with pytest.raises(ValueError, match="graph marker"):
            worker.submit(lambda *_: (_ for _ in ()).throw(ValueError("graph marker")))
        rejected = worker.register(failing)
        failed = worker.submit(lambda orch, *_: orch.submit_sub(rejected))
        healthy = worker.submit(lambda *_: None)
        with pytest.raises(RuntimeError, match="expected SUB failure marker"):
            failed.wait()
        healthy.wait()


def mpi_close_during_sub_submission():
    worker = Worker.current()
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as listener:
        address = str(Path(directory) / "sub")
        listener.bind(address)
        listener.listen(1)
        listener.settimeout(10)

        def blocked(_args):
            with socket.socket(socket.AF_UNIX) as peer:
                peer.settimeout(10)
                peer.connect(address)
                peer.sendall(b"R")
                assert peer.recv(1) == b"D"

        target = worker.register(blocked)
        callback = threading.Event()
        leave_callback = threading.Event()

        def graph(orch, _args, _cfg):
            orch.submit_sub(target)
            callback.set()
            assert leave_callback.wait(10)

        with ThreadPoolExecutor(max_workers=2) as pool:
            submission = pool.submit(worker.submit, graph)
            assert callback.wait(10)

            def release_work():
                try:
                    with worker._hierarchical_start_cv:
                        assert worker._hierarchical_start_cv.wait_for(
                            lambda: worker._lifecycle is _Lifecycle.CLOSED, timeout=10
                        )
                finally:
                    leave_callback.set()
                run = submission.result(timeout=10)
                peer, _ = listener.accept()
                with peer:
                    try:
                        peer.settimeout(10)
                        assert peer.recv(1) == b"R" and not run.done
                        with pytest.raises(RuntimeError, match="requires an initialized"):
                            worker.submit(lambda *_: None)
                    finally:
                        peer.sendall(b"D")
                return run

            observed = pool.submit(release_work)
            worker.close()
            run = observed.result(timeout=10)
            assert run.done and run.result() is None


def mpi_register_during_sub_task():
    worker = Worker.current()
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as listener:
        address = str(Path(directory) / "sub")
        listener.bind(address)
        listener.listen(1)
        listener.settimeout(10)

        def blocking(_args):
            with socket.socket(socket.AF_UNIX) as peer:
                peer.settimeout(10)
                peer.connect(address)
                peer.sendall(b"R")
                assert peer.recv(1) == b"D"

        original = worker.register(blocking)
        attempted = threading.Event()

        def new_registration():
            attempted.set()
            return worker.register(imported)

        with ThreadPoolExecutor(max_workers=2) as pool:
            run = pool.submit(worker.run, lambda orch, _args, _cfg: orch.submit_sub(original))
            peer, _ = listener.accept()
            with peer:
                peer.settimeout(10)
                assert peer.recv(1) == b"R"
                registration = pool.submit(new_registration)
                try:
                    assert attempted.wait(10)
                    assert not registration.done()
                finally:
                    peer.sendall(b"D")
            run.result(timeout=10)
            dynamic = registration.result(timeout=10)

        buffer = worker.create_buffer(1)
        values = TaskArgs()
        values.add_tensor(buffer.tensor((1,), DataType.UINT8), TensorArgType.INOUT)
        values.add_scalar(13)
        try:
            worker.run(lambda orch, _args, _cfg: orch.submit_sub(dynamic, values))
            with buffer.host_view() as view:
                assert view[0] == 13
        finally:
            worker.release_buffer(buffer)
            worker.unregister(dynamic)
            worker.unregister(original)


def mpi_chip_copy_handles():
    worker = Worker.current()
    device = worker.alloc_child_tensor(0, (64,), DataType.UINT8)
    src, dst = worker.create_buffer(64), worker.create_buffer(64)
    try:
        with src.host_view() as view:
            view[:] = bytes(range(64))
        with dst.host_view() as view:
            view[:] = b"z" * 64
        worker.copy_to(device, src, dst_offset=10, src_offset=4, nbytes=24)
        worker.copy_from(dst, device, dst_offset=2, src_offset=10, nbytes=24)
        with dst.host_view() as view:
            assert bytes(view) == b"zz" + bytes(range(4, 28)) + b"z" * 38
        with pytest.raises(ValueError):
            worker.copy_from(dst, device, src_offset=63, nbytes=2)
    finally:
        worker.free(device)
        worker.release_buffer(dst)
        worker.release_buffer(src)


def mpi_solo_host():
    worker = Worker.current()
    observed = []
    worker.run(lambda _orch, _args, _config: observed.append(worker.level))
    assert observed == [3]
    with pytest.raises(ValueError, match="needs a SUB or next-level child"):
        worker.register(lambda _args: None)


@pytest.mark.parametrize(
    ("entry", "sub_count"),
    [
        ("mpi_chip_copy_handles", 0),
        ("mpi_solo_host", 0),
        ("mpi_next_duplicate_dispatch", 0),
        ("mpi_close_during_sub_submission", 1),
        ("mpi_sub_run_handles", 2),
        ("mpi_sub_startup_snapshot", 1),
        ("mpi_register_during_sub_task", 1),
        ("mpi_sub_registration_application", 1),
        ("mpi_sub_scopes_and_allocations", 2),
    ],
)
def test_mpi_sub_registration_and_error_receipts(monkeypatch, entry, sub_count):
    topology = MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=sub_count)
    pre_init = entry in ("mpi_sub_startup_snapshot", "mpi_next_duplicate_dispatch")
    if entry == "mpi_chip_copy_handles":
        topology = MpiDirectTopology.local("a2a3sim", device_ids=[0])
    elif entry == "mpi_next_duplicate_dispatch":
        topology = MpiDirectTopology.from_dict(
            {
                "controller_host": "localhost",
                "executor_ranks": [
                    {"rank": 1, "worker_id": 0, "host": "localhost", "platform": "a2a3sim"},
                ],
            }
        )
    elif pre_init:
        topology = MpiDirectTopology.from_dict(
            {"controller_host": "localhost", "controller_num_sub_workers": sub_count}
        )
    run_mpi_app(monkeypatch, topology, f"test_chip_process:{entry}", controller_entry="context" if pre_init else "app")
