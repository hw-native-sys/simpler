# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the Direct MPI peer-read observer with CPU buffers and local sockets."""

import ctypes
import socket
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests.st.a2a3.host_build_graph.worker_async_fifo import mpi_peer_gate


@pytest.fixture
def observer(monkeypatch):
    # L2 runs in a separate interpreter where -O can remove ordinary assertions.
    path = Path(mpi_peer_gate.__file__)
    gate = ModuleType("optimized_gate")
    exec(compile(path.read_bytes(), str(path), "exec", optimize=2), vars(gate))
    waits = []
    complete = set()
    words = (ctypes.c_int64 * 32)()
    gates = [(ctypes.c_int64 * 32)() for _ in range(2)]
    results = [ctypes.create_string_buffer(gate.payload(slot, 1)) for slot in range(2)]
    buffers = {"order": words, "gate0": gates[0], "gate1": gates[1], "result0": results[0], "result1": results[1]}
    context = SimpleNamespace(
        buffers={key: SimpleNamespace(identity=key) for key in buffers}, domain_rank=0, device_ctx=7
    )

    class Task:
        launched = True

        def __init__(self, slot):
            self.slot = slot

    tasks = {}

    class Executor:
        _global_node_domains = {0: SimpleNamespace(contexts=[context])}
        _child_prov_lock = nullcontext()
        _child_alloc = {key: SimpleNamespace(base=ctypes.addressof(value)) for key, value in buffers.items()}
        _chip_worker = SimpleNamespace(copy_to=ctypes.memmove, copy_from=ctypes.memmove)

        def _submit_cancellable_l2(self, target, args, config):
            slot = args[1] - 1
            tasks[slot] = Task(slot)
            return SimpleNamespace(_run_id=slot, _completion=tasks[slot]), None

        def _wait_run_handle(self, task, timeout):
            waits.append(task.slot)
            return task.slot in complete

    monkeypatch.setattr(gate, "Worker", Executor)
    gate.install()
    worker = Executor()
    with ExitStack() as stack:

        def submit(slot, rank=0):
            controller, executor = socket.socketpair()
            stack.enter_context(controller)
            stack.enter_context(executor)
            controller.settimeout(2)
            monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: executor)
            marker = int.from_bytes(gate._MARKER.pack(b"\x7f\x00\x00\x01", 9000, 2 * slot + rank), "big")
            tensors = [None, context.buffers[f"result{slot}"], context.buffers[f"gate{slot}"], context.buffers["order"]]
            args = SimpleNamespace(
                scalar=[7, marker].__getitem__,
                tensor=lambda i: SimpleNamespace(buffer=tensors[i]),
                _with_scalar_values=lambda scalars: scalars,
            )
            run, _ = worker._submit_cancellable_l2(None, args, None)
            assert run._run_id == slot
            stream = stack.enter_context(controller.makefile("rwb"))
            assert stream.read(1) == bytes([2 * slot + rank])
            return stream

        yield SimpleNamespace(
            submit=submit,
            wait=lambda slot, timeout: worker._wait_run_handle(tasks[slot], timeout),
            waits=waits,
            gates=gates,
            order=words,
            complete=complete,
            results=results,
        )


@pytest.mark.parametrize("early", [False, True])
def test_late_poll_checks_the_device_sample(observer, early):
    a, b = observer.submit(0), observer.submit(1)
    observer.gates[0][0] = 1
    assert not observer.wait(0, 0)
    assert a.read(2) == b"LE"
    assert b.read(1) == b"L"
    a.write(b"R")
    a.flush()
    if early:
        observer.order[16] = observer.order[0]
    observer.order[0] = 1
    if not early:
        observer.order[16] = observer.order[0]
    observer.gates[1][0] = 1
    observer.complete.add(0)
    assert observer.wait(0, 0)
    assert a.read(1) == b"V"
    assert b.read(1) == b"E"
    b.write(b"R")
    b.flush()
    observer.complete.add(1)
    assert observer.wait(1, 0)
    assert b.read() == (b"!slot=1 rank=0 invalid device FIFO word 0\n" if early else b"V")


def test_successor_fault_preserves_predecessor_wait(observer):
    a, b = observer.submit(0), observer.submit(1)
    observer.gates[0][0] = 1
    observer.gates[1][0] = -1
    assert not observer.wait(0, 0)
    assert observer.waits == [0]
    assert a.read(2) == b"LE"
    assert b.read(1) == b"L"
    fault = b"!slot=1 rank=0 unexpected gate state -1\n"
    assert b.readline() == fault
    assert [gate[16] for gate in observer.gates] == [1, 1]
    observer.complete.update((0, 1))
    assert observer.wait(0, 0)
    assert observer.wait(1, 0)
    assert observer.waits == [0, 0, 1]
    assert a.read() == fault


@pytest.mark.parametrize("release,expected", [(b"R", b"peer output mismatch"), (b"?", b"invalid release")])
def test_optimized_observer_rejects_errors(observer, release, expected):
    a = observer.submit(0)
    observer.gates[0][0] = observer.order[0] = 1
    observer.results[0][3] = b"x"
    assert not observer.wait(0, 0)
    assert a.read(2) == b"LE"
    a.write(release)
    a.flush()
    observer.complete.add(0)
    assert observer.wait(0, 0)
    assert a.read().startswith(b"!slot=0 rank=0 " + expected)


def test_optimized_observer_rejects_wrong_rank(observer):
    with pytest.raises(ValueError, match="mismatched domain binding"):
        observer.submit(0, rank=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
