# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""HOST tensor metadata read inside an orchestration callback."""

import ctypes
import os
import select
import struct
from contextlib import ExitStack, closing
from dataclasses import replace

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.buffer import (
    AccessMode,
    BackendKind,
    create_host_shared_buffer,
    mint_owner_instance_id,
    wrap_device_malloc,
)
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from ._harness import fake_chip_l3


def test_host_view_preserves_layout_and_reads_updated_storage(monkeypatch):
    with fake_chip_l3(monkeypatch) as worker:
        # A trailing byte belongs to the allocation but not to the INT32 view.
        buffer = worker.create_buffer(33)
        inputs = TaskArgs()
        inputs.add_tensor(buffer.tensor((2, 2), DataType.INT32, strides=(4, 2), byte_offset=4), TensorArgType.INPUT)
        seen = []

        def graph(orch, args, _config):
            with orch.host_view(args.tensor(0)) as view:
                assert view.readonly
                assert view.shape == (2, 2)
                assert view.strides == (16, 8)
                with view[:, 1] as column:
                    assert column.readonly and column.strides == (16,)
                    assert column.tolist() == [3, 7]
                assert view[-1, -1] == 7
                with pytest.raises(IndexError):
                    _ = view[0, 2]
                seen.append((view[1, 0], view.tolist()))

        entry = worker.register(graph, kind="orch")
        with buffer.host_view() as data:
            struct.pack_into("=8i", data, 0, -1, 1, -1, 3, -1, 5, -1, 7)
        worker.run(entry, args=inputs)
        with buffer.host_view() as data:
            struct.pack_into("=i", data, 20, 42)
        worker.run(entry, args=inputs)
        assert seen == [(5, [[1, 3], [5, 7]]), (42, [[1, 3], [42, 7]])]
        worker.release_buffer(buffer)


def test_inherited_storage_reads_only_the_requested_ranks(monkeypatch):
    source = bytearray(struct.pack("=6i", 77, 8, 66, 9, 55, 10))
    with fake_chip_l3(monkeypatch) as worker:
        tensor = worker.make_tensor_arg(source, (6,), DataType.INT32)
        seen = []

        def graph(orch, _args, _config):
            with orch.host_view(tensor[1::2]) as counts:
                assert isinstance(counts, memoryview) and counts.readonly
                assert counts.strides == (8,)
                seen.append(counts[:2].tolist())

        entry = worker.register(graph, kind="orch")
        worker.run(entry)
        struct.pack_into("=i", source, 12, 101)
        worker.run(entry)
        assert seen == [[8, 9], [8, 101]]


_held_slices: list[memoryview] = []


def _read_mailbox_counts(orch, args, _config):
    if not args.tensor_count():
        _held_slices.pop().release()
        return
    with orch.host_view(args.tensor(0)) as counts:
        assert counts[:2].tolist() == [args.scalar(0), 19]
        if args.scalar_count() > 1 and args.scalar(1) and not _held_slices:
            # Deliberately outlive the callback to exercise rejected eviction.
            _held_slices.append(counts[:1])


@pytest.mark.parametrize("hold_slice", [False, True])
def test_mailbox_child_reads_forwarded_tensor_across_runs(hold_slice):
    stage = WorkerSpec(3, worker_id=7, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage]), transport="mailbox") as parent:
        target = parent.register(_read_mailbox_counts, kind="orch", level=3)
        parent.init()
        buffer = parent.create_buffer(16)

        def dispatch(orch, args, config):
            orch.submit_next_level(target, args, config, worker=7)

        entry = parent.register(dispatch, kind="orch")
        for first in (17, 21):
            with buffer.host_view() as data:
                struct.pack_into("=4i", data, 0, -1, first, 19, -1)
            args = TaskArgs()
            args.add_tensor(buffer.tensor((3,), DataType.INT32, byte_offset=4), TensorArgType.INPUT)
            args.add_scalar(first)
            args.add_scalar(int(hold_slice))
            parent.run(entry, args=args)
        if hold_slice:
            with pytest.raises(RuntimeError, match="retry release_buffer"):
                parent.release_buffer(buffer)
            assert buffer.closed
            parent.run(entry, args=TaskArgs())
        parent.release_buffer(buffer)
        assert buffer.identity not in parent._buffers


def test_mailbox_host_view_accepts_inherited_shared_input():
    counts = torch.tensor([17, 19], dtype=torch.int32).share_memory_()

    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[stage]), transport="mailbox") as parent:
        target = parent.register(_read_mailbox_counts, kind="orch", level=3)
        tensor = parent.make_tensor_arg(counts, (2,), DataType.INT32)
        assert tensor.buffer.backend_kind == BackendKind.FORK_SHM
        parent.init()

        def dispatch(orch, args, config):
            orch.submit_next_level(target, args, config, worker=0)

        entry = parent.register(dispatch, kind="orch")
        for first in (17, 21):
            counts[0] = first
            args = TaskArgs()
            args.add_tensor(tensor, TensorArgType.INPUT)
            args.add_scalar(first)
            parent.run(entry, args=args)


_saved_heap_inputs = []


def _read_forwarded_heap(orch, args, _config):
    assert not orch._worker._reexport_by_source
    if _saved_heap_inputs:
        with pytest.raises(ValueError, match="live Host"):
            orch.host_view(_saved_heap_inputs.pop())
    if args.tensor_count():
        _saved_heap_inputs.append(args.tensor(0))
    for i in range(args.tensor_count()):
        with orch.host_view(args.tensor(i)) as view:
            assert view.readonly
            assert view[0] == args.scalar(0) + i
    registry = orch._worker._host_import_registry
    assert not registry._by_identity
    assert len(registry._heap_files) <= sum(len(fds) for _, _, fds in orch._worker._shared_heap_files)


@pytest.mark.parametrize("file_backed", [False, True])
def test_mailbox_host_view_borrows_forwarded_heap(monkeypatch, file_backed):
    def produce(args):
        for i in range(2):
            struct.pack_into("=i", args[i].buffer, 0, args.scalar(0) + i)

    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    tree = WorkerSpec(4, children=[stage, WorkerSpec(kind="sub")])
    with Worker(tree, transport="mailbox", heap_ring_size=65536) as parent:
        monkeypatch.setattr(parent, "_uses_exec_chip", lambda: file_backed)
        writer = parent.register(produce, kind="sub")
        target = parent.register(_read_forwarded_heap, kind="orch", level=3)
        parent.init()

        def dispatch(orch, args, config):
            output = TaskArgs()
            inputs = TaskArgs()
            if args.scalar_count():
                for allocate in (orch.alloc, parent.alloc_shared_tensor):
                    tensor = allocate((1,), DataType.INT32).tensor((1,), DataType.INT32)
                    output.add_tensor(tensor, TensorArgType.OUTPUT_EXISTING)
                    inputs.add_tensor(tensor, TensorArgType.INPUT)
                output.add_scalar(args.scalar(0))
                inputs.add_scalar(args.scalar(0))
                orch.submit_sub(writer, output)
            orch.submit_next_level(target, inputs, config, worker=0)

        entry = parent.register(dispatch, kind="orch")
        for i in range(64):
            args = TaskArgs()
            args.add_scalar(i + 37)
            parent.run(entry, args=args)
        parent.run(entry, args=TaskArgs())


def _gated_mailbox_input(orch, args, _config):
    if args.scalar_count() == 2:
        entered, gate = args.scalar(0), args.scalar(1)
        os.write(entered, b"E")
        assert select.select([gate], [], [], 30)[0]
        assert os.read(gate, 1) == b"G"
    elif args.tensor_count() and args.scalar(0):
        with orch.host_view(args.tensor(0)) as view:
            assert view[0] == 37


@pytest.mark.parametrize("mode,successor", [("forward", 0), ("read", 0), ("read", 1), ("explicit", 0)])
def test_mailbox_cleanup_during_independent_successor(mode, successor):
    stages = [WorkerSpec(3, children=[WorkerSpec(kind="sub")]) for _ in range(successor + 1)]
    with ExitStack() as stack:
        entered, signal = os.pipe()
        gate, release = os.pipe()
        for fd in (entered, signal, gate, release):
            stack.callback(os.close, fd)
        root = stack.enter_context(Worker(WorkerSpec(4, children=stages), transport="mailbox", py_control_timeout_s=2))
        target = root.register(_gated_mailbox_input, kind="orch", level=3)
        root.init()
        shared = root.create_buffer(4) if mode == "explicit" else None

        def dispatch(orch, args, config):
            inputs = TaskArgs()
            if args.scalar(0) == 1:
                buf = shared if shared is not None else orch.alloc((1,), DataType.INT32)
                ctypes.c_int32.from_address(buf.base).value = 37
                inputs.add_tensor(buf.tensor((1,), DataType.INT32), TensorArgType.INPUT)
                inputs.add_scalar(int(mode != "forward"))
            elif args.scalar(0) == 2:
                inputs.add_scalar(signal)
                inputs.add_scalar(gate)
            orch.submit_next_level(target, inputs, config, worker=successor if args.scalar(0) == 2 else 0)

        entry = root.register(dispatch, kind="orch")

        def submit(stage):
            args = TaskArgs()
            args.add_scalar(stage)
            return root.submit(entry, args)

        first = submit(1)
        assert root.wait_any([first], timeout=10) is first
        if shared is not None:
            first.result()
        second = submit(2)
        try:
            assert select.select([entered], [], [], 10)[0]
            assert os.read(entered, 1) == b"E"
            if shared is None:
                first.result()
            else:
                with pytest.raises(RuntimeError, match="timed out.*close and recreate") as error:
                    root.release_buffer(shared)
                assert "retry release_buffer" not in str(error.value)
        finally:
            os.write(release, b"G")
        if shared is None:
            second.result(timeout=10)
            submit(3).result(timeout=10)
        else:
            # Either the control waiter or the progress poller can report the timeout first.
            with pytest.raises(
                RuntimeError, match="timed out waiting for CONTROL_DONE|unresolved timed-out control command"
            ):
                second.result(timeout=10)


def _read_recursive_imports(orch, args, _config):
    if args.tensor_count():
        with orch.host_view(args.tensor(0)) as view:
            assert view[0] == 19
    if args.tensor_count() == 2:
        with orch.host_view(args.tensor(1)) as view:
            assert view[0] == 37
    expected = {args.tensor(0).buffer.identity} if args.tensor_count() else set()
    assert set(orch._worker._host_import_registry._by_identity) == expected


def _relay_heap_inputs(orch, args, config):
    expected = {args.tensor(0).buffer.identity} if args.tensor_count() else set()
    assert set(orch._worker._reexport_by_source) == expected
    inputs = TaskArgs()
    for i in range(args.tensor_count()):
        inputs.add_tensor(args.tensor(i), TensorArgType.INPUT)
    orch.submit_next_level(args.handle(0), inputs, config, worker=0)


def test_recursive_heap_release_preserves_explicit_import():
    leaf = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    middle = WorkerSpec(4, children=[leaf])
    with Worker(WorkerSpec(5, children=[middle]), transport="mailbox") as root:
        reader = root.register(_read_recursive_imports, kind="orch", level=3)
        target = root.register(_relay_heap_inputs, kind="orch", level=4)
        root.init()
        shared = root.create_buffer(4)
        with shared.host_view() as data:
            struct.pack_into("=i", data, 0, 19)

        def dispatch(orch, args, config):
            inputs = TaskArgs()
            inputs.add_handle(reader)
            if args.scalar(0):
                inputs.add_tensor(shared.tensor((1,), DataType.INT32), TensorArgType.INPUT)
            if args.scalar(0) == 2:
                heap = orch.alloc((1,), DataType.INT32)
                ctypes.c_int32.from_address(heap.base).value = 37
                inputs.add_tensor(heap.tensor((1,), DataType.INT32), TensorArgType.INPUT)
            orch.submit_next_level(target, inputs, config, worker=0)

        entry = root.register(dispatch, kind="orch")
        for count in (2, 1, 0):
            if not count:
                root.release_buffer(shared)
            args = TaskArgs()
            args.add_scalar(count)
            root.run(entry, args=args)


def test_forwarding_imports_on_first_read_and_evicts_on_release(monkeypatch):
    with (
        closing(create_host_shared_buffer(16, mint_owner_instance_id(), 1, "L4")) as backing,
        fake_chip_l3(monkeypatch) as worker,
    ):
        tensor = worker._reexport(backing.to_descriptor()).tensor((4,), DataType.UINT32)
        assert worker._host_import_registry is None

        def graph(orch, _args, _config):
            with orch.host_view(tensor) as view:
                assert view.tolist() == [0] * 4

        entry = worker.register(graph, kind="orch")
        worker.run(entry)
        registry = worker._host_import_registry
        assert registry is not None
        imported = registry.require(backing.identity)
        worker.run(entry)
        assert registry.require(backing.identity) is imported
        worker._release_import_recursive(backing.identity)
        with pytest.raises(KeyError):
            registry.require(backing.identity)
        with pytest.raises(ValueError, match="live Host"):
            worker._host_view_storage(tensor.buffer)


@pytest.mark.parametrize("file_backed", [False, True])
def test_host_view_reads_heap_only_in_allocating_scope(monkeypatch, file_backed):
    with Worker(WorkerSpec(3), heap_ring_size=65536) as worker:
        monkeypatch.setattr(worker, "_uses_exec_chip", lambda: file_backed)
        worker.init()

        def graph(orch, _args, _config):
            expected = BackendKind.SHARED_FD_SLICE if file_backed else BackendKind.FORK_SHM
            for allocate in (orch.alloc, worker.alloc_shared_tensor):
                with orch.scope():
                    buffer = allocate((4,), DataType.INT32)
                    assert buffer.backend_kind == expected
                    ctypes.c_int32.from_address(buffer.base + 4).value = 37
                    tensor = buffer.tensor((1,), DataType.INT32, byte_offset=4)
                    with orch.host_view(tensor) as view:
                        assert view.readonly
                        assert view.tolist() == [37]
                with pytest.raises(ValueError, match="live Host"):
                    orch.host_view(tensor)

        worker.run(worker.register(graph, kind="orch"))


def test_rejects_overlapping_view_too_large_for_python(monkeypatch):
    with fake_chip_l3(monkeypatch) as worker:
        buffer = worker.create_buffer(4 * 65536)
        tensor = buffer.tensor((65536,) * 4, DataType.UINT8, strides=(1,) * 4)

        def graph(orch, _args, _config):
            with pytest.raises(ValueError, match="logical size"):
                orch.host_view(tensor)

        worker.run(worker.register(graph, kind="orch"))


def test_host_view_requires_live_readable_storage_and_callback(monkeypatch):
    with fake_chip_l3(monkeypatch) as worker:
        buffer = worker.create_buffer(16)
        stale = worker.create_buffer(16)
        released = stale.tensor((4,), DataType.INT32)
        worker.release_buffer(stale)
        device = wrap_device_malloc(64, 16, mint_owner_instance_id(), buffer_id=1, owner_worker_id=0)
        callbacks = []

        def graph(orch, _args, _config):
            callbacks.append(orch)
            for handle in (device, replace(buffer, access=AccessMode.WRITE)):
                with pytest.raises(ValueError, match="readable Host"):
                    orch.host_view(handle.tensor((1,), DataType.INT32))
            with pytest.raises(ValueError, match="live Host"):
                orch.host_view(released)
            with pytest.raises(ValueError, match="differs"):
                orch.host_view(replace(buffer, nbytes=8).tensor((1,), DataType.INT32))
            with pytest.raises(ValueError, match="integer or FLOAT32"):
                orch.host_view(buffer.tensor((1,), DataType.FLOAT16))

        worker.run(worker.register(graph, kind="orch"))
        with pytest.raises(RuntimeError, match="active orchestration"):
            callbacks[0].host_view(buffer.tensor((1,), DataType.INT32))


def test_export_pins_the_mapping_until_the_last_slice_is_released(monkeypatch):
    with fake_chip_l3(monkeypatch) as worker:
        buffer = worker.create_buffer(8)
        slices = []

        def graph(orch, _args, _config):
            with orch.host_view(buffer.tensor((2,), DataType.FLOAT32)) as view:
                slices.append(view[1:])

        worker.run(worker.register(graph, kind="orch"))
        try:
            with pytest.raises(BufferError, match="live CPU exports"):
                worker.release_buffer(buffer)
        finally:
            slices.pop().release()
        worker.release_buffer(buffer)
