# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Registration of externally owned Host tensors."""

import ctypes
import sys

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType


@pytest.mark.parametrize("first_register_whole", [False, True])
@pytest.mark.parametrize("kind", ["torch", "strided", "numpy"])
def test_external_slice_bounds(first_register_whole, kind):
    torch = pytest.importorskip("torch")
    source = torch.arange(6, dtype=torch.int32).share_memory_()
    stride = 2 if kind == "strided" else 1
    window = source[1 : 1 + 2 * stride : stride]
    if kind == "numpy":
        pytest.importorskip("numpy")
        window = window.numpy()
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        if first_register_whole:
            worker.make_tensor_arg(source, (6,), DataType.INT32)
        with pytest.raises(ValueError, match="supplied Host view"):
            worker.make_tensor_arg(window, (3,), DataType.INT32, strides=(stride,))
        with pytest.raises(ValueError, match="supplied Host view"):
            worker.make_tensor_arg(window, (2,), DataType.INT32, strides=(stride + 1,))
        part = worker.make_tensor_arg(window, (2,), DataType.INT32, strides=(stride,))
        prefix = worker.make_tensor_arg(window, (1,), DataType.INT32)
        whole = worker.make_tensor_arg(source, (6,), DataType.INT32)
        assert part == whole[1 : 1 + 2 * stride : stride]
        assert prefix == whole[1:2]
        assert source.tolist() == list(range(6))


@pytest.mark.parametrize("slice_first", [False, True])
def test_non_torch_exports_share_storage_coordinates(slice_first):
    np = pytest.importorskip("numpy")
    source = bytearray(16)
    with Worker(WorkerSpec(3), transport="mailbox") as worker, memoryview(source)[4:12] as window:
        if not slice_first:
            whole = worker.make_tensor_arg(source, (4,), DataType.INT32)
        alias = worker.make_tensor_arg(np.frombuffer(window, dtype=np.int32), (2,), DataType.INT32)
        if slice_first:
            whole = worker.make_tensor_arg(source, (4,), DataType.INT32)
        assert alias == whole[1:3]
        with pytest.raises(ValueError, match="access not granted"):
            TaskArgs().add_tensor(alias, TensorArgType.INOUT)


@pytest.mark.parametrize("slice_first", [False, True])
@pytest.mark.parametrize("start", [0, 4])
def test_partial_export_without_storage_origin_is_rejected(start, slice_first):
    torch = pytest.importorskip("torch")
    source = torch.arange(4, dtype=torch.int32).share_memory_()
    window = (ctypes.c_int32 * 2).from_address(source.data_ptr() + start)
    first, second = ((window, 2), (source, 4)) if slice_first else ((source, 4), (window, 2))
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        original = worker.make_tensor_arg(first[0], (first[1],), DataType.INT32)
        with pytest.raises(ValueError, match="live Host storage"):
            worker.make_tensor_arg(second[0], (second[1],), DataType.INT32)
        assert worker.make_tensor_arg(first[0], (first[1],), DataType.INT32) == original


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared file mappings")
def test_independent_shared_mappings_cannot_hide_host_aliases(tmp_path):
    torch = pytest.importorskip("torch")
    path = str(tmp_path / "mapped.bin")
    source = torch.from_file(path, shared=True, size=4, dtype=torch.int32)
    alias = torch.from_file(path, shared=True, size=4, dtype=torch.int32)
    private = torch.from_file(path, shared=False, size=4, dtype=torch.int32)
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        first = worker.make_tensor_arg(source, (4,), DataType.INT32)
        with pytest.raises(ValueError, match="live Host storage"):
            worker.make_tensor_arg(alias, (4,), DataType.INT32)
        cow = worker.make_tensor_arg(private, (4,), DataType.INT32)
        with pytest.raises(ValueError, match="access not granted"):
            TaskArgs().add_tensor(cow, TensorArgType.INOUT)
        del source
        fresh = worker.make_tensor_arg(alias, (4,), DataType.INT32)
        assert fresh.buffer.identity != first.buffer.identity


@pytest.mark.parametrize("torch_first", [False, True])
def test_builtin_owner_and_torch_wrapper_keep_a_single_grant(torch_first):
    torch = pytest.importorskip("torch")
    source = bytearray(16)
    wrapper = torch.frombuffer(source, dtype=torch.int32)
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        if not torch_first:
            original = worker.make_tensor_arg(source, (4,), DataType.INT32)
        converted = worker.make_tensor_arg(wrapper, (4,), DataType.INT32)
        if torch_first:
            original = worker.make_tensor_arg(source, (4,), DataType.INT32)
        assert original == converted
        with pytest.raises(ValueError, match="live Host storage"):
            worker.make_tensor_arg(torch.frombuffer(source, dtype=torch.int32, count=2), (2,), DataType.INT32)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux shared file mappings")
def test_numpy_shared_file_aliases_use_file_offsets(tmp_path):
    np = pytest.importorskip("numpy")
    path = tmp_path / "shares.bin"
    path.write_bytes(bytes(32))
    first = np.memmap(path, mode="r+", dtype=np.int32, shape=(4,))
    disjoint = np.memmap(path, mode="r+", dtype=np.int32, offset=16, shape=(4,))
    overlap = np.memmap(path, mode="r+", dtype=np.int32, offset=8, shape=(4,))
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        a = worker.make_tensor_arg(first, (4,), DataType.INT32)
        b = worker.make_tensor_arg(disjoint, (4,), DataType.INT32)
        assert a.buffer.identity != b.buffer.identity
        with pytest.raises(ValueError, match="live Host storage"):
            worker.make_tensor_arg(overlap, (4,), DataType.INT32)


def test_expired_opaque_export_is_not_retained():
    source = bytearray(32)
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        for start in range(0, len(source), 4):
            export = (ctypes.c_int32 * 1).from_buffer(source, start)
            worker.make_tensor_arg(export, (1,), DataType.INT32)
            del export
        worker.make_tensor_arg(source, (8,), DataType.INT32)
        assert len(worker._fork_tensor_handles) == 1


def test_fortran_columns_track_the_root_after_the_export_dies():
    np = pytest.importorskip("numpy")
    values = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32, order="F")
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        column = values[:, 1]
        tensor = worker.make_tensor_arg(column, (3,), DataType.INT32)
        del column
        worker.init()

        def read(orch, args, _cfg):
            with orch.host_view(args.tensor(0)) as view:
                assert view.tolist() == [2, 4, 6]
            assert orch.get_tensor_data(args.tensor(0), (1,)) == 4

        args = TaskArgs()
        args.add_tensor(tensor, TensorArgType.INPUT)
        worker.run(worker.register(read, kind="orch"), args=args)
        first = worker.make_tensor_arg(values[:, 0], (3,), DataType.INT32)
        assert first.buffer.identity == tensor.buffer.identity
        assert tensor.byte_offset == 3 * values.itemsize
        with pytest.raises(ValueError, match="supplied Host view"):
            worker.make_tensor_arg(values[:, 0], (4,), DataType.INT32)


def test_builtin_owner_can_resize_after_use_and_retires_the_old_grant():
    values = bytearray(range(16))
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        worker.init()
        first = worker.make_tensor_arg(values, (16,), DataType.UINT8)
        args = TaskArgs()
        args.add_tensor(first, TensorArgType.INPUT)

        def read(orch, args, _cfg):
            assert orch.get_tensor_data(args.tensor(0), (1,)) == values[1]

        entry = worker.register(read, kind="orch")
        worker.run(entry, args=args)
        values[1] = 99
        worker.run(entry, args=args)
        address = ctypes.addressof(ctypes.c_char.from_buffer(values))
        values.pop()
        assert ctypes.addressof(ctypes.c_char.from_buffer(values)) == address
        replacement = worker.make_tensor_arg(values, (15,), DataType.UINT8)
        assert replacement.buffer.identity != first.buffer.identity
        with pytest.raises(ValueError, match="live Host"):
            worker.run(entry, args=args)
        args.clear()
        args.add_tensor(replacement, TensorArgType.INPUT)
        worker.run(entry, args=args)


@pytest.mark.parametrize("captured", [False, True])
def test_completed_builtin_exports_leave_no_registration_history(captured):
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        worker.init()

        def read(orch, args, _cfg):
            assert orch.get_tensor_data(tensor if captured else args.tensor(0), (0,)) == value

        entry = worker.register(read, kind="orch")
        args = TaskArgs()
        for value in range(8):
            values = bytearray([value]) * (16 + value)
            args.clear()
            tensor = worker.make_tensor_arg(values, (1,), DataType.UINT8)
            if not captured:
                args.add_tensor(tensor, TensorArgType.INPUT)
            worker.run(entry, args=args)
            tensor = None
        assert len(worker._fork_tensor_handles) == 1
        assert len(worker._host_import_registry._by_identity) <= 1


def test_submitted_builtin_owner_stays_pinned_until_completion():
    values = bytearray(range(16))
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        worker.init()
        args = TaskArgs()
        tensor = worker.make_tensor_arg(values, (16,), DataType.UINT8)
        args.add_tensor(tensor, TensorArgType.INPUT)

        def read(orch, args, _cfg):
            assert orch.get_tensor_data(args.tensor(0), (0,)) == 0

        entry = worker.register(read, kind="orch")
        handle = worker.submit(entry, args=args)
        try:
            args.clear()
            worker.make_tensor_arg(bytearray(8), (8,), DataType.UINT8)
            with pytest.raises(BufferError):
                values.pop()
            partial = (ctypes.c_uint8 * 8).from_address(ctypes.addressof(ctypes.c_char.from_buffer(values)))
            with pytest.raises(ValueError, match="live Host storage"):
                worker.make_tensor_arg(partial, (8,), DataType.UINT8)
        finally:
            handle.wait()
        values.pop()
        fresh = worker.make_tensor_arg(values, (15,), DataType.UINT8)
        assert fresh.buffer.identity != tensor.buffer.identity


@pytest.mark.parametrize("captured", [False, True])
def test_reusable_builtin_exports_survive_unrelated_registrations(captured):
    values = bytearray(range(16))
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        worker.init()
        args = TaskArgs()
        if captured:
            tensor = worker.make_tensor_arg(values, (16,), DataType.UINT8)
        else:
            args.add_tensor(worker.make_tensor_arg(values, (16,), DataType.UINT8))
        worker.make_tensor_arg(bytearray(7), (7,), DataType.UINT8)

        def read(orch, args, _cfg):
            assert orch.get_tensor_data(tensor if captured else args.tensor(0), (1,)) == 1

        entry = worker.register(read, kind="orch")
        worker.run(entry, args=args)
        worker.make_tensor_arg(bytearray(8), (8,), DataType.UINT8)
        worker.run(entry, args=args)


@pytest.mark.parametrize("copy_kind", ["slice", "args"])
def test_builtin_descriptors_keep_working_after_another_use(copy_kind):
    values = bytearray(range(16))
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        worker.init()
        original = worker.make_tensor_arg(values, (16,), DataType.UINT8)
        pending = TaskArgs()
        pending.add_tensor(original[1:])
        sliced = original[1:]
        used = TaskArgs()
        used.add_tensor(original)

        def read(orch, args, _cfg):
            assert orch.get_tensor_data(args.tensor(0), (0,)) in (0, 1)

        entry = worker.register(read, kind="orch")
        worker.run(entry, args=used)
        used.clear()
        del original
        worker.make_tensor_arg(bytearray(7), (7,), DataType.UINT8)
        if copy_kind == "slice":
            pending.clear()
            pending.add_tensor(sliced)
        worker.run(entry, args=pending)


def test_unsubmitted_builtin_exports_do_not_accumulate():
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        for _ in range(32):
            worker.make_tensor_arg(bytearray(16), (16,), DataType.UINT8)
        assert len(worker._fork_tensor_handles) == 1
