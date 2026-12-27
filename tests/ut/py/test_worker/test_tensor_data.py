# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tensor element access inside an orchestration callback."""

import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from simpler import Worker, WorkerSpec
from simpler.buffer import AccessMode, mint_owner_instance_id, wrap_device_malloc
from simpler.task_interface import ArgDirection, ChipCallable, DataType, GroupTaskArgs, TaskArgs, TensorArgType

from ._harness import fake_chip_l3, requires_sim_binaries


def test_strided_element_access_preserves_neighbors_across_runs():
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(32)
        args = TaskArgs()
        args.add_tensor(data.tensor((2, 2), DataType.INT32, strides=(4, 2), byte_offset=4), TensorArgType.INOUT)

        def graph(orch, args, _config):
            matrix = args.tensor(0)
            # A dense descriptor cannot widen the caller's strided grant.
            dense = matrix.buffer.tensor((2, 4), DataType.INT32)
            with pytest.raises(ValueError):
                orch.get_tensor_data(dense, (1, 0))
            with pytest.raises(ValueError, match="declared"):
                orch.host_view(dense)
            with orch.host_view(matrix[1]) as row:
                assert row.tolist() == [5, 99]
            with pytest.raises(ValueError):
                orch.set_tensor_data(dense, (1, 0), 9)
            total = orch.get_tensor_data(matrix, (0, 1)) + orch.get_tensor_data(matrix[1], (0,))
            orch.set_tensor_data(matrix, (1, 1), total)
            assert orch.get_tensor_data(dense, (-1, -1)) == total

        entry = worker.register(graph, kind="orch")
        for first, expected in ((3, 8), (11, 16)):
            with data.host_view() as view:
                struct.pack_into("=8i", view, 0, -1, 1, -1, first, -1, 5, -1, 99)
            worker.run(entry, args=args)
            with data.host_view() as view:
                assert struct.unpack("=8i", view) == (-1, 1, -1, first, -1, 5, -1, expected)


def test_input_is_read_only_through_slices_and_aliases():
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(16)
        with data.host_view() as view:
            struct.pack_into("=4i", view, 0, 1, 2, 3, 4)
        tensor = data.tensor((4,), DataType.INT32)
        args = TaskArgs()
        args.add_tensor(tensor[::2], TensorArgType.INPUT)
        args.add_tensor(tensor[1::2], TensorArgType.INOUT)

        def graph(orch, args, _config):
            source, result = args.tensor(0), args.tensor(1)
            # Reusing TaskArgs for a child cannot change the caller's contract.
            args.set_tag(0, TensorArgType.INOUT)
            with pytest.raises(ValueError):
                orch.set_tensor_data(source, (0,), 9)
            args.clear()
            # A different dtype may still name bytes inside the INPUT.
            alias = data.tensor((1,), DataType.UINT8, byte_offset=9)
            for target in (source, source[1:], alias):
                with pytest.raises(ValueError):
                    orch.set_tensor_data(target, (0,), 9)
            orch.set_tensor_data(result, (0,), orch.get_tensor_data(source, (1,)))

        worker.run(worker.register(graph, kind="orch"), args=args)
        with data.host_view() as view:
            assert struct.unpack("=4i", view) == (1, 3, 3, 4)


@pytest.mark.parametrize(("start", "count", "stride"), [(0, 4, 1), (1, 2, 1), (1, 2, 2)])
def test_input_is_read_only_through_reexported_host_view(start, count, stride):
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(16)
        whole = data.tensor((4,), DataType.INT32)
        last = start + (count - 1) * stride
        with data.host_view() as view, view[4 * start : 4 * (last + 1)] as window:
            struct.pack_into("=4i", view, 0, 1, 2, 3, 4)
            alias = worker.make_tensor_arg(window, (count,), DataType.INT32, strides=(stride,))
            assert alias.buffer.identity == whole.buffer.identity
            assert alias.byte_offset == 4 * start

            def graph(orch, _args, _config):
                for tensor, index in ((whole, start), (alias, 0)):
                    assert orch.get_tensor_data(tensor, (index,)) == start + 1
                    with pytest.raises(ValueError, match="INPUT"):
                        orch.set_tensor_data(tensor, (index,), 9)
                assert orch.get_tensor_data(alias, (-1,)) == last + 1

            entry = worker.register(graph, kind="orch")
            for source in (alias, whole):
                args = TaskArgs()
                args.add_tensor(source, TensorArgType.INPUT)
                worker.run(entry, args=args)
                assert struct.unpack("=4i", view) == (1, 2, 3, 4)


@pytest.mark.parametrize("slice_first", [False, True])
@pytest.mark.parametrize("as_numpy", [False, True])
def test_input_is_read_only_through_shared_torch_memoryview(slice_first, as_numpy):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    values = torch.tensor([1, 2, 3, 4], dtype=torch.int32).share_memory_()
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        with memoryview(values.numpy())[1:3] as window:
            view = np.frombuffer(window, dtype=np.int32) if as_numpy else window
            if not slice_first:
                whole = worker.make_tensor_arg(values, (4,), DataType.INT32)
            alias = worker.make_tensor_arg(view, (2,), DataType.INT32)
            if slice_first:
                whole = worker.make_tensor_arg(values, (4,), DataType.INT32)
            with pytest.raises(ValueError):
                worker.make_tensor_arg(view, (3,), DataType.INT32)
            with pytest.raises(ValueError):
                worker.make_tensor_arg(view, (2,), DataType.INT32, strides=(2,))

        worker.init()

        def graph(orch, _args, _config):
            for tensor, index in ((whole, 1), (alias, 0)):
                assert orch.get_tensor_data(tensor, (index,)) == 2
                with pytest.raises(ValueError, match="INPUT"):
                    orch.set_tensor_data(tensor, (index,), 9)

        entry = worker.register(graph, kind="orch")
        for source in (alias, whole):
            args = TaskArgs()
            args.add_tensor(source, TensorArgType.INPUT)
            worker.run(entry, args=args)
            assert values.tolist() == [1, 2, 3, 4]
        assert alias.buffer.identity == whole.buffer.identity
        assert alias.byte_offset == values.element_size()
        conflict = TaskArgs()
        conflict.add_tensor(whole, TensorArgType.INOUT)
        conflict.add_tensor(alias, TensorArgType.INPUT)
        with pytest.raises(ValueError, match="INPUT"):
            worker.run(entry, args=conflict)
        assert values.tolist() == [1, 2, 3, 4]


def test_inherited_host_input_cannot_be_rebound_by_another_worker():
    torch = pytest.importorskip("torch")
    values = torch.tensor([1, 2, 3, 4], dtype=torch.int32).share_memory_()
    with Worker(WorkerSpec(3), transport="mailbox") as owner, Worker(WorkerSpec(3), transport="mailbox") as child:
        original = owner.make_tensor_arg(values[1:3], (2,), DataType.INT32)
        alias = child.make_tensor_arg(values, (4,), DataType.INT32)
        assert original.buffer.identity != alias.buffer.identity
        child.init()

        def graph(orch, _args, _cfg):
            with pytest.raises(ValueError, match="Host storage"):
                orch.set_tensor_data(alias, (1,), 9)

        args = TaskArgs()
        args.add_tensor(original, TensorArgType.INPUT)
        entry = child.register(graph, kind="orch")
        child.run(entry, args=args)
        args.add_tensor(alias, TensorArgType.INOUT)
        with pytest.raises(ValueError, match="Host storage"):
            child.run(entry, args=args)
        assert values.tolist() == [1, 2, 3, 4]


def test_reexported_tensor_cannot_exceed_host_view():
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(16)
        with data.host_view() as view, view[4:12] as window:
            # The second element fits the allocation but lies outside the exported window.
            with pytest.raises(ValueError):
                worker.make_tensor_arg(window, (2,), DataType.INT32, strides=(2,))


@pytest.mark.parametrize(("stride", "as_numpy"), [(1, False), (2, False), (1, True)])
def test_reexported_tensor_cannot_exceed_torch_slice(stride, as_numpy):
    torch = pytest.importorskip("torch")
    if as_numpy:
        pytest.importorskip("numpy")
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(24)
        with data.host_view() as view:
            values = torch.frombuffer(view, dtype=torch.int32)
            if as_numpy:
                values = values.numpy()
            window = values[1:3] if stride == 1 else values[1:4:2]
            try:
                alias = worker.make_tensor_arg(window, (2,), DataType.INT32, strides=(stride,))
                assert alias.buffer.identity == data.identity
                assert alias.byte_offset == 4
                # Both requests fit the backing storage but exceed the slice.
                with pytest.raises(ValueError):
                    worker.make_tensor_arg(window, (3,), DataType.INT32, strides=(stride,))
                with pytest.raises(ValueError):
                    worker.make_tensor_arg(window, (2,), DataType.INT32, strides=(stride + 1,))
            finally:
                del window, values


@pytest.mark.parametrize("writer_first", [False, True])
@pytest.mark.parametrize("tag", [TensorArgType.INOUT, TensorArgType.OUTPUT, TensorArgType.OUTPUT_EXISTING])
def test_conflicting_host_directions_fail_before_callback(writer_first, tag):
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        buf = worker.create_buffer(24)
        x = buf.tensor((6,), DataType.INT32)
        with buf.host_view() as storage:
            struct.pack_into("=6i", storage, 0, *range(6))
        called = []

        def graph(_orch, _args, _cfg):
            called.append(True)

        entry = worker.register(graph, kind="orch")
        args = TaskArgs()
        views = [(x[:4], TensorArgType.INPUT), (x[2:], tag)]
        for tensor, direction in reversed(views) if writer_first else views:
            args.add_tensor(tensor, direction)
        with pytest.raises(ValueError, match="INPUT"):
            worker.run(entry, args=args)
        assert not called
        with buf.host_view() as storage:
            assert struct.unpack("=6i", storage) == tuple(range(6))
        # Rejected binding must not leave the next run inside a failed scope.
        args.clear()
        args.add_tensor(x[:2], TensorArgType.INPUT)
        args.add_tensor(x[2:], tag)
        worker.run(entry, args=args)
        assert called == [True]


def test_host_input_cannot_be_submitted_for_writing_on_another_thread():
    def store(child):
        child[0].buffer[0] = 42

    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        writer = worker.register(store, kind="sub")
        worker.init()
        buf = worker.create_buffer(1)
        with buf.host_view() as storage:
            storage[0] = 1
        parent = TaskArgs()
        parent.add_tensor(buf.tensor((1,), DataType.UINT8), TensorArgType.INPUT)

        def graph(orch, args, _cfg):
            child = TaskArgs()
            child.add_tensor(args.tensor(0), TensorArgType.INOUT)
            with ThreadPoolExecutor(max_workers=1) as executor:
                with pytest.raises(RuntimeError, match="callback thread"):
                    executor.submit(orch.submit_sub, writer, child, worker=0).result(timeout=5)

        worker.run(worker.register(graph, kind="orch"), args=parent)
        with buf.host_view() as storage:
            assert storage[0] == 1


@requires_sim_binaries
@pytest.mark.parametrize("fallback", [False, True])
def test_chip_group_only_materializes_members_when_needed(monkeypatch, fallback):
    with fake_chip_l3(monkeypatch, device_ids=(0, 1)) as worker:
        reader = worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="read", binary=b"x", children=[])
        )
        dev = [worker.device_memory(worker_id=i).malloc(4).tensor((1,), DataType.INT32) for i in (0, 1)]
        host = worker.create_buffer(4).tensor((1,), DataType.INT32)
        parent = TaskArgs()
        parent.add_tensor(host, TensorArgType.INPUT)

        def graph(orch, _args, cfg):
            expander = orch._group_expander

            class Budget:
                remaining = int(fallback)

                def expand(self, *args):
                    assert self.remaining > 0, "unexpected group member expansion"
                    self.remaining -= 1
                    return expander.expand(*args)

            monkeypatch.setattr(orch, "_group_expander", Budget())
            group = GroupTaskArgs()
            if not fallback:
                # The native template checks the signature without materializing members.
                group.add_tensor(dev, TensorArgType.OUTPUT_EXISTING)
                with pytest.raises(ValueError, match="direction.*conflicts"):
                    orch.submit_next_level_group(reader, group, cfg, workers=[0, 1])
                return

            # Rank 0 names the wrong worker. The per-member fallback reports
            # that error using the expansion checked for rank 1's Host input.
            group.add_tensor([dev[1], host], name="weights")
            with pytest.raises(ValueError, match="weights, logical rank 0: expected worker 0, actual worker 1"):
                orch.submit_next_level_group(reader, group, cfg, workers=[0, 1])

        worker.run(worker.register(graph, kind="orch"), args=parent)


@requires_sim_binaries
@pytest.mark.parametrize("per_rank", [False, True])
def test_chip_group_checks_each_ranks_host_output_before_publication(monkeypatch, per_rank):
    with fake_chip_l3(monkeypatch, device_ids=(0, 1)) as worker:
        writer = worker.register(
            ChipCallable.build(signature=[ArgDirection.OUT], func_name="write", binary=b"x", children=[])
        )
        buf = worker.create_buffer(8)
        x = buf.tensor((2,), DataType.INT32)
        parent = TaskArgs()
        parent.add_tensor(x[:1], TensorArgType.OUTPUT_EXISTING)
        parent.add_tensor(x[1:], TensorArgType.INPUT)
        group = GroupTaskArgs()
        if per_rank:
            first = worker.device_memory(worker_id=0).malloc(4).tensor((1,), DataType.INT32)
            group.add_tensor([first, x[1:]], TensorArgType.OUTPUT_EXISTING)
        else:
            group.add_tensor(x, TensorArgType.OUTPUT_EXISTING, shape=(1,), strides=(1,), rank_stride_bytes=4)

        def graph(orch, _args, cfg):
            with pytest.raises(ValueError, match="INPUT"):
                orch.submit_next_level_group(writer, group, cfg, workers=[0, 1])

        worker.run(worker.register(graph, kind="orch"), args=parent)


def test_submissions_cannot_expand_the_callers_writable_range():
    def store(child):
        child[0].buffer[0] = 42

    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub"), WorkerSpec(kind="sub")]), transport="mailbox") as w:
        writer = w.register(store, kind="sub")
        w.init()
        buf = w.create_buffer(8)
        x = buf.tensor((8,), DataType.UINT8)
        with buf.host_view() as view:
            view[:] = b"abcdefgh"
        parent = TaskArgs()
        parent.add_tensor(x[::2], TensorArgType.INPUT)
        parent.add_tensor(x[1::2], TensorArgType.INOUT)

        def graph(orch, args, _cfg):
            args.clear()
            good = TaskArgs()
            good.add_tensor(x[1:2], TensorArgType.OUTPUT_EXISTING)
            for no_dep in (False, True):
                bad = TaskArgs()
                # A single byte of this mixed-width write touches INPUT.
                bad.add_tensor(buf.tensor((1,), DataType.UINT16, byte_offset=4), TensorArgType.INOUT, no_dep=no_dep)
                with pytest.raises(ValueError, match="INPUT"):
                    orch.submit_sub(writer, bad, worker=0)
                with pytest.raises(ValueError, match="INPUT"):
                    orch.submit_sub_group(writer, [good, bad])
            orch.set_tensor_data(x, (3,), 43)
            valid = TaskArgs()
            valid.add_tensor(x[5:6], TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(writer, valid, worker=0)

        w.run(w.register(graph, kind="orch"), args=parent)
        with buf.host_view() as view:
            assert bytes(view) == b"abc+e*gh"


@requires_sim_binaries
def test_control_copies_obey_declared_host_byte_ranges(monkeypatch):
    with fake_chip_l3(monkeypatch) as worker:
        device = worker.device_memory(worker_id=0).malloc(8)
        host = worker.create_buffer(8)
        with host.host_view() as view:
            view[:] = b"abcdefgh"
        x = host.tensor((8,), DataType.UINT8)
        args = TaskArgs()
        args.add_tensor(x[:2], TensorArgType.INPUT)
        args.add_tensor(x[4:6], TensorArgType.OUTPUT_EXISTING)

        def graph(orch, _args, _cfg):
            with pytest.raises(ValueError, match="declared"):
                orch.copy_to(device, host, src_offset=1, nbytes=2)
            orch.copy_to(device, host, nbytes=2)
            with pytest.raises(ValueError, match="INPUT"):
                orch.copy_from(host, device, dst_offset=1, nbytes=2)
            orch.copy_from(host, device, dst_offset=4, nbytes=2)

        worker.run(worker.register(graph, kind="orch"), args=args)
        with host.host_view() as view:
            assert bytes(view) == b"abcdabgh"


@pytest.mark.parametrize("dense_first", [False, True])
def test_a_proven_slice_does_not_need_a_proof_for_other_inputs(dense_first):
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        n = 300_000
        buf = worker.create_buffer(72 * n)
        sparse = buf.tensor((n, n, 3 * n, 2), DataType.UINT8, strides=(20, 16, 12, 1))
        dense = buf.tensor((72 * n,), DataType.UINT8)
        offset = 36 * (n - 1) + 2
        with buf.host_view() as view:
            view[offset] = 7
        args = TaskArgs()
        for tensor in (dense, sparse) if dense_first else (sparse, dense):
            args.add_tensor(tensor, TensorArgType.INPUT)

        def read(orch, args, _cfg):
            item = args.tensor(0 if dense_first else 1)[offset : offset + 1]
            assert orch.get_tensor_data(item, (0,)) == 7

        worker.run(worker.register(read, kind="orch"), args=args)

        # With only the interleaved declaration, the same lookup needs a
        # larger proof than the runtime allows. Neither access nor binding
        # may assume disjointness when that proof is unavailable.
        only_sparse = TaskArgs()
        only_sparse.add_tensor(sparse, TensorArgType.INPUT)
        item = dense[offset : offset + 1]

        def read_unknown(orch, _args, _cfg):
            with pytest.raises(ValueError, match="cannot prove Host argument 0 covers"):
                orch.get_tensor_data(item, (0,))

        entry = worker.register(read_unknown, kind="orch")
        worker.run(entry, args=only_sparse)
        only_sparse.add_tensor(item, TensorArgType.INOUT)
        with pytest.raises(ValueError, match="cannot prove Host INPUT argument 0 and writable argument 1"):
            worker.run(entry, args=only_sparse)


def test_input_with_overlapping_strides_preserves_writable_holes():
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(8192)
        with data.host_view() as view:
            view[3585:3587] = b"ab"
        # The repeated strides cover only bytes 0 and 1 of every four.
        sparse = data.tensor((256,) * 7 + (2,), DataType.UINT8, strides=(4,) * 7 + (1,))
        gap = data.tensor((1,), DataType.UINT8, byte_offset=3586)
        args = TaskArgs()
        args.add_tensor(sparse, TensorArgType.INPUT)
        args.add_tensor(gap, TensorArgType.INPUT)

        def read(orch, args, _config):
            assert orch.get_tensor_data(args.tensor(1), (0,)) == ord("b")

        def write(orch, args, _config):
            orch.set_tensor_data(args.tensor(1), (0,), ord("c"))

        worker.run(worker.register(read, kind="orch"), args=args)
        args.set_tag(1, TensorArgType.INOUT)
        entry = worker.register(write, kind="orch")
        worker.run(entry, args=args)
        args.add_tensor(data.tensor((1,), DataType.UINT8, byte_offset=3585), TensorArgType.INOUT)
        with pytest.raises(ValueError, match="INPUT"):
            worker.run(entry, args=args)
        with data.host_view() as view:
            assert bytes(view[3585:3587]) == b"ac"


def test_heap_elements_preserve_dtype_and_expire_at_scope_end():
    with Worker(WorkerSpec(3), heap_ring_size=65536) as worker:
        worker.init()

        def graph(orch, _args, _config):
            with orch.scope():
                for dtype, value in (
                    (DataType.INT8, -128),
                    (DataType.INT16, -32768),
                    (DataType.INT32, -(2**31)),
                    (DataType.INT64, -(2**63)),
                    (DataType.UINT8, 255),
                    (DataType.UINT16, 65535),
                    (DataType.UINT32, 2**32 - 1),
                    (DataType.UINT64, 2**64 - 1),
                    (DataType.FLOAT32, 1.25),
                ):
                    tensor = orch.alloc((1,), dtype).tensor((1,), dtype)
                    orch.set_tensor_data(tensor, (0,), value)
                    result = orch.get_tensor_data(tensor, (0,))
                    assert type(result) is type(value) and result == value
            with pytest.raises(ValueError):
                orch.get_tensor_data(tensor, (0,))
            with pytest.raises(ValueError):
                orch.set_tensor_data(tensor, (0,), 0)

        worker.run(worker.register(graph, kind="orch"))


def test_invalid_element_access_preserves_storage():
    with Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mailbox") as worker:
        worker.init()
        data = worker.create_buffer(4)
        with data.host_view() as view:
            view[:] = b"abcd"
        tensor = data.tensor((2,), DataType.UINT8, byte_offset=1)
        device = wrap_device_malloc(64, 16, mint_owner_instance_id(), buffer_id=1, owner_worker_id=0)
        callbacks = []

        def graph(orch, _args, _config):
            callbacks.append(orch)
            for error, indices in (
                (IndexError, ()),
                (IndexError, (0, 0)),
                (IndexError, (2,)),
                (IndexError, (-3,)),
                (TypeError, 0),
                (TypeError, (False,)),
                (TypeError, (0.0,)),
            ):
                with pytest.raises(error):
                    orch.get_tensor_data(tensor, indices)
                with pytest.raises(error):
                    orch.set_tensor_data(tensor, indices, 3)
            for error, value in ((TypeError, 1.5), (TypeError, True), (OverflowError, 256), (OverflowError, -1)):
                with pytest.raises(error):
                    orch.set_tensor_data(tensor, (1,), value)
            with pytest.raises(OverflowError):
                orch.set_tensor_data(data.tensor((1,), DataType.FLOAT32), (0,), 2**128)
            for invalid in (device.tensor((1,), DataType.INT32), data.tensor((1,), DataType.FLOAT16)):
                with pytest.raises(ValueError):
                    orch.get_tensor_data(invalid, (0,))
                with pytest.raises(ValueError):
                    orch.set_tensor_data(invalid, (0,), 0)
            with pytest.raises(ValueError):
                orch.get_tensor_data(replace(data, access=AccessMode.WRITE).tensor((1,), DataType.UINT8), (0,))
            with pytest.raises(ValueError):
                orch.set_tensor_data(replace(data, access=AccessMode.READ).tensor((1,), DataType.UINT8), (0,), 0)

        worker.run(worker.register(graph, kind="orch"))
        with pytest.raises(RuntimeError):
            callbacks[0].get_tensor_data(tensor, (0,))
        with pytest.raises(RuntimeError):
            callbacks[0].set_tensor_data(tensor, (0,), 0)
        with data.host_view() as view:
            assert bytes(view) == b"abcd"
        worker.release_buffer(data)


@requires_sim_binaries
def test_native_group_keeps_captured_builtin_storage_pinned(monkeypatch):
    with fake_chip_l3(monkeypatch, device_ids=(0, 1)) as worker:
        reader = worker.register(
            ChipCallable.build(signature=[ArgDirection.IN], func_name="read", binary=b"x", children=[])
        )
        values = bytearray(8)
        source = worker.make_tensor_arg(values, (2,), DataType.INT32)
        group = GroupTaskArgs()
        group.add_tensor(source, TensorArgType.INPUT, shape=(1,), strides=(1,), rank_stride_bytes=4)

        prepare = worker._prepare_local_group_template

        def check_prepared(*args):
            assert prepare(*args) is not None
            with pytest.raises(BufferError):
                values.pop()
            raise RuntimeError("group prepared")

        monkeypatch.setattr(worker, "_prepare_local_group_template", check_prepared)

        def graph(orch, _args, cfg):
            with pytest.raises(RuntimeError, match="group prepared"):
                orch.submit_next_level_group(reader, group, cfg, workers=[0, 1])

        worker.run(worker.register(graph, kind="orch"))
        values.pop()
