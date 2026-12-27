# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Sub-worker task args over the Tensor wire (P1-B B3).

A Python sub callable is a compute leaf: it receives its args as MappedArgs (each backing mapped into
the sub child, map-once) and computes with torch.frombuffer(arg.buffer, ...). Writes land in the
shared backing the owner sees — no C++ Tensor involved. This is exactly the case a closure cannot
serve: a post-init create_buffer shm is not mapped in the pre-forked sub child, so the buffer must
arrive via args and be mapped from its Ref.
"""

import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.buffer import (
    AccessMode,
    BackendKind,
    ImportContext,
    ImportRegistry,
    mint_owner_instance_id,
    wrap_fork_inherited,
)
from simpler.comm_endpoints import DEVICE_AICPU, HOST_CPU
from simpler.task_interface import (
    CallConfig,
    ChipStorageTaskArgs,
    DataType,
    TaskArgs,
    TensorArgType,
)

from ._wire_blob import encode_blob

_F32 = 0  # DataType.FLOAT32 value


def test_alloc_shared_tensor_returns_managed_fork_handle():
    hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
    hw.init()
    captured = {}
    try:
        # alloc_shared_tensor allocates from the orchestrator's HeapRing, so it must run inside
        # an active building run — drive it through a no-submit orch fn.
        def orch(o, _args, cfg):
            captured["h"] = hw.alloc_shared_tensor((4, 8), DataType.FLOAT32)

        hw.run(hw.register(orch, kind="orch"), args=None, config=CallConfig())
        h = captured["h"]
        assert h.nbytes == 4 * 8 * 4  # prod(shape) * element_size
        # Backed by the orchestrator's HeapRing VA (FORK_SHM, no POSIX shm), runtime-managed.
        assert h.backend_kind == BackendKind.FORK_SHM
        assert h.shm is None and h.base != 0
    finally:
        hw.close()


def test_create_buffer_at_l2_needs_no_child():
    # An L2 leaf has no forked children — it materializes the ref in-process itself — so create_buffer
    # must not require a child. The handle is a usable POSIX-shm backing.
    w = Worker(WorkerSpec(2, device_id=0))
    h = w._create_buffer_locked(64)
    try:
        assert h.nbytes == 64
        assert h.shm is not None
        t = torch.frombuffer(h.shm.buf, dtype=torch.float32, count=4)
        t.fill_(3.0)
        assert t.tolist() == [3.0, 3.0, 3.0, 3.0]
        t = None
        # The level guard now admits L2: the public create_buffer no longer TypeErrors on level, it
        # reaches the READY check (this Worker is uninitialized).
        with pytest.raises(RuntimeError, match="READY"):
            w.create_buffer(64)
    finally:
        h.close()


def test_l2_run_materializes_tensor_to_chip_args():
    # An L2 leaf consumes its own Tensor args: _run_l2_materialized resolves each ref to a local base
    # and hands the runtime the ChipStorageTaskArgs POD, exactly like a chip child, minus the mailbox.
    # Capture that POD via a fake ChipWorker and read its ChipTensors to prove the materialization.
    captured = {}

    class _FakeImpl:
        def run_materialized(self, cid, args, cfg):
            captured["cid"] = cid
            captured["args"] = args

    w = Worker(WorkerSpec(2, device_id=0))
    w._chip_worker = _FakeImpl()  # type: ignore[assignment]
    h = w._create_buffer_locked(16)  # 4 x f32
    try:
        shm = h.shm
        assert shm is not None
        torch.frombuffer(shm.buf, dtype=torch.float32, count=4).fill_(7.0)
        ta = TaskArgs()
        ta.add_tensor(h.tensor(shapes=(4,), dtype=_F32), TensorArgType.INPUT)
        w._run_l2_materialized(3, ta, CallConfig())

        assert captured["cid"] == 3
        args = captured["args"]
        assert isinstance(args, ChipStorageTaskArgs)
        assert args.tensor_count() == 1
        t = args.tensor(0)
        assert tuple(t.shapes[: t.ndims]) == (4,)
        assert t.data != 0  # resolved to a real local base
        # The materialized base maps the same physical pages the owner wrote through.
        mapped = torch.frombuffer((ctypes.c_float * 4).from_address(t.data), dtype=torch.float32, count=4)
        assert mapped.tolist() == [7.0, 7.0, 7.0, 7.0]
    finally:
        h.close()
        w._close_chip_import_registry()


def test_mapped_args_from_blob_delivers_tensors_and_scalars():
    # A sub callable's args expose both the mapped tensors (args[i].buffer) and the blob's scalars
    # (args.scalar_count() / args.scalar(i)) — a sub task built with add_tensor + add_scalar reaches both.
    backing = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
    va = ctypes.addressof(backing)
    ref = wrap_fork_inherited(va, 16, mint_owner_instance_id(), 1, "L3").tensor((4,), _F32)
    blob = encode_blob([ref], (17, 99))
    buf = ctypes.create_string_buffer(blob, len(blob))
    args = ImportRegistry(ImportContext(deployment=HOST_CPU)).mapped_args_from_blob(ctypes.addressof(buf), len(blob))
    assert len(args) == 1 and args.tensor_count() == 1
    assert args.scalar_count() == 2
    assert args.scalar(0) == 17 and args.scalar(1) == 99
    assert torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4).tolist() == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize(
    "tag", [TensorArgType.INPUT, TensorArgType.OUTPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT]
)
def test_sub_receives_direction_on_shared_writable_backing(tag):
    values = torch.zeros(4, dtype=torch.uint8).share_memory_()
    backing = wrap_fork_inherited(
        values.data_ptr(),
        values.nbytes,
        mint_owner_instance_id(),
        1,
        "L3",
        access=AccessMode.READWRITE,
        backend_kind=BackendKind.FORK_SHM,
    )
    registry = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        blob = ctypes.create_string_buffer(encode_blob([backing.tensor((4,), DataType.UINT8)], tags=[tag]))
        arg = registry.mapped_args_from_blob(ctypes.addressof(blob), len(blob))[0]
        assert arg.tag == tag
        with arg.buffer.cast("B") as view:
            if tag == TensorArgType.INPUT:
                assert view.readonly
                with pytest.raises(TypeError):
                    view[0] = 7
            else:
                view[0] = 7
                assert view[0] == values[0].item() == 7
    finally:
        registry.close()
        backing.close()


def test_make_tensor_arg_keeps_the_chip_rank_limit():
    x = torch.zeros((2, 1, 1, 1, 1, 32), dtype=torch.float32)
    chip = Worker(WorkerSpec(2, device_id=0))
    host = Worker(WorkerSpec(3))
    try:
        with pytest.raises(ValueError, match=r"Tensor ndims must be in \[1, 5\], got 6"):
            chip.make_tensor_arg(x, shapes=x.shape, dtype=_F32)
        view = host.make_tensor_arg(x, shapes=x.shape, dtype=_F32)
        assert view[1].shapes == chip.make_tensor_arg(x[1], shapes=x[1].shape, dtype=_F32).shapes
    finally:
        chip.close()
        host.close()


def test_make_tensor_arg_memoizes_handle_per_storage():
    # Every ref over the same torch storage shares one handle/identity (so deps key on it); a view's
    # byte_offset places it within that backing. A plain tensor is copy-on-write across the fork, so
    # the handle is FORK_COW and read-only — only share_memory_() earns a writable grant.
    w = Worker(WorkerSpec(3))  # no init needed: make_tensor_arg only reads owner-side state
    t = torch.zeros(16, dtype=torch.float32)
    r1 = w.make_tensor_arg(t, shapes=(16,), dtype=_F32)
    r2 = w.make_tensor_arg(t[4:12], shapes=(8,), dtype=_F32)  # slice of same storage
    assert r1.buffer.backend_kind == BackendKind.FORK_COW
    assert r1.buffer.identity == r2.buffer.identity  # one memoized handle
    assert r1.byte_offset == 0
    assert r2.byte_offset == 16  # t[4:12] starts 4 float32 = 16 B into the storage
    assert len(w._fork_tensor_handles) == 1


@pytest.mark.parametrize("rewrap", [False, True], ids=["numpy", "from_numpy"])
def test_live_storage_aliases_share_permissions_host_view_and_dependencies(rewrap):
    pytest.importorskip("numpy")
    source = torch.ones(4).share_memory_()
    array = source.numpy()
    alias = torch.from_numpy(array) if rewrap else array
    result = torch.zeros_like(source).share_memory_()

    def produce(args):
        torch.frombuffer(args[0].buffer, dtype=torch.float32).fill_(9)

    def consume(args):
        values = torch.frombuffer(args[0].buffer, dtype=torch.float32)
        torch.frombuffer(args[1].buffer, dtype=torch.float32).copy_(values)

    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", worker_id=i) for i in (0, 1)])
    with Worker(spec, transport="mailbox") as worker:
        original, other, again = (worker.make_tensor_arg(x, (4,), _F32) for x in (source, alias, source))
        assert original.buffer == other.buffer == again.buffer
        writer = worker.register(produce, kind="sub")
        reader = worker.register(consume, kind="sub")
        worker.init()

        def submit(orch, args, _cfg):
            with orch.host_view(args.tensor(0)) as view:
                assert view.tolist() == [1.0] * 4
            write = TaskArgs()
            write.add_tensor(other, TensorArgType.INOUT)
            orch.submit_sub(writer, write, worker=0)
            read = TaskArgs()
            read.add_tensor(again, TensorArgType.INPUT)
            read.add_tensor(worker.make_tensor_arg(result, (4,), _F32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(reader, read, worker=1)

        inputs = TaskArgs()
        inputs.add_tensor(original, TensorArgType.INPUT)
        entry = worker.register(submit, kind="orch")
        with pytest.raises(ValueError, match="INPUT"):
            worker.run(entry, inputs)
        assert source.tolist() == [1.0] * 4
        inputs.set_tag(0, TensorArgType.INOUT)
        worker.run(entry, inputs)
        assert result.tolist() == [9.0] * 4


def test_live_storage_rejects_conflicting_extent_without_evicting_handle():
    pytest.importorskip("numpy")
    source = torch.ones(4).share_memory_()
    prefix = torch.from_numpy(source.numpy()[:2])
    with Worker(WorkerSpec(3)) as worker:
        original = worker.make_tensor_arg(source, (4,), _F32)
        with pytest.raises(ValueError, match="live Host storage"):
            worker.make_tensor_arg(prefix, (2,), _F32)
        assert worker.make_tensor_arg(source, (4,), _F32).buffer == original.buffer


def test_numpy_slice_retains_torch_storage_origin_and_permissions():
    pytest.importorskip("numpy")
    source = torch.ones(4).share_memory_()
    with Worker(WorkerSpec(3)) as worker:
        view = worker.make_tensor_arg(source.numpy()[1:], (3,), _F32)
        original = worker.make_tensor_arg(source, (4,), _F32)
        assert view.buffer == original.buffer
        assert view.byte_offset == 4
        TaskArgs().add_tensor(view, TensorArgType.INOUT)
        with pytest.raises(ValueError, match="live Host storage"):
            worker.make_tensor_arg(torch.from_numpy(source.numpy()[1:]), (3,), _F32)


def test_owner_host_is_local_to_the_materializer_and_the_submitting_worker():
    tensor = torch.zeros(4)
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(2, device_id=0)) as owner, Worker(spec, platform="a2a3sim", transport="mpi") as other:
        view = owner.make_tensor_arg(tensor, (4,), _F32)
        assert view.buffer.backend_kind == BackendKind.OWNER_HOST
        args = TaskArgs()
        args.add_tensor(view, TensorArgType.INOUT)
        assert owner._materialize_l2_args(args).tensor(0).data == tensor.data_ptr()
        for deployment in (HOST_CPU, DEVICE_AICPU):
            child = ImportContext(deployment, device_owner_instance_id=owner._owner_instance_id, mailbox=True)
            with pytest.raises(ValueError, match="owner-local"):
                ImportRegistry(child).materialize(view.buffer)
        with pytest.raises(ValueError, match="owner-local"):
            other._bind_mpi_host_buffers(args)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Host mapping permissions")
def test_mpi_private_file_numpy_alias_first_and_expired_owner(tmp_path):
    pytest.importorskip("numpy")
    path = tmp_path / "private.bin"
    path.write_bytes(bytes(16))
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, platform="a2a3sim") as worker:
        tensor = torch.from_file(str(path), shared=False, size=4, dtype=torch.float32)
        alias = torch.from_numpy(tensor.numpy())
        first = worker.make_tensor_arg(alias, (4,), _F32)
        assert first.buffer.backend_kind == BackendKind.OWNER_HOST
        assert worker.make_tensor_arg(tensor, (4,), _F32).buffer == first.buffer
        del alias
        args = TaskArgs()
        args.add_tensor(first, TensorArgType.INOUT)
        worker._bind_mpi_host_buffers(args)
        del tensor
        with pytest.raises(ValueError, match="owner-local"):
            worker._bind_mpi_host_buffers(args)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Host mapping permissions")
def test_read_only_file_cannot_be_an_owner_writeback_target(tmp_path):
    np = pytest.importorskip("numpy")
    path = tmp_path / "readonly.bin"
    path.write_bytes(bytes(16))
    mapping = np.memmap(path, dtype=np.float32, mode="r")
    tensor = torch.from_numpy(mapping)
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, platform="a2a3sim") as mpi, Worker(WorkerSpec(2, device_id=0)) as chip:
        for worker in (mpi, chip):
            view = worker.make_tensor_arg(tensor, (4,), _F32)
            TaskArgs().add_tensor(view, TensorArgType.INPUT)
            with pytest.raises(ValueError, match="access not granted"):
                TaskArgs().add_tensor(view, TensorArgType.INOUT)


def test_concurrent_first_use_publishes_one_fork_handle(monkeypatch):
    source = torch.ones(4).share_memory_()
    barrier = Barrier(2, timeout=30)
    with Worker(WorkerSpec(3)) as worker:
        classify = worker._fork_tensor_backend

        def classify_together(*args):
            barrier.wait()
            return classify(*args)

        monkeypatch.setattr(worker, "_fork_tensor_backend", classify_together)
        with ThreadPoolExecutor(max_workers=2) as pool:
            left, right = pool.map(lambda x: worker.make_tensor_arg(x, (2,), _F32), (source[:2], source[2:]))
        assert left.buffer == right.buffer
        assert (left.byte_offset, right.byte_offset) == (0, 8)
        for view in (left, right):
            TaskArgs().add_tensor(view, TensorArgType.INOUT)


def test_private_file_mapping_only_grants_forked_readers(tmp_path):
    path = tmp_path / "private.bin"
    path.write_bytes(bytes(16))
    tensor = torch.from_file(str(path), shared=False, size=4, dtype=torch.float32)
    with Worker(WorkerSpec(3)) as host, Worker(WorkerSpec(2, device_id=0)) as chip:
        whole = host.make_tensor_arg(tensor, shapes=(4,), dtype=_F32)
        view = host.make_tensor_arg(tensor[1:], shapes=(3,), dtype=_F32)
        assert whole.buffer.identity == view.buffer.identity
        assert view.byte_offset == 4
        TaskArgs().add_tensor(view, TensorArgType.INPUT)
        for direction in (TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING):
            with pytest.raises(ValueError, match="access not granted"):
                TaskArgs().add_tensor(view, direction)
            TaskArgs().add_tensor(chip.make_tensor_arg(tensor, shapes=(4,), dtype=_F32), direction)
        assert view.buffer.backend_kind == BackendKind.FORK_COW


def test_shared_file_without_vma_or_reliable_torch_metadata_is_read_only(tmp_path, monkeypatch):
    target = torch.from_file(str(tmp_path / "output.bin"), shared=True, size=4, dtype=torch.float32)
    with Worker(WorkerSpec(3), transport="mailbox") as worker:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(torch, "__version__", "2.4.1")
        view = worker.make_tensor_arg(target, shapes=(4,), dtype=_F32)
        TaskArgs().add_tensor(view, TensorArgType.INPUT)
        for direction in (TensorArgType.INOUT, TensorArgType.OUTPUT_EXISTING):
            with pytest.raises(ValueError, match="access not granted"):
                TaskArgs().add_tensor(view, direction)


def test_forked_subworker_reads_private_file_and_writes_shared_output(tmp_path):
    source_path = tmp_path / "input.bin"
    source_path.write_bytes(bytes(16))
    source = torch.from_file(str(source_path), shared=False, size=4, dtype=torch.float32)
    source.fill_(3.0)
    if sys.platform != "linux" and tuple(map(int, torch.__version__.split(".")[:2])) < (2, 5):
        target = torch.zeros_like(source).share_memory_()
    else:
        target = torch.from_file(str(tmp_path / "output.bin"), shared=True, size=4, dtype=torch.float32)
        target.zero_()

    def copy(args):
        values = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=2)
        output = torch.frombuffer(args[1].buffer, dtype=torch.float32, count=2)
        output.add_(values)

    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, transport="mailbox") as worker:
        handle = worker.register(copy, kind="sub")
        worker.init()

        def submit(orch, _args, _cfg):
            args = TaskArgs()
            args.add_tensor(worker.make_tensor_arg(source[1:3], shapes=(2,), dtype=_F32), TensorArgType.INPUT)
            args.add_tensor(worker.make_tensor_arg(target[1:3], shapes=(2,), dtype=_F32), TensorArgType.INOUT)
            orch.submit_sub(handle, args)

        entry = worker.register(submit, kind="orch")
        for value in (7.0, 13.0):
            target[1:3].fill_(value)
            worker.run(entry)
            assert target.tolist() == [0.0, value + 3.0, value + 3.0, 0.0]


def test_private_file_mapping_cannot_reuse_a_shared_grant(tmp_path):
    path = tmp_path / "reused.bin"
    path.write_bytes(bytes(16))
    with Worker(WorkerSpec(3)) as worker:
        old = torch.zeros(4, dtype=torch.float32).share_memory_()
        written = worker.make_tensor_arg(old, shapes=(4,), dtype=_F32)
        TaskArgs().add_tensor(written, TensorArgType.INOUT)
        old_handle = worker._fork_tensor_handles.pop(old.data_ptr())
        del old
        private = torch.from_file(str(path), shared=False, size=4, dtype=torch.float32)
        # Simulate the allocator reusing the released mapping's address.
        worker._fork_tensor_handles[private.data_ptr()] = old_handle
        view = worker.make_tensor_arg(private, shapes=(4,), dtype=_F32)
        with pytest.raises(ValueError, match="access not granted"):
            TaskArgs().add_tensor(view, TensorArgType.INOUT)
        assert written.buffer.identity != view.buffer.identity


def test_make_tensor_arg_share_memory_output_across_fork():
    # A pre-fork share_memory_() tensor is MAP_SHARED: a forked child's writes land in the same
    # physical pages the parent reads. make_tensor_arg names it (FORK_SHM), the sub child writes through
    # the inherited VA, and the parent sees the result — the fork-inherited read-write path.
    t = torch.zeros(4, dtype=torch.float32).share_memory_()  # allocated + shared BEFORE init/fork

    def sub_fn(args):
        a = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
        a.add_(1.0)

    hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
    handle = hw.register(sub_fn, kind="sub")
    hw.init()  # forks the sub child, inheriting t's MAP_SHARED mapping at the same VA
    try:
        t.fill_(5.0)

        def orch(o, _args, cfg):
            sa = TaskArgs()
            sa.add_tensor(hw.make_tensor_arg(t, shapes=(4,), dtype=_F32), TensorArgType.INOUT)
            o.submit_sub(handle, sa)

        hw.run(hw.register(orch, kind="orch"), args=None, config=CallConfig())
        assert torch.allclose(t, torch.full((4,), 6.0)), t.tolist()
    finally:
        hw.close()


def test_default_cpu_l3_reads_plain_tensor_across_resource_reuse():
    source = torch.arange(4, dtype=torch.float32)
    target = torch.zeros_like(source).share_memory_()
    worker = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))

    def copy(args):
        source_view = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
        target_view = torch.frombuffer(args[1].buffer, dtype=torch.float32, count=4)
        target_view.copy_(source_view)

    try:
        handle = worker.register(copy, kind="sub")
        worker.init()

        def graph(orch, _args, _config):
            args = TaskArgs()
            tensor = worker.make_tensor_arg(source, shapes=(4,), dtype=_F32)
            assert tensor.buffer.backend_kind == BackendKind.FORK_COW
            args.add_tensor(tensor, TensorArgType.INPUT)
            args.add_tensor(worker.make_tensor_arg(target, shapes=(4,), dtype=_F32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_sub(handle, args)

        root_entry = worker.register(graph, kind="orch")
        for _ in range(5):
            worker.run(root_entry)
            torch.testing.assert_close(target, source)
    finally:
        worker.close()


@pytest.mark.parametrize("shape", [(4,), (1, 1, 1, 1, 1, 1, 2, 2)])
def test_alloc_shared_tensor_managed_intermediate_deps_and_share(shape):
    # A runtime-managed HeapRing intermediate (alloc_shared_tensor) named as a Tensor: sub-A writes
    # it (INOUT → depends on the alloc slot + becomes producer), sub-B reads it (INPUT → depends on the
    # producer) and copies it into a create_buffer output the parent reads. The dep wires via the ref's
    # canonical identity; the ring VA is MAP_SHARED so B sees A's write; the slot auto-reclaims at scope
    # end (drain completes, no hang). Result crosses back via the shared `out` buffer, not a dict (the
    # subs run in forked processes).
    def producer(args):
        assert args[0].shapes == shape
        torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4).fill_(9.0)

    def consumer(args):
        src = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
        torch.frombuffer(args[1].buffer, dtype=torch.float32, count=4).copy_(src)

    hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub") for _ in range(2)]))
    ph = hw.register(producer, kind="sub")
    ch = hw.register(consumer, kind="sub")
    hw.init()
    out_t = None
    try:
        out_h = hw.create_buffer(16)  # 4 x f32 — the parent-observable output
        shm = out_h.shm
        assert shm is not None
        out_t = torch.frombuffer(shm.buf, dtype=torch.float32, count=4)
        out_t.zero_()

        def orch(o, _args, cfg):
            inter = hw.alloc_shared_tensor(shape, DataType.FLOAT32)  # worker captured in the closure
            pa = TaskArgs()
            pa.add_tensor(inter.tensor(shapes=shape, dtype=_F32), TensorArgType.INOUT)
            o.submit_sub(ph, pa)
            ca = TaskArgs()
            ca.add_tensor(inter.tensor(shapes=shape, dtype=_F32), TensorArgType.INPUT)
            ca.add_tensor(out_h.tensor(shapes=(4,), dtype=_F32), TensorArgType.OUTPUT_EXISTING)
            o.submit_sub(ch, ca)

        hw.run(hw.register(orch, kind="orch"), args=None, config=CallConfig())
        assert torch.allclose(out_t, torch.full((4,), 9.0)), out_t.tolist()
    finally:
        out_t = None
        hw.close()


def test_sub_worker_mapped_arg_readwrite():
    def sub_fn(args):
        a = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
        a.add_(1.0)  # write through the mapped shared buffer

    hw = Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]))
    handle = hw.register(sub_fn, kind="sub")
    hw.init()
    t = None
    try:
        buf_h = hw.create_buffer(16)  # 4 x float32, POSIX shm allocated post-init
        shm = buf_h.shm
        assert shm is not None
        t = torch.frombuffer(shm.buf, dtype=torch.float32, count=4)
        t.fill_(5.0)

        def orch(o, args, cfg):
            sa = TaskArgs()
            sa.add_tensor(buf_h.tensor(shapes=(4,), dtype=_F32), TensorArgType.INOUT)
            o.submit_sub(handle, sa)

        hw.run(hw.register(orch, kind="orch"), args=None, config=CallConfig())
        assert torch.allclose(t, torch.full((4,), 6.0)), t.tolist()
    finally:
        t = None
        hw.close()


def test_make_tensor_arg_remints_when_an_address_is_reused_at_a_different_size():
    """A recycled storage address is a different backing, so it must not inherit the old identity.

    The memo is keyed by address and the allocator reuses addresses. Without a size check, a later
    tensor landing where an earlier one died would borrow its handle: views sized for the new
    storage would overrun the recorded nbytes, and two unrelated buffers would key to one node in
    the dependency graph.
    """
    w = Worker(WorkerSpec(3))
    t = torch.zeros(64, dtype=torch.float32)
    base = int(t.untyped_storage().data_ptr())

    # A handle left behind by a smaller, now-dead storage that occupied this same address.
    w._fork_tensor_handles[base] = wrap_fork_inherited(
        base, 32, w._owner_instance_id, buffer_id=999, access=AccessMode.READ
    )

    ref = w.make_tensor_arg(t, shapes=(64,), dtype=_F32)
    assert ref.buffer.nbytes == 256  # the live storage, not the stale 32
    assert ref.buffer.identity.buffer_id != 999  # and a fresh identity, not the stale one


def test_make_tensor_arg_freezes_descriptor_and_enforces_rank_limits():
    w = Worker(WorkerSpec(3))
    t = torch.zeros(2, 8, dtype=torch.float32)
    base = int(t.untyped_storage().data_ptr())

    r_size = w.make_tensor_arg(t, shapes=t.shape, dtype=_F32)
    handle = w._fork_tensor_handles[base]  # noqa: SLF001
    assert handle._descriptor is not None  # noqa: SLF001

    r_tuple = w.make_tensor_arg(t, shapes=(2, 8), dtype=_F32)
    r_gen = w.make_tensor_arg(t, shapes=(s for s in (2, 8)), dtype=_F32)  # pyright: ignore[reportArgumentType]
    assert r_size == r_tuple == r_gen

    r_strided = w.make_tensor_arg(t, shapes=(2, 4), dtype=_F32, strides=(8, 1))
    assert r_strided.shapes == (2, 4)
    assert r_strided.strides == (8, 1)
    assert r_strided.buffer == r_size.buffer

    # Reused address with a different backing size must remint and freeze the new handle.
    w._fork_tensor_handles[base] = wrap_fork_inherited(  # noqa: SLF001
        base, 16, w._owner_instance_id, buffer_id=777, access=AccessMode.READ
    )
    r_reminted = w.make_tensor_arg(t, shapes=t.shape, dtype=_F32)
    assert r_reminted.buffer.nbytes == 64
    assert r_reminted.buffer.identity.buffer_id != 777
    assert w._fork_tensor_handles[base]._descriptor is not None  # noqa: SLF001

    # Manually injected closed handle must still raise ValueError.
    closed_handle = wrap_fork_inherited(base, 64, w._owner_instance_id, buffer_id=888, access=AccessMode.READ)
    closed_handle.freeze_descriptor()
    closed_handle.close()
    w._fork_tensor_handles[base] = closed_handle  # noqa: SLF001
    with pytest.raises(ValueError, match="released"):
        w.make_tensor_arg(t, shapes=t.shape, dtype=_F32)

    # A tuple subclass whose __len__ lies must still be normalized to a plain tuple before L2 rank checks.
    class _LyingTuple(tuple):
        def __len__(self) -> int:
            return 1

    lying_6d = _LyingTuple((1, 1, 1, 1, 1, 1))
    t_6d = torch.zeros((1, 1, 1, 1, 1, 1), dtype=torch.float32)
    w_l2 = Worker(WorkerSpec(2, device_id=0))
    with pytest.raises(ValueError, match="ndims"):
        w_l2.make_tensor_arg(t_6d, shapes=lying_6d, dtype=_F32)
    w_l3 = Worker(WorkerSpec(3))
    assert w_l3.make_tensor_arg(t_6d, shapes=lying_6d, dtype=_F32).shapes == (1, 1, 1, 1, 1, 1)
    t_8d = torch.zeros((1,) * 8, dtype=torch.float32)
    assert w_l3.make_tensor_arg(t_8d, shapes=(1,) * 8, dtype=_F32).shapes == (1,) * 8
