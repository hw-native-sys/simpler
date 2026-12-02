# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Canonical Buffer views and PyTorch operations on a real MPI SUB rank."""

import ctypes

import pytest
import torch
from simpler.buffer import (
    AccessMode,
    BackendKind,
    ImportContext,
    ImportRegistry,
    wrap_process_local_host,
)
from simpler.comm_endpoints import HOST_CPU
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import (
    CallConfig,
    ChipStorageTaskArgs,
    DataType,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import Worker

from ._mpi_app import run_mpi_app
from ._wire_blob import encode_blob

_F32 = 0  # DataType.FLOAT32 value


def test_create_buffer_at_l2_needs_no_child():
    # An L2 leaf owns its device runtime — it materializes the ref in-process itself — so create_buffer
    # must not require a child. The handle is a usable POSIX-shm backing.
    w = Worker(level=2)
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
    # and hands the runtime the ChipStorageTaskArgs POD, in the chip owner process.
    # Capture that POD via a fake ChipWorker and read its ChipTensors to prove the materialization.
    captured = {}

    class _FakeImpl:
        def run_materialized(self, cid, args, cfg):
            captured["cid"] = cid
            captured["args"] = args

    w = Worker(level=2)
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
    owner = Worker(level=2)
    backing = owner._create_buffer_locked(16)
    registry = ImportRegistry(ImportContext(deployment=HOST_CPU))
    try:
        with backing.host_view() as view:
            view[:] = bytes((ctypes.c_float * 4)(1, 2, 3, 4))
        blob = encode_blob([backing.tensor((4,), _F32)], (17, 99))
        buf = ctypes.create_string_buffer(blob, len(blob))
        args = registry.mapped_args_from_blob(ctypes.addressof(buf), len(blob))
        assert len(args) == 1 and args.tensor_count() == 1
        assert args.scalar_count() == 2 and (args.scalar(0), args.scalar(1)) == (17, 99)
        assert torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4).tolist() == [1, 2, 3, 4]
        del args
    finally:
        registry.close()
        backing.close()


def _write(args):
    view = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
    view.fill_(args.scalar(0))


def _copy(args):
    src = torch.frombuffer(args[0].buffer, dtype=torch.float32, count=4)
    dst = torch.frombuffer(args[1].buffer, dtype=torch.float32, count=4)
    dst.copy_(src + 1)


def torch_sub_application():
    worker = Worker.current()
    output = worker.create_buffer(32)
    writer, reader = worker.register(_write), worker.register(_copy)
    try:
        with output.host_view() as view:
            tensor = torch.frombuffer(view, dtype=torch.float32)
            tensor.fill_(-4)
            complete = worker.make_tensor_arg(tensor, (8,), _F32)
            middle = worker.make_tensor_arg(tensor[2:6], (4,), _F32)
            assert complete.buffer.identity == middle.buffer.identity == output.identity
            assert complete.byte_offset == 0 and middle.byte_offset == 8
            for unrelated in (torch.zeros(4), torch.zeros(4).share_memory_()):
                with pytest.raises(ValueError, match="named storage"):
                    worker.make_tensor_arg(unrelated, (4,), _F32)

            def graph(orch, _args, _config):
                scratch = worker.alloc_shared_tensor((4,), DataType.FLOAT32)
                assert scratch.backend_kind == BackendKind.NAMED_SHM_SLICE
                assert scratch.base and scratch.nbytes == 16
                put = TaskArgs()
                put.add_tensor(scratch.tensor((4,), _F32), TensorArgType.OUTPUT_EXISTING)
                put.add_scalar(9)
                orch.submit_sub(writer, put)
                get = TaskArgs()
                get.add_tensor(scratch.tensor((4,), _F32), TensorArgType.INPUT)
                get.add_tensor(middle, TensorArgType.OUTPUT_EXISTING)
                orch.submit_sub(reader, get)

            worker.run(graph)
            assert tensor.tolist() == [-4, -4, 10, 10, 10, 10, -4, -4]
            del tensor
    finally:
        worker.unregister(reader)
        worker.unregister(writer)
        worker.release_buffer(output)


def test_sub_maps_named_torch_views_and_runtime_heap_dependencies(monkeypatch):
    topology = MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=2)
    run_mpi_app(monkeypatch, topology, "test_worker.test_sub_tensor_args:torch_sub_application")


def test_make_tensor_arg_remints_when_an_address_is_reused_at_a_different_size():
    """A recycled storage address is a different backing, so it must not inherit the old identity.

    The memo is keyed by address and the allocator reuses addresses. Without a size check, a later
    tensor landing where an earlier one died would borrow its handle: views sized for the new
    storage would overrun the recorded nbytes, and two unrelated buffers would key to one node in
    the dependency graph.
    """
    w = Worker(level=2)
    t = torch.zeros(64, dtype=torch.float32)
    base = int(t.untyped_storage().data_ptr())

    # A handle left behind by a smaller, now-dead storage that occupied this same address.
    w._local_tensor_handles[base] = wrap_process_local_host(
        base, 32, w._owner_instance_id, buffer_id=999, access=AccessMode.READ
    )

    ref = w.make_tensor_arg(t, shapes=(64,), dtype=_F32)
    assert ref.buffer.nbytes == 256  # the live storage, not the stale 32
    assert ref.buffer.identity.buffer_id != 999  # and a fresh identity, not the stale one
