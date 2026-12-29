# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise Direct MPI SubWorkers and resident L3 buffers on two hosts without devices."""

import ctypes
import socket
import struct
from contextlib import ExitStack

import pytest
from simpler import Worker, WorkerSpec
from simpler.mpi_direct_topology import _is_loopback_host
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level

_RESULT = struct.Struct("<q256s")


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.coverage_runtime("common")
@pytest.mark.direct_mpi
def test_resident_buffers_on_cpu_l3s(st_platform, st_network1_peer, network1_mpi, require_mpi):
    require_mpi(native=True, default_mpich=True)
    local, rank_python = network1_mpi
    assert st_network1_peer.host != local and not _is_loopback_host(st_network1_peer.host), "expected two hosts"
    stages = [WorkerSpec(3, host=host, children=[WorkerSpec(kind="sub")]) for host in (local, st_network1_peer.host)]
    spec = WorkerSpec(4, host=local, children=stages)
    with Worker(spec, platform=st_platform, transport="mpi", mpi_python_executable=rank_python) as worker:
        worker.init()
        with ExitStack() as allocations:
            buffers = []
            for target in (0, 1):
                value = ctypes.c_uint64(42 + target)
                buf = worker.remote_malloc(worker=target, nbytes=ctypes.sizeof(value))
                allocations.callback(worker.remote_free, buf)
                assert buf.owner_worker_id == target
                worker.remote_copy_to(buf, value, buf.nbytes)
                buffers.append(buf)

            # Both ranks may issue the same allocation ID. Keep both live until readback.
            for target, buf in enumerate(buffers):
                result = ctypes.c_uint64()
                worker.remote_copy_from(buf, result, buf.nbytes)
                assert result.value == 42 + target
        assert all(buf.released for buf in buffers)


def _stamp_host(args):
    data = args[0].buffer
    value, _ = _RESULT.unpack_from(data)
    _RESULT.pack_into(data, 0, value + 1, socket.gethostname().encode())
    if len(data) > _RESULT.size:
        tail = len(data) - 1
        struct.pack_into("B", data, tail, struct.unpack_from("B", data, tail)[0] + 1)
    if args.scalar(0):
        raise ValueError("injected SubWorker failure after update")


def _forward(orch, args, _config):
    child = TaskArgs()
    child.add_tensor(args.tensor(0), TensorArgType.INOUT)
    child.add_scalar(args.scalar(1))
    orch.submit_sub(args.handle(0), child, worker=args.scalar(0))


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.coverage_runtime("common")
@pytest.mark.direct_mpi
@pytest.mark.parametrize("parent", ["standalone", "nested", "l4"])
@pytest.mark.parametrize("size", [_RESULT.size, 16 << 20], ids=["inline", "chunked"])
def test_directs_tasks_to_local_and_remote_subworkers(
    parent, size, st_platform, st_network1_peer, network1_mpi, require_mpi
):
    require_mpi(native=True, default_mpich=True)
    local, rank_python = network1_mpi
    remote = st_network1_peer.host
    nested = parent == "nested"
    pool = [WorkerSpec(kind="sub"), WorkerSpec(kind="sub", host=local if nested else remote)]
    if parent == "standalone":
        spec = WorkerSpec(3, host=local, children=pool)
    else:
        stage = WorkerSpec(3, name="stage", host=remote, children=pool if nested else [WorkerSpec(kind="sub")])
        spec = WorkerSpec(4, host=local, children=[stage] if nested else [stage, *pool])
    with Worker(spec, platform=st_platform, transport="mpi", mpi_python_executable=rank_python) as worker:
        scope = worker.child("stage") if nested else worker
        stamp = scope.register(_stamp_host, children=scope.topology.subworkers)
        if nested:
            forward = scope.register(_forward, kind="orch")
        worker.init()
        host = worker.create_buffer(size)

        def dispatch(target, fail=0):
            args = TaskArgs()
            args.add_tensor(host.tensor((size,), DataType.UINT8), TensorArgType.INOUT)
            if nested:
                args.add_handle(stamp)
                args.add_scalar(target)
                args.add_scalar(fail)
                worker.run(
                    worker.register(
                        lambda orch, _args, config: orch.submit_next_level(forward, args, config, worker=0), kind="orch"
                    )
                )
            else:
                args.add_scalar(fail)
                worker.run(
                    worker.register(
                        lambda orch, _args, _config: orch.submit_sub(stamp, args, worker=target), kind="orch"
                    )
                )

        try:
            with host.host_view() as data:
                _RESULT.pack_into(data, 0, 41, b"")
                if size > _RESULT.size:
                    data[-1] = 73
            dispatch(0)
            with host.host_view() as data:
                before = bytes(data)
                value, first = _RESULT.unpack_from(data)
                assert value == 42
            with pytest.raises(RuntimeError, match="injected SubWorker failure"):
                dispatch(1, fail=1)
            with host.host_view() as data:
                assert bytes(data) == before
            with pytest.raises(RuntimeError, match="injected SubWorker failure"):
                dispatch(0, fail=1)
            with host.host_view() as data:
                # The nested case still crosses a copy boundary on the outer hop.
                if nested:
                    assert bytes(data) == before
                else:
                    assert _RESULT.unpack_from(data)[0] == 43
                    data[:] = before
            dispatch(1)
            with host.host_view() as data:
                value, second = _RESULT.unpack_from(data)
                assert value == 43
                if size > _RESULT.size:
                    assert data[-1] == 75
            controller = socket.gethostname().encode()
            on_controller, on_peer = (second, first) if nested else (first, second)
            assert on_controller.rstrip(b"\0") == controller
            assert on_peer.rstrip(b"\0") != controller
        finally:
            worker.release_buffer(host)
