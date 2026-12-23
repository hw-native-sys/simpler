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
from simpler.mpi_direct_topology import _is_loopback_host
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable, Worker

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
    deployment = {
        "controller_host": local,
        "children": [{"host": host, "num_sub_workers": 1} for host in (local, st_network1_peer.host)],
    }
    with Worker(level=4, platform=st_platform, deployment=deployment, mpi_python_executable=rank_python) as worker:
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
    if args.scalar(0):
        raise ValueError("injected SubWorker failure after private update")


def _forward(orch, args, _config):
    digest = b"".join(args.scalar(i).to_bytes(8, "little") for i in range(4)).hex()
    child = TaskArgs()
    child.add_tensor(args.tensor(0), TensorArgType.INOUT)
    child.add_scalar(args.scalar(5))
    orch.submit_sub(get_inner_handle(digest), child, worker=args.scalar(4))


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.coverage_runtime("common")
@pytest.mark.direct_mpi
@pytest.mark.parametrize("parent", ["standalone", "nested", "l4"])
def test_directs_tasks_to_local_and_remote_subworkers(parent, st_platform, st_network1_peer, network1_mpi, require_mpi):
    require_mpi(native=True, default_mpich=True)
    local, rank_python = network1_mpi
    remote = st_network1_peer.host
    nested = parent == "nested"
    subworkers = {"subworker_ids": [0, 1], "subworker_ips": [None, local if nested else remote]}
    if parent == "standalone":
        placement = {"level": 3, "controller_host": local, **subworkers}
    else:
        child = {"host": remote, **subworkers} if nested else {"host": remote, "subworker_ids": [0]}
        placement = {"level": 4, "deployment": {"controller_host": local, "children": [child]}}
        if not nested:
            placement.update(subworkers)
    with Worker(platform=st_platform, mpi_python_executable=rank_python, **placement) as worker:
        stamp = worker.register(_stamp_host) if nested else worker.register(_stamp_host, workers=[0, 1])
        if nested:
            forward = worker.register(RemoteCallable(f"{__name__}:_forward"), workers=[0])
        worker.init()
        host = worker.create_buffer(_RESULT.size)

        def dispatch(target, fail=0):
            args = TaskArgs()
            args.add_tensor(host.tensor((_RESULT.size,), DataType.UINT8), TensorArgType.INOUT)
            if nested:
                for i in range(0, len(stamp.digest), 8):
                    args.add_scalar(int.from_bytes(stamp.digest[i : i + 8], "little"))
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
            dispatch(0)
            with host.host_view() as data:
                before = bytes(data)
                value, first = _RESULT.unpack_from(data)
                assert value == 42
            with pytest.raises(RuntimeError, match="injected SubWorker failure"):
                dispatch(1, fail=1)
            with host.host_view() as data:
                assert bytes(data) == before
            dispatch(1)
            with host.host_view() as data:
                value, second = _RESULT.unpack_from(data)
                assert value == 43
            controller = socket.gethostname().encode()
            on_controller, on_peer = (second, first) if nested else (first, second)
            assert on_controller.rstrip(b"\0") == controller
            assert on_peer.rstrip(b"\0") != controller
        finally:
            worker.release_buffer(host)
