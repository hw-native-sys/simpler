# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Direct MPI SubWorker placement across two hosts without allocating any devices."""

import socket
import struct

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestLevel, scene_level

_RESULT = struct.Struct("<q256s")


def _stamp_host(args):
    data = args[0].buffer
    value, _ = _RESULT.unpack_from(data)
    _RESULT.pack_into(data, 0, value + 1, socket.gethostname().encode())
    if args.scalar(0):
        raise ValueError("injected SubWorker failure after private update")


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
def test_directs_tasks_to_local_and_remote_subworkers(parent, st_platform, st_network1_peer, network1_mpi, require_mpi):
    require_mpi(native=True, default_mpich=True)
    local, rank_python = network1_mpi
    remote = st_network1_peer.host
    nested = parent == "nested"
    subworkers = [WorkerSpec(kind="sub"), WorkerSpec(kind="sub", host=local if nested else remote)]
    if parent == "standalone":
        spec = WorkerSpec(3, host=local, children=subworkers)
    else:
        child = WorkerSpec(3, host=remote, children=subworkers if nested else [WorkerSpec(kind="sub")])
        spec = WorkerSpec(4, host=local, children=[child, *([] if nested else subworkers)])
    with Worker(spec, platform=st_platform, transport="mpi", mpi_python_executable=rank_python) as worker:
        if nested:
            (node,) = worker.topology.workers
            stamp = worker.register(_stamp_host, subtree=node, workers=node.subworkers)
            forward = worker.register(_forward, workers=[node])
        else:
            stamp = worker.register(_stamp_host, workers=worker.topology.subworkers)
        worker.init()
        host = worker.create_buffer(_RESULT.size)

        def dispatch(target, fail=0):
            args = TaskArgs()
            args.add_tensor(host.tensor((_RESULT.size,), DataType.UINT8), TensorArgType.INOUT)
            if nested:
                args.add_scalar(target)
                args.add_scalar(fail)
                args.add_handle(stamp)
                worker.run(lambda orch, _args, config: orch.submit_next_level(forward, args, config, worker=node))
            else:
                args.add_scalar(fail)
                worker.run(lambda orch, _args, _config: orch.submit_sub(stamp, args, worker=target))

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
