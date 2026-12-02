# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Error delivery for MPI SUB tasks and nested L4 orchestration."""

import time

import pytest
from simpler.callable_identity import build_python_import_descriptor, compute_callable_hashid
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from ._mpi_app import inner_sub_callable, run_mpi_app


class SentinelError(ValueError):
    pass


def _fail(_args):
    raise SentinelError("boom-from-sub")


def _increment(args):
    args[0].buffer[0] += 1


def sub_errors():
    root = Worker.current()
    bad, good = root.register(_fail), root.register(_increment)
    out = root.create_buffer(1)
    args = TaskArgs()
    args.add_tensor(out.tensor((1,), DataType.UINT8), TensorArgType.INOUT)
    try:

        def graph_error(_o, _args, _cfg):
            raise SentinelError("graph-build-failure")

        with pytest.raises(SentinelError, match="graph-build-failure"):
            root.run(graph_error)
        with pytest.raises(TypeError, match="CallableHandle returned by Worker.register"):
            root.run(lambda o, _arg, _cfg: o.submit_sub(42))

        def fail_fast(o, _args, _cfg):
            o.submit_sub(bad)
            deadline = time.monotonic() + 10
            while not o._o._current_run_failed_for_test():
                if time.monotonic() >= deadline:
                    pytest.fail("child failure never reached its current orchestration run")
                time.sleep(0.001)
            o.submit_sub(bad)

        with pytest.raises(RuntimeError, match="sub_worker: SentinelError: boom-from-sub"):
            root.run(fail_fast)
        for _ in range(2):
            root.run(lambda o, _args, _cfg: o.submit_sub(good, args))
        with out.host_view() as view:
            assert bytes(view) == b"\x02"
    finally:
        root.release_buffer(out)
        root.unregister(good)
        root.unregister(bad)


def _nested_graph(orch, _args, _cfg):
    digest = compute_callable_hashid(build_python_import_descriptor(_fail.__module__, _fail.__qualname__))
    orch.submit_sub(get_inner_handle(digest))


def nested_error():
    root = Worker.current()
    with inner_sub_callable(root, _fail):
        handle = root.register(_nested_graph)
        try:
            with pytest.raises(RuntimeError, match="SentinelError: boom-from-sub"):
                root.run(lambda o, _args, cfg: o.submit_next_level(handle, TaskArgs(), cfg, worker=0))
        finally:
            root.unregister(handle)


@pytest.mark.parametrize("nested", [False, True])
def test_mpi_sub_error_delivery(monkeypatch, nested):
    if nested:
        topology = MpiDirectTopology.from_dict(
            {
                "controller_host": "localhost",
                "executor_ranks": [
                    {"rank": 1, "worker_id": 0, "host": "localhost", "platform": "a2a3sim", "num_sub_workers": 1},
                ],
            }
        )
    else:
        topology = MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=1)
    entry = "nested_error" if nested else "sub_errors"
    run_mpi_app(monkeypatch, topology, f"test_worker.test_error_propagation:{entry}")
