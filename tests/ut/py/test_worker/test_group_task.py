# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SUB groups and group-to-task dependencies on independent MPI processes."""

import os

from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from ._mpi_app import run_mpi_app


def _publish(args):
    pid = os.getpid()
    args[0].buffer[:8] = pid.to_bytes(8, "little")
    args[0].buffer[8] += args.scalar(0)


def _check_group(args):
    pids = [int.from_bytes(args[index].buffer[:8], "little") for index in (0, 1)]
    assert len(set(pids)) == 2 and all(pids)
    assert [args[index].buffer[8] for index in (0, 1)] == [3, 5]
    args[2].buffer[0] += 1


def group_application():
    worker = Worker.current()
    member = worker.register(_publish)
    consumer = worker.register(_check_group)
    buffers = [worker.create_buffer(9) for _ in range(3)]
    output = worker.create_buffer(1)
    try:
        args_list = []
        for buffer, value in zip(buffers, (3, 5, 7), strict=True):
            args = TaskArgs()
            args.add_tensor(buffer.tensor((9,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(value)
            args_list.append(args)
        check = TaskArgs()
        for buffer in buffers[:2]:
            check.add_tensor(buffer.tensor((9,), DataType.UINT8), TensorArgType.INPUT)
        check.add_tensor(output.tensor((1,), DataType.UINT8), TensorArgType.INOUT)

        def graph(orch, _args, _cfg):
            orch.submit_sub_group(member, args_list[:2])
            orch.submit_sub(consumer, check)
            orch.submit_sub_group(member, args_list[2:])

        worker.run(graph)
        with output.host_view() as view:
            assert bytes(view) == b"\x01"
        with buffers[2].host_view() as view:
            assert view[8] == 7
    finally:
        for buffer in (*buffers, output):
            worker.release_buffer(buffer)
        worker.unregister(consumer)
        worker.unregister(member)


def test_group_one_and_two_members_and_dependent_sub_task(monkeypatch):
    topology = MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=3)
    run_mpi_app(monkeypatch, topology, "test_worker.test_group_task:group_application")
