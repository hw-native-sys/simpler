# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent MPI worker registries and repeated SUB dispatch."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from ._mpi_app import mpi_test_launcher, run_mpi_app


def many_sub_tasks():
    root = Worker.current()
    count = 20
    counter = root.create_buffer(1)
    outputs = root.create_buffer(count)

    def increment(args):
        args[0].buffer[0] += args.scalar(0)

    handle = root.register(increment)

    def args_for(buffer, offset, amount):
        args = TaskArgs()
        args.add_tensor(buffer.tensor((1,), DataType.UINT8, byte_offset=offset), TensorArgType.INOUT)
        args.add_scalar(amount)
        return args

    try:

        def graph(o, _args, _cfg):
            for index in range(count):
                o.submit_sub(handle, args_for(counter, 0, 1))
                o.submit_sub(handle, args_for(outputs, index, index + 1))

        root.run(graph)
        with counter.host_view() as view:
            assert view[0] == count
        with outputs.host_view() as view:
            assert bytes(view) == bytes(range(1, count + 1))
    finally:
        root.release_buffer(outputs)
        root.release_buffer(counter)
        root.unregister(handle)


def test_independent_mpi_jobs_wrap_task_slots_and_keep_all_results(monkeypatch):
    launcher = mpi_test_launcher(monkeypatch)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(
                run_mpi_app,
                None,
                MpiDirectTopology.local("a2a3sim", device_ids=[], num_sub_workers=subs),
                "test_worker.test_multi_worker:many_sub_tasks",
                launcher=launcher,
            )
            for subs in (1, 2)
        ]
        for job in jobs:
            job.result()
