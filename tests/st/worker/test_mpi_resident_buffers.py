# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Submit resident Host buffers directly to a Direct MPI L2."""

import ctypes
import math
from contextlib import ExitStack
from functools import partial

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, RemoteTensorRef, TaskArgs, TensorArgType

from examples.workers.l2.framework_kernel.alias_inout import SHAPE, _compile
from simpler_setup import SceneTestLevel, scene_level

_RUNTIME = "tensormap_and_ringbuffer"


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3sim", "a2a3", "a5sim", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.precompile(prepare=partial(_compile, _RUNTIME))
def test_remote_malloc_input_and_inout(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    program = _compile(_RUNTIME, st_platform)
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=st_device_ids[0])])
    count = math.prod(SHAPE)
    tile = ctypes.c_float * count
    size = ctypes.sizeof(tile)

    with Worker(spec, platform=st_platform, runtime=_RUNTIME, transport="mpi") as worker, ExitStack() as allocations:
        chip = worker.register(program)
        worker.init()
        source = worker.remote_malloc(worker=0, nbytes=size)
        allocations.callback(worker.remote_free, source)
        target = worker.remote_malloc(worker=0, nbytes=size)
        allocations.callback(worker.remote_free, target)
        task = TaskArgs()
        task.add_tensor(RemoteTensorRef(source, shape=SHAPE, dtype=DataType.FLOAT32), TensorArgType.INPUT)
        task.add_tensor(RemoteTensorRef(target, shape=SHAPE, dtype=DataType.FLOAT32), TensorArgType.INOUT)

        def submit(orch, _args, config):
            orch.submit_next_level(chip, task, config, worker=0)

        entry = worker.register(submit, kind="orch")
        worker.remote_copy_to(target, tile(*([7.0] * count)), size)
        result = tile()
        for value, expected in ((5.0, 12.0), (3.0, 15.0)):
            worker.remote_copy_to(source, tile(*([value] * count)), size)
            worker.run(entry)
            worker.remote_copy_from(target, result, size)
            assert list(result) == [expected] * count
