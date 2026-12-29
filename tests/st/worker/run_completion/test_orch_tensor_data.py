# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3 produces an L4 output before consuming it in L2."""

import struct
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TaskCompletion, TensorArgType

from simpler_setup.scene_test import compile_chip_callable_spec

_RUNTIME = "host_build_graph"
_COUNT = 256
_FRAME = struct.Struct(f"={_COUNT + 2}f")


def _vector_add(platform):
    examples = Path(__file__).resolve().parents[4] / "examples/workers"
    signature = [D.IN, D.IN, D.OUT]
    spec = {
        "orchestration": {
            "source": str(examples / "l2/framework_kernel/kernels/lifecycle_orchestration.cpp"),
            "function_name": "framework_owner_x",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(examples / "l4/compute_then_tload_mixed_l3/kernels/aiv/local_add_kernel.cpp"),
                "core_type": "aiv",
                "signature": signature,
            }
        ],
    }
    return compile_chip_callable_spec(spec, platform, _RUNTIME, (__name__, platform))


def _produce_and_add(orch, args, cfg):
    source, blocks, result = (args.tensor(i) for i in range(3))
    assert args.tag(1) == TensorArgType.OUTPUT
    assert args.tag(2) == TensorArgType.OUTPUT_EXISTING
    with pytest.raises(ValueError):
        orch.set_tensor_data(source[1:], (0,), 0)

    count = orch.get_tensor_data(source, (0,))
    for i in range(_COUNT):
        orch.set_tensor_data(blocks, (i,), count + i)
    assert orch.get_tensor_data(blocks, (_COUNT - 1,)) == count + _COUNT - 1

    task = TaskArgs()
    task.add_tensor(source, TensorArgType.INPUT)
    task.add_tensor(blocks, TensorArgType.INPUT)
    task.add_tensor(result, TensorArgType.OUTPUT_EXISTING)
    done = TaskCompletion()
    orch.submit_next_level(args.handle(0), task, cfg, worker=0, completion=done)
    assert done.wait(timeout=30)
    assert orch.get_tensor_data(result, (0,)) == 2 * count


@pytest.mark.platforms(["a2a3sim", "a5sim", "a2a3", "a5"])
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.device_count(1)
@pytest.mark.precompile(prepare=_vector_add)
@pytest.mark.parametrize("transport", ["mailbox", pytest.param("mpi", marks=pytest.mark.direct_mpi)])
def test_output_becomes_child_input(st_platform, st_device_ids, require_mpi, transport):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    chip = WorkerSpec(2, device_id=int(st_device_ids[0]))
    spec = WorkerSpec(4, children=[WorkerSpec(3, worker_id=7, children=[chip])])
    with Worker(spec, platform=st_platform, runtime=_RUNTIME, transport=transport) as root:
        add = root.register(_vector_add(st_platform))
        child = root.register(_produce_and_add, kind="orch", level=3)

        def dispatch(orch, args, cfg):
            orch.submit_next_level(child, args, cfg, worker=7)

        entry = root.register(dispatch, kind="orch")
        root.init()
        source, blocks, result = (root.create_buffer(_FRAME.size) for _ in range(3))
        args = TaskArgs()
        args.add_handle(add)

        def interior(data):
            return data.tensor((_COUNT,), DataType.FLOAT32, byte_offset=4)

        args.add_tensor(interior(source), TensorArgType.INPUT)
        args.add_tensor(interior(blocks), TensorArgType.OUTPUT)
        args.add_tensor(interior(result), TensorArgType.OUTPUT_EXISTING)

        for count in (2, 13):
            for data, value in ((source, count), (blocks, -1), (result, -1)):
                with data.host_view() as view:
                    _FRAME.pack_into(view, 0, -3, *([value] * _COUNT), -7)
            root.run(entry, args=args)
            for data, base in ((blocks, count), (result, 2 * count)):
                with data.host_view() as view:
                    assert _FRAME.unpack(view) == (-3, *(base + i for i in range(_COUNT)), -7)
