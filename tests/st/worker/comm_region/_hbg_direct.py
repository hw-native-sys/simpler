# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise A3 HBG over both Direct MPI Worker entry points."""

import ctypes
from contextlib import ExitStack
from struct import Struct

from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType, TensorTransfer

from examples.workers.l2.framework_kernel.value_arguments import _compile as _compile_framework_host_values

_RUNTIME = "host_build_graph"
_SIZE = 128 * 128
_VALUES = Struct(f"<{_SIZE}f")
_TAGS = (TensorArgType.INPUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING)


def build_hbg_callable(platform):
    from tests.st.a2a3.host_build_graph.vector_example.test_vector_example import (  # noqa: PLC0415
        TestVectorExampleHostBuildGraph as _HbgVectorScene,
    )

    return _HbgVectorScene().build_callable(platform), _compile_framework_host_values(
        _RUNTIME, platform, host_control=True
    )


def _forward(orch, args, config):
    task = TaskArgs()
    for index in range(args.tensor_count()):
        task.add_tensor(args.tensor(index), args.tag(index), transfer=args.transfer(index))
    for index in range(args.scalar_count()):
        task.add_scalar(int(args.scalar(index)))
    orch.submit_next_level(args.handle(0), task, config, worker=0)


def _run_golden(worker, worker_ids, target, chips):
    for round_id in (1, 2):
        with ExitStack() as stack:
            frames = []
            outputs = []
            for worker_id in worker_ids:
                values = (float(round_id), float(worker_id + 3), -1.0)
                args = TaskArgs()
                device_output = None
                for value, tag in zip(values, _TAGS):
                    host = worker.create_buffer(_VALUES.size)
                    stack.callback(worker.release_buffer, host)
                    with host.host_view() as view:
                        view[:] = _VALUES.pack(*([value] * _SIZE))
                    buffer = host
                    if not chips:
                        memory = worker.device_memory(worker_id=worker_id)
                        buffer = memory.malloc(_VALUES.size)
                        stack.callback(memory.free, buffer)
                        assert buffer.base == 0
                        worker.copy_to(buffer, host)
                        device_output = buffer
                    args.add_tensor(buffer.tensor((_SIZE,), DataType.FLOAT32), tag)
                if chips:
                    args.add_handle(chips[worker_id])
                frames.append(args)
                outputs.append((host, device_output, (values[0] + values[1] + 1) * (values[0] + values[1] + 2)))

            def orchestrate(orch, _args, cfg):
                if len(worker_ids) == 1:
                    orch.submit_next_level(target, frames[0], cfg, worker=worker_ids[0])
                else:
                    orch.submit_next_level_group(target, frames, cfg, workers=list(orch.topology.workers))

            worker.run(orchestrate)
            for index, (host, device_output, expected) in enumerate(outputs):
                if device_output is not None:
                    worker.copy_from(host, device_output)
                with host.host_view() as view:
                    assert _VALUES.unpack(view) == (expected,) * _SIZE
                print(f"S5_HBG_GOLDEN worker={worker_ids[index]} round={round_id} expected={expected}", flush=True)


def _run_host_control(worker, worker_ids, target, chips):
    values = Struct("<4096f")
    with ExitStack() as stack:
        frames = []
        outputs = []
        for index, destination in enumerate(worker_ids):
            control = 7 + 2 * index
            buffers = []
            for data in (values.pack(*([2.0] * 4096)), values.pack(*([-1.0] * 4096)), Struct("<i").pack(control)):
                buf = worker.create_buffer(len(data))
                stack.callback(worker.release_buffer, buf)
                with buf.host_view() as view:
                    view[:] = data
                buffers.append(buf)
            args = TaskArgs()
            args.add_tensor(buffers[0].tensor((64, 64), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(buffers[1].tensor((64, 64), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_tensor(buffers[2].tensor((1,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE)
            for scalar in (ctypes.c_float(2.0), ctypes.c_int8(3), ctypes.c_uint64(1), ctypes.c_double(0.0)):
                args.add_scalar(scalar)
            if chips:
                args.add_handle(chips[destination])
            frames.append(args)
            outputs.append((destination, buffers[1], 15.0 + 2 * index))

        def orchestrate(orch, _args, cfg):
            if len(worker_ids) == 1:
                orch.submit_next_level(target, frames[0], cfg, worker=worker_ids[0])
            else:
                orch.submit_next_level_group(target, frames, cfg, workers=list(orch.topology.workers))

        worker.run(orchestrate)
        for destination, output, expected in outputs:
            with output.host_view() as view:
                assert values.unpack(view) == (expected,) * 4096
            print(f"S5_HBG_CONTROL_GOLDEN worker={destination} expected={expected}", flush=True)


def check_hbg_tree(chips, *, platform, spec: WorkerSpec):
    nested = spec.level == 4
    with Worker(spec, platform=platform, runtime=_RUNTIME, transport="mpi") as worker:
        nodes = worker.topology.workers
        worker_ids = tuple(node.worker_id for node in nodes)
        dispatcher = worker.register(_forward, workers=nodes) if nested else None

        def register(chip):
            if dispatcher is None:
                return worker.register(chip), {}
            return dispatcher, {node.worker_id: worker.register(chip, subtree=node) for node in nodes}

        golden, control = map(register, chips)
        worker.init()
        launch = worker._owned_mpi_launch  # noqa: SLF001 -- check that both public entries selected MPI.
        assert launch is not None
        assert all(rank.runtime == _RUNTIME for rank in launch.topology.executors)
        _run_golden(worker, worker_ids, *golden)
        _run_host_control(worker, worker_ids, *control)
    print(f"S5_HBG_CLOSED workers={len(worker_ids)}", flush=True)
