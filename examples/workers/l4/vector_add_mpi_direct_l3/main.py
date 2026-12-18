#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run one L4 MPI rank with local-host and remote-host real L3 MPI ranks."""

from __future__ import annotations

import contextlib
import ctypes
from pathlib import Path
from typing import Any

from simpler.callable_identity import CallableHandle
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    DataType,
    RemoteTensorRef,
    TaskArgs,
    TensorArgType,
)

from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

ELEMENTS = 128 * 128
NBYTES = ELEMENTS * ctypes.sizeof(ctypes.c_float)
FloatArray = ctypes.c_float * ELEMENTS
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def remote_l3_vector_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    chip_handle = args.handle(0)
    chip_args = TaskArgs()
    chip_args.add_tensor(args.tensor(0), TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(1), TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(2), TensorArgType.OUTPUT_EXISTING)
    _REMOTE_KEEPALIVE[:] = [chip_args]
    orch.submit_next_level(chip_handle, chip_args, cfg, worker=args.scalar(0))


def _build_chip_callable(platform: str, runtime: str, *, cache_only: bool = False) -> ChipCallable:
    kernels = Path(__file__).resolve().parents[2] / "l3" / "multi_chip_dispatch" / "kernels"
    signature = [ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT]
    spec = {
        "orchestration": {
            "source": str(kernels / "orchestration" / "vector_add_orch.cpp"),
            "function_name": "vector_add_orchestration",
            "config_name": "vector_add_orchestration_config",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(kernels / "aiv" / "vector_add_kernel.cpp"),
                "core_type": "aiv",
                "signature": signature,
            }
        ],
    }
    key = l3_compile_cache_key("vector_add_mpi_direct_l3", "_build_chip_callable", "vector_add", platform, runtime)
    return compile_chip_callable_spec(spec, platform, runtime, key, cache_only=cache_only)


def _array(value: float) -> Any:
    return FloatArray(*([value] * ELEMENTS))


def _task_args(handles, chip: CallableHandle) -> TaskArgs:
    args = TaskArgs()
    for index, handle in enumerate(handles):
        direction = TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT
        args.add_tensor(RemoteTensorRef(handle, shape=(ELEMENTS,), dtype=DataType.FLOAT32), direction)
    args.add_scalar(0)  # L2 worker on the selected L3
    args.add_handle(chip)
    return args


def run(worker, program) -> None:
    """Start the declared tree and verify one vector task per L3."""
    nodes = worker.topology.workers
    worker_ids = [node.worker_id for node in nodes]
    allocations = []
    keepalive: list[TaskArgs] = []
    try:
        chips = {node.worker_id: worker.register(program, subtree=node) for node in nodes}
        remote_handle = worker.register(remote_l3_vector_orch, workers=nodes)
        worker.init()

        expected: dict[int, tuple[Any, float]] = {}
        task_inputs: dict[int, list] = {}
        for index, worker_id in enumerate(worker_ids):
            lhs = float(2 + index * 4)
            rhs = float(3 + index * 4)
            handles = [worker.remote_malloc(worker=worker_id, nbytes=NBYTES) for _ in range(3)]
            allocations.extend(handles)
            worker.remote_copy_to(handles[0], _array(lhs), NBYTES)
            worker.remote_copy_to(handles[1], _array(rhs), NBYTES)
            worker.remote_copy_to(handles[2], _array(0.0), NBYTES)
            task_inputs[worker_id] = handles
            expected[worker_id] = (_array(0.0), lhs + rhs)

        members = [(node.worker_id, chip.worker_id) for node in nodes for chip in node.workers]

        def parent_orch(orch, _args, cfg):
            orch.allocate_domain(name="vector-add-mpi-direct-l3", members=members, window_size=1024 * 1024)
            local_args = [_task_args(task_inputs[worker_id], chips[worker_id]) for worker_id in worker_ids]
            keepalive[:] = local_args
            for worker_id, task_args in zip(worker_ids, local_args):
                orch.submit_next_level(remote_handle, task_args, cfg, worker=worker_id)

        worker.run(parent_orch)

        for worker_id, handles in task_inputs.items():
            output, wanted = expected[worker_id]
            worker.remote_copy_from(handles[2], output, NBYTES)
            max_diff = max(abs(float(output[index]) - wanted) for index in range(ELEMENTS))
            if max_diff > 1e-5:
                raise AssertionError(f"worker {worker_id} vector result mismatch: max_diff={max_diff}")
        print("vector_add_mpi_direct_l3 passed")
    finally:
        keepalive.clear()
        for handle in reversed(allocations):
            with contextlib.suppress(Exception):
                worker.remote_free(handle)


def main() -> int:
    args = parse_args(__doc__, "0,1")
    program = _build_chip_callable(args.platform, args.runtime)
    with make_worker(**vars(args)) as worker:
        run(worker, program)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
