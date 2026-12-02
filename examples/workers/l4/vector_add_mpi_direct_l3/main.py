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

from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    RemoteTensorRef,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import RemoteCallable

from examples.workers.l4.mpi_tree import parse_tree_args, run_tree
from examples.workers.l4.prepare_images import controller_chip
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

CONTROLLER_TARGET = "examples.workers.l4.vector_add_mpi_direct_l3.main:controller"
REMOTE_ORCH_TARGET = "examples.workers.l4.vector_add_mpi_direct_l3.main:remote_l3_vector_orch"
ELEMENTS = 128 * 128
NBYTES = ELEMENTS * ctypes.sizeof(ctypes.c_float)
FloatArray = ctypes.c_float * ELEMENTS
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def _digest_from_args(args: TaskArgs) -> bytes:
    return b"".join(int(args.scalar(index)).to_bytes(8, "little", signed=False) for index in range(4))


def remote_l3_vector_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    chip_handle = get_inner_handle(_digest_from_args(args).hex())
    chip_args = TaskArgs()
    chip_args.add_tensor(args.tensor(0), TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(1), TensorArgType.INPUT)
    chip_args.add_tensor(args.tensor(2), TensorArgType.OUTPUT_EXISTING)
    _REMOTE_KEEPALIVE[:] = [chip_args]
    orch.submit_next_level(chip_handle, chip_args, cfg, worker=0)


def _build_chip_callable(platform: str, runtime: str, *, tiled: bool = False) -> ChipCallable:
    root = Path(__file__).resolve().parents[4]
    kernels = root / "examples" / "workers" / "l3" / "multi_chip_dispatch" / "kernels"
    compiler = KernelCompiler(platform=platform)
    kernel = compiler.compile_incore(
        source_path=str(kernels / "aiv" / "vector_add_kernel.cpp"),
        core_type="aiv",
        pto_isa_root=ensure_pto_isa_root(),
        extra_include_dirs=compiler.get_orchestration_include_dirs(runtime),
    )
    orchestration = compiler.compile_orchestration(
        runtime_name=runtime,
        source_path=str(kernels / "orchestration" / ("tiled_vector_add_orch.cpp" if tiled else "vector_add_orch.cpp")),
    )
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        func_name="vector_add_orchestration",
        config_name="vector_add_orchestration_config",
        binary=orchestration,
        children=[
            (
                0,
                CoreCallable.build(
                    signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
                    binary=kernel if platform.endswith("sim") else extract_text_section(kernel),
                ),
            )
        ],
    )


def _array(value: float) -> Any:
    return FloatArray(*([value] * ELEMENTS))


def _task_args(handles, digest: bytes) -> TaskArgs:
    args = TaskArgs()
    for index, handle in enumerate(handles):
        direction = TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT
        args.add_tensor(RemoteTensorRef(handle, shape=(ELEMENTS,), dtype=DataType.FLOAT32), direction)
    for offset in range(0, len(digest), 8):
        args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little", signed=False))
    return args


def controller(context) -> None:
    """Rank-0 controller invoked by ``simpler.mpi_direct_runtime``."""
    executors = context.topology.children_of(0)
    if len(executors) != 2 or any(spec.level != 3 for spec in executors):
        raise ValueError("vector_add_mpi_direct_l3 requires exactly two L3 executor ranks")
    worker_ids = tuple(spec.worker_id for spec in executors)
    worker = context.create_worker(
        num_sub_workers=0,
        startup_timeout_s=context.topology.startup_timeout_s,
        remote_session_timeout_s=context.topology.session_timeout_s,
    )
    allocations = []
    keepalive: list[TaskArgs] = []
    try:
        chip_handle = worker.register(controller_chip(context, "vector_add"))
        remote_handle = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=list(worker_ids))
        worker.init()

        digest = bytes(chip_handle.digest)
        expected: dict[int, tuple[Any, float]] = {}
        task_inputs: dict[int, list] = {}
        for index, worker_id in enumerate(worker_ids):
            lhs = float(2 + index * 4)
            rhs = float(3 + index * 4)
            handles = [worker.remote_malloc(worker=worker_id, nbytes=NBYTES) for _ in range(3)]
            allocations.extend(handles)
            worker.remote_copy_to(handles[0], _array(lhs), NBYTES)
            worker.remote_copy_to(handles[1], _array(rhs), NBYTES)
            worker.remote_copy_to(handles[2], _array(float("nan")), NBYTES)
            task_inputs[worker_id] = handles
            expected[worker_id] = (_array(0.0), lhs + rhs)

        members = tuple(
            (spec.worker_id, chip.worker_id) for spec in executors for chip in context.topology.children_of(spec.rank)
        )

        def parent_orch(orch, _args, cfg):
            orch.allocate_global_domain(
                name="vector-add-mpi-direct-l3",
                members=members,
                window_size=1024 * 1024,
            )
            local_args = [_task_args(task_inputs[worker_id], digest) for worker_id in worker_ids]
            keepalive[:] = local_args
            for worker_id, task_args in zip(worker_ids, local_args):
                orch.submit_next_level(remote_handle, task_args, cfg, worker=worker_id)

        config = CallConfig()
        config.aicpu_thread_num = 2
        worker.run(parent_orch, config=config)

        for worker_id, handles in task_inputs.items():
            output, wanted = expected[worker_id]
            worker.remote_copy_from(handles[2], output, NBYTES)
            for index, value in enumerate(output):
                if value != wanted:
                    raise AssertionError(f"worker {worker_id} output[{index}]={value}, expected {wanted}")
        print("vector_add_mpi_direct_l3 passed")
    finally:
        keepalive.clear()
        for handle in reversed(allocations):
            with contextlib.suppress(Exception):
                worker.remote_free(handle)


def run(**kwargs) -> int:
    return run_tree(CONTROLLER_TARGET, **kwargs)


def main() -> int:
    return run(**vars(parse_tree_args(__doc__)))


if __name__ == "__main__":
    raise SystemExit(main())
