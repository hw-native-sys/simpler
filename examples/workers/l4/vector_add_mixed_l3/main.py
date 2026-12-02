#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run L4 -> one local L3 and one remote L3, each executing a two-NPU vector group."""

from __future__ import annotations

import ctypes
import math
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

REMOTE_ORCH_TARGET = "examples.workers.l4.vector_add_mixed_l3.main:remote_l3_group_orch"
ELEMENTS = 128 * 128
FLOAT_NBYTES = ctypes.sizeof(ctypes.c_float)
TENSOR_NBYTES = ELEMENTS * FLOAT_NBYTES
FloatArray = ctypes.c_float * ELEMENTS
_group = None


def _digest_from_scalars(args: TaskArgs) -> bytes:
    return b"".join(int(args.scalar(index)).to_bytes(8, "little") for index in range(4))


def _build_vector_chip_callable(platform: str, runtime: str) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    orch_source = kernels / "orchestration" / "vector_add_mixed_l3_orchestration.cpp"
    aiv_sources = (
        kernels / "aiv" / "kernel_add.cpp",
        kernels / "aiv" / "kernel_add_scalar.cpp",
        kernels / "aiv" / "kernel_mul.cpp",
    )

    compiler = KernelCompiler(platform=platform)
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = compiler.get_orchestration_include_dirs(runtime)
    include_dirs = list(include_dirs) + [str(compiler.project_root / "src" / "common")]

    def compile_aiv(source: Path) -> bytes:
        binary = compiler.compile_incore(
            source_path=str(source),
            core_type="aiv",
            pto_isa_root=pto_isa_root,
            extra_include_dirs=include_dirs,
        )
        return binary if platform.endswith("sim") else extract_text_section(binary)

    children = (
        (
            0,
            CoreCallable.build(
                signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
                binary=compile_aiv(aiv_sources[0]),
            ),
        ),
        (
            1,
            CoreCallable.build(
                signature=[ArgDirection.IN, ArgDirection.OUT],
                binary=compile_aiv(aiv_sources[1]),
            ),
        ),
        (
            2,
            CoreCallable.build(
                signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
                binary=compile_aiv(aiv_sources[2]),
            ),
        ),
    )
    orch_binary = compiler.compile_orchestration(runtime_name=runtime, source_path=str(orch_source))
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=orch_binary,
        children=list(children),
    )


def _add_digest_scalars(task_args: TaskArgs, digest: bytes) -> None:
    if len(digest) != 32:
        raise ValueError("inner chip callable digest must be 32 bytes")
    for offset in range(0, 32, 8):
        task_args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))


def _fill_array(array: Any, value: float) -> None:
    for index in range(ELEMENTS):
        array[index] = value


def _make_array(value: float) -> Any:
    array = FloatArray()
    _fill_array(array, value)
    return array


def _expected(lhs: float, rhs: float) -> float:
    summed = lhs + rhs
    return (summed + 1.0) * (summed + 2.0) + summed


class _Group:
    def __init__(self, worker):
        self.worker = worker
        self.results = []
        self.allocations = []

    def submit(self, orch, handle, cfg, node):
        tasks = []
        for chip in range(2):
            lhs = float(2 + 4 * node + 2 * chip)
            rhs = lhs + 1
            args = TaskArgs()
            for value, tag in (
                (lhs, TensorArgType.INPUT),
                (rhs, TensorArgType.INPUT),
                (float("nan"), TensorArgType.OUTPUT_EXISTING),
            ):
                allocation = self.worker.remote_malloc(worker=chip, nbytes=TENSOR_NBYTES)
                self.allocations.append(allocation)
                self.worker.remote_copy_to(allocation, _make_array(value), TENSOR_NBYTES)
                args.add_tensor(RemoteTensorRef(allocation, shape=(ELEMENTS,), dtype=DataType.FLOAT32), tag)
            self.results.append((allocation, _expected(lhs, rhs)))
            tasks.append(args)
        orch.submit_next_level_group(handle, tasks, cfg, workers=[0, 1])

    def task_completed(self):
        try:
            for chip, (handle, expected) in enumerate(self.results):
                result = FloatArray()
                self.worker.remote_copy_from(handle, result, TENSOR_NBYTES)
                if any(abs(value - expected) > 1e-4 or not math.isfinite(value) for value in result):
                    raise AssertionError(f"L2 worker {chip}: expected all {ELEMENTS} elements to equal {expected}")
        finally:
            for allocation in reversed(self.allocations):
                self.worker.remote_free(allocation)
            self.results.clear()
            self.allocations.clear()

    def close(self):
        # Endpoint shutdown also releases allocations from failed dispatches.
        self.results.clear()
        self.allocations.clear()


def startup(context):
    global _group  # noqa: PLW0603
    _group = _Group(context.inner_worker)
    return _group


def remote_l3_group_orch(orch, args, cfg):
    if _group is None:
        raise RuntimeError("missing L3 group startup")
    _group.submit(orch, get_inner_handle(_digest_from_scalars(args).hex()), cfg, args.scalar(4))


def controller(context):
    nodes = context.topology.children_of(0)
    if any(len(context.topology.children_of(node.rank)) != 2 for node in nodes):
        raise ValueError("each L3 needs exactly two assigned devices")
    worker = context.create_worker()
    chip = worker.register(controller_chip(context, "group_vector"))
    ids = [node.worker_id for node in nodes]
    handle = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=ids)

    def dispatch(orch, _args, cfg):
        for node in ids:
            args = TaskArgs()
            _add_digest_scalars(args, chip.digest)
            args.add_scalar(node)
            orch.submit_next_level(handle, args, cfg, worker=node)

    worker.init()
    worker.run(dispatch, config=CallConfig())
    print("vector_add_mixed_l3 passed")


def run(**kwargs):
    module = "examples.workers.l4.vector_add_mixed_l3.main"
    return run_tree(f"{module}:controller", l3_startup_hook=f"{module}:startup", **kwargs)


if __name__ == "__main__":
    raise SystemExit(run(**vars(parse_tree_args(__doc__))))
