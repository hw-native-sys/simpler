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
from pathlib import Path
from typing import Any

from simpler import Worker
from simpler.callable_identity import CallableHandle
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    RemoteBufferHandle,
    RemoteTensorRef,
    TaskArgs,
    Tensor,
    TensorArgType,
)

from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

ELEMENTS = 128 * 128
FLOAT_NBYTES = ctypes.sizeof(ctypes.c_float)
TENSOR_NBYTES = ELEMENTS * FLOAT_NBYTES
TENSOR_COUNT = 6
FloatArray = ctypes.c_float * ELEMENTS
_REMOTE_GROUP_KEEPALIVE: list[TaskArgs] = []


def _submit_two_chip_group(orch, chip_handle: CallableHandle, args: TaskArgs, cfg: CallConfig) -> list[TaskArgs]:
    if args.tensor_count() != TENSOR_COUNT:
        raise ValueError("vector_add_mixed_l3 group task expects six tensors")

    chip_args0 = TaskArgs()
    chip_args0.add_tensor(args.tensor(0), TensorArgType.INPUT)
    chip_args0.add_tensor(args.tensor(1), TensorArgType.INPUT)
    chip_args0.add_tensor(args.tensor(2), TensorArgType.OUTPUT_EXISTING)

    chip_args1 = TaskArgs()
    chip_args1.add_tensor(args.tensor(3), TensorArgType.INPUT)
    chip_args1.add_tensor(args.tensor(4), TensorArgType.INPUT)
    chip_args1.add_tensor(args.tensor(5), TensorArgType.OUTPUT_EXISTING)

    group_args = [chip_args0, chip_args1]
    orch.submit_next_level_group(chip_handle, group_args, cfg, workers=[0, 1])
    return group_args


def remote_l3_group_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    """Submit two local chip tasks from the selected Direct MPI L3."""
    chip_handle = args.handle(0)
    _REMOTE_GROUP_KEEPALIVE[:] = _submit_two_chip_group(orch, chip_handle, args, cfg)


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


def _make_local_group(
    worker: Worker,
    values: tuple[float, float, float, float],
) -> tuple[list[Any], TaskArgs, dict[str, tuple[Any, float]]]:
    """Six owner Buffers on ``worker`` plus the wire ``TaskArgs`` naming them.

    The local L3 maps these owner Buffers. The views alias the buffers' shm, so every
    one of them must be dropped before ``worker.close()`` releases the backings.
    """
    a0_value, b0_value, a1_value, b1_value = values
    initial_values = (a0_value, b0_value, 0.0, a1_value, b1_value, 0.0)
    views: list[Any] = []
    args = TaskArgs()
    for index, value in enumerate(initial_values):
        handle = worker.create_buffer(TENSOR_NBYTES)
        shm = handle.shm
        assert shm is not None
        buf = shm.buf
        assert buf is not None
        view = FloatArray.from_buffer(buf)
        _fill_array(view, value)
        views.append(view)
        tag = TensorArgType.OUTPUT_EXISTING if index in (2, 5) else TensorArgType.INPUT
        args.add_tensor(Tensor(handle, shapes=(ELEMENTS,), dtype=DataType.FLOAT32), tag)
    return (
        views,
        args,
        {
            "f0": (views[2], _expected(a0_value, b0_value)),
            "f1": (views[5], _expected(a1_value, b1_value)),
        },
    )


def _make_remote_group_args(handles: list[RemoteBufferHandle], chip: CallableHandle) -> TaskArgs:
    if len(handles) != TENSOR_COUNT:
        raise ValueError("remote L3 group requires six remote buffers")
    args = TaskArgs()
    for index, handle in enumerate(handles):
        tag = TensorArgType.OUTPUT_EXISTING if index in (2, 5) else TensorArgType.INPUT
        args.add_tensor(RemoteTensorRef(handle, shape=(ELEMENTS,), dtype=DataType.FLOAT32), tag)
    args.add_handle(chip)
    return args


def _check_outputs(worker_label: str, output_map: dict[str, tuple[Any, float]]) -> None:
    """Compare each output against its golden value.

    The local outputs alias owner Buffers, so the iteration that binds them lives in its own frame:
    a name still holding one when ``worker.close()`` runs blocks the shm release.
    """
    for name, (output_array, expected) in output_map.items():
        max_diff = max(abs(float(output_array[index]) - expected) for index in range(ELEMENTS))
        print(f"[vector-add-mixed-l3] {worker_label} output={name} max_diff={max_diff:.3e}")
        if max_diff > 1e-4:
            raise AssertionError(f"{worker_label} {name} golden mismatch: max_diff={max_diff}")


def run(*, platform="a2a3", runtime="tensormap_and_ringbuffer", **placement) -> int:
    chip_callable = _build_vector_chip_callable(platform, runtime)
    worker = make_worker(platform=platform, runtime=runtime, devices_per_host=2, **placement)
    remote_buffers: list[RemoteBufferHandle] = []
    local_views: list[Any] = []
    local_outputs: dict[str, tuple[Any, float]] = {}
    parent_keepalive: list[TaskArgs] = []
    try:
        local_worker, remote_worker = worker.topology.workers
        local_chip = worker.register(chip_callable, subtree=local_worker)
        remote_chip = worker.register(chip_callable, subtree=remote_worker)
        dispatcher = worker.register(remote_l3_group_orch, workers=worker.topology.workers)
        worker.init()

        local_views, local_args, local_outputs = _make_local_group(worker, (2.0, 3.0, 4.0, 5.0))
        local_args.add_handle(local_chip)

        remote_handles = [worker.remote_malloc(worker=remote_worker, nbytes=TENSOR_NBYTES) for _ in range(TENSOR_COUNT)]
        remote_buffers.extend(remote_handles)
        remote_inputs = (
            _make_array(6.0),
            _make_array(7.0),
            _make_array(0.0),
            _make_array(8.0),
            _make_array(9.0),
            _make_array(0.0),
        )
        for handle, array in zip(remote_handles, remote_inputs, strict=True):
            worker.remote_copy_to(handle, array, TENSOR_NBYTES)
        remote_outputs = {
            "f0": (_make_array(0.0), _expected(6.0, 7.0)),
            "f1": (_make_array(0.0), _expected(8.0, 9.0)),
        }

        def parent_orch(orch, _args, cfg):
            remote_args = _make_remote_group_args(remote_handles, remote_chip)
            parent_keepalive[:] = [local_args, remote_args]
            orch.submit_next_level(dispatcher, local_args, cfg, worker=local_worker)
            orch.submit_next_level(dispatcher, remote_args, cfg, worker=remote_worker)

        config = CallConfig()
        worker.run(parent_orch, args=None, config=config)

        worker.remote_copy_from(remote_handles[2], remote_outputs["f0"][0], TENSOR_NBYTES)
        worker.remote_copy_from(remote_handles[5], remote_outputs["f1"][0], TENSOR_NBYTES)

        _check_outputs("local", local_outputs)
        _check_outputs("remote", remote_outputs)

        print(f"vector_add_mixed_l3 passed with {ELEMENTS} elements on each device")
        return 0
    finally:
        parent_keepalive.clear()
        local_outputs.clear()
        local_views.clear()
        try:
            for handle in reversed(remote_buffers):
                worker.remote_free(handle)
        finally:
            worker.close()


def main() -> int:
    return run(**vars(parse_args(__doc__, "0,1")))


if __name__ == "__main__":
    raise SystemExit(main())
