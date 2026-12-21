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

import struct
from pathlib import Path

from simpler.buffer import Buffer
from simpler.callable_identity import CallableHandle
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    DataType,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.worker import RemoteCallable, Worker

from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

REMOTE_ORCH_TARGET = "examples.workers.l4.vector_add_mixed_l3.main:remote_l3_group_orch"
ELEMENTS = 128 * 128
TENSOR_NBYTES = ELEMENTS * struct.calcsize("<f")
TENSOR_COUNT = 6
_REMOTE_GROUP_KEEPALIVE: list[TaskArgs] = []


def _digest_from_scalars(args: TaskArgs) -> bytes:
    return b"".join(int(args.scalar(index)).to_bytes(8, "little") for index in range(4))


def _submit_two_chip_group(orch, chip_handle: CallableHandle, args: TaskArgs, cfg: CallConfig) -> list[TaskArgs]:
    if args.tensor_count() != TENSOR_COUNT or args.scalar_count() != 4:
        raise ValueError("vector_add_mixed_l3 group task expects six tensors and four digest scalars")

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
    """Submit two local chip tasks from the L3 rank."""
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    chip_handle = get_inner_handle(_digest_from_scalars(args).hex())
    _REMOTE_GROUP_KEEPALIVE[:] = _submit_two_chip_group(orch, chip_handle, args, cfg)


def _build_vector_chip_callable(
    platform: str, runtime: str = "tensormap_and_ringbuffer", *, cache_only: bool = False
) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    signature = [ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT]
    spec = {
        "orchestration": {
            "source": str(kernels / "orchestration" / "vector_add_mixed_l3_orchestration.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "config_name": "aicpu_orchestration_config",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "core_type": "aiv",
                "signature": signature,
                "source": str(kernels / "aiv" / "kernel_add.cpp"),
            },
            {
                "func_id": 1,
                "core_type": "aiv",
                "signature": [ArgDirection.IN, ArgDirection.OUT],
                "source": str(kernels / "aiv" / "kernel_add_scalar.cpp"),
            },
            {
                "func_id": 2,
                "core_type": "aiv",
                "signature": signature,
                "source": str(kernels / "aiv" / "kernel_mul.cpp"),
            },
        ],
    }
    key = l3_compile_cache_key(__name__, "_build_vector_chip_callable", "vector_chip", platform, runtime)
    return compile_chip_callable_spec(spec, platform, runtime, key, cache_only=cache_only)


def _add_digest_scalars(task_args: TaskArgs, digest: bytes) -> None:
    if len(digest) != 32:
        raise ValueError("inner chip callable digest must be 32 bytes")
    for offset in range(0, 32, 8):
        task_args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))


def _expected(lhs: float, rhs: float) -> float:
    summed = lhs + rhs
    return (summed + 1.0) * (summed + 2.0) + summed


def _make_group(
    worker: Worker,
    inputs: tuple[tuple[float, float], tuple[float, float]],
    digest: bytes,
) -> tuple[TaskArgs, list[tuple[Buffer, float]]]:
    args = TaskArgs()
    outputs = []
    for lhs, rhs in inputs:
        for value in (lhs, rhs):
            buffer = worker.create_buffer(TENSOR_NBYTES)
            with buffer.host_view() as view:
                view[:] = struct.pack("<f", value) * ELEMENTS
            args.add_tensor(Tensor(buffer, shapes=(ELEMENTS,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        output = worker.create_buffer(TENSOR_NBYTES)
        args.add_tensor(Tensor(output, shapes=(ELEMENTS,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        outputs.append((output, _expected(lhs, rhs)))
    _add_digest_scalars(args, digest)
    return args, outputs


def _check_outputs(worker_label: str, outputs: list[tuple[Buffer, float]]) -> None:
    for index, (output, expected) in enumerate(outputs):
        with output.host_view() as view:
            values = struct.unpack_from(f"<{ELEMENTS}f", view)
        max_diff = max(abs(value - expected) for value in values)
        print(f"[vector-add-mixed-l3] {worker_label} output=f{index} max_diff={max_diff:.3e}")
        if max_diff > 1e-4:
            raise AssertionError(f"{worker_label} f{index} golden mismatch: max_diff={max_diff}")


def run(*, platform="a2a3", runtime="tensormap_and_ringbuffer", cache_only=False, **placement) -> int:
    chip_callable = _build_vector_chip_callable(platform, runtime, cache_only=cache_only)
    worker, _ = make_worker(platform=platform, runtime=runtime, devices_per_host=2, **placement)
    local_worker, remote_worker = 0, 1
    try:
        chip_handle = worker.register(chip_callable)
        dispatcher = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=[local_worker, remote_worker])
        worker.init()

        local_args, local_outputs = _make_group(worker, ((2.0, 3.0), (4.0, 5.0)), chip_handle.digest)
        remote_args, remote_outputs = _make_group(worker, ((6.0, 7.0), (8.0, 9.0)), chip_handle.digest)

        def parent_orch(orch, _args, cfg):
            orch.submit_next_level(dispatcher, local_args, cfg, worker=local_worker)
            orch.submit_next_level(dispatcher, remote_args, cfg, worker=remote_worker)

        worker.run(parent_orch)
        _check_outputs("local", local_outputs)
        _check_outputs("remote", remote_outputs)

        print(f"vector_add_mixed_l3 passed with {ELEMENTS} elements on each device")
        return 0
    finally:
        worker.close()


def main() -> int:
    return run(**vars(parse_args(__doc__, "0,1")))


if __name__ == "__main__":
    raise SystemExit(main())
