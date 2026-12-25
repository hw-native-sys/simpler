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

import argparse
import ctypes
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from simpler import Worker
from simpler.callable_identity import CallableHandle
from simpler.mpi_direct_cleanup import MpiDirectCleanupReport
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    DataType,
    RemoteBufferHandle,
    RemoteTensorRef,
    TaskArgs,
    TensorArgType,
)

from examples.workers.l4.two_host import make_worker
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

REMOTE_ORCH_TARGET = "examples.workers.l4.vector_add_mpi_direct_l3.main:remote_l3_vector_orch"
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


def _task_args(handles: list[RemoteBufferHandle], chip_handle: CallableHandle) -> TaskArgs:
    args = TaskArgs()
    for index, handle in enumerate(handles):
        direction = TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT
        args.add_tensor(RemoteTensorRef(handle, shape=(ELEMENTS,), dtype=DataType.FLOAT32), direction)
    args.add_handle(chip_handle)
    args.add_scalar(0)  # L2 worker on the selected L3
    return args


def run(worker: Worker, members: list[tuple[int, int]], program: ChipCallable) -> None:
    """Run on two L3 schedulers, each owning its input and output buffers."""
    chip_handle = worker.register(program)
    remote_handle = worker.register(REMOTE_ORCH_TARGET, kind="orch", level=3)
    worker.init()

    tasks = []
    results: list[tuple[RemoteBufferHandle, float]] = []
    with ExitStack() as allocations:
        for index, stage in enumerate(worker.topology.workers):
            lhs = float(2 + index * 4)
            rhs = float(3 + index * 4)
            handles = []
            for value in (lhs, rhs, 0.0):
                handle = worker.remote_malloc(worker=stage, nbytes=NBYTES)
                allocations.callback(worker.remote_free, handle)
                worker.remote_copy_to(handle, _array(value), NBYTES)
                handles.append(handle)
            tasks.append((stage, _task_args(handles, chip_handle)))
            results.append((handles[2], lhs + rhs))

        def parent_orch(orch, _args, cfg):
            orch.allocate_domain(
                name="vector-add-mpi-direct-l3",
                members=members,
                window_size=1024 * 1024,
            )
            for stage, task_args in tasks:
                orch.submit_next_level(remote_handle, task_args, cfg, worker=stage)

        entry = worker.register(parent_orch, kind="orch")
        worker.run(entry)
        for result, wanted in results:
            output = FloatArray()
            worker.remote_copy_from(result, output, NBYTES)
            if bytes(output) != bytes(_array(wanted)):
                raise AssertionError(f"worker {result.worker_id} vector result mismatch")


def _check_cleanup_reports(topology: MpiDirectTopology, reports: dict[int, MpiDirectCleanupReport]) -> None:
    expected = [(0, None, "L4"), *((spec.rank, spec.public_worker_id, spec.role) for spec in topology.executors)]
    if set(reports) != {rank for rank, _worker_id, _role in expected}:
        raise AssertionError(f"incomplete cleanup report ranks: {sorted(reports)}")
    reference = reports[0]
    if not reference.job_id or reference.session_id <= 0:
        raise AssertionError("invalid cleanup job/session identity")
    for rank, worker_id, role in expected:
        report = reports[rank]
        if (report.rank, report.worker_id, report.role, report.job_id, report.session_id) != (
            rank,
            worker_id,
            role,
            reference.job_id,
            reference.session_id,
        ):
            raise AssertionError(f"rank {rank} cleanup identity mismatch: {report}")
        if report.sequence != 2:
            raise AssertionError(f"rank {rank} incomplete cleanup report: sequence={report.sequence}")
        expected_command = "not_observed" if rank == 0 else "observed"
        if report.command != expected_command:
            raise AssertionError(f"rank {rank} shutdown command mismatch: {report.command}")
        if report.cleanup != "succeeded" or report.failures:
            raise AssertionError(f"rank {rank} cleanup did not succeed: {report}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-host", required=True, help="L4/rank-0 machine address")
    parser.add_argument("--remote-host", required=True, help="peer L3 machine address")
    parser.add_argument("--python", dest="python_executable", required=True)
    parser.add_argument("--local-devices", default="0,1")
    parser.add_argument("--remote-devices", default="0,1")
    parser.add_argument("--platform", default="a2a3")
    parser.add_argument("--runtime", default="tensormap_and_ringbuffer")
    parser.add_argument("--comm-profile", help="Communication profile for the selected platform")
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--session-timeout", type=float, default=120.0)
    parser.add_argument(
        "--health-timeout", type=float, default=None, help="Missing-heartbeat timeout; defaults to --session-timeout"
    )
    return parser.parse_args()


def main() -> int:
    options = _parse_args()
    program = _build_chip_callable(options.platform, options.runtime)
    worker, members = make_worker(**vars(options))
    with worker:
        run(worker, members, program)
    print("vector_add_mpi_direct_l3 passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
