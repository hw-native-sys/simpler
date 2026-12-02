# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dispatch vector-add CHIP calls to explicit MPI L2 ranks and verify every output tile."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import CallConfig, ChipCallable, DataType, RemoteTensorRef, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable

from examples.workers.l4.vector_add_mpi_direct_l3.main import ELEMENTS, _build_chip_callable, _digest_from_args

_TARGET = "examples.workers.l3.multi_chip_dispatch.mpi_direct"
_verification = None


class _Verification:
    def __init__(self, worker, targets, tiles):
        self.worker = worker
        self.targets = targets
        self.elements = ELEMENTS * tiles
        self.nbytes = self.elements * ctypes.sizeof(ctypes.c_float)
        self.inputs = np.tile(np.arange(ELEMENTS, dtype=np.float32), tiles)
        self.buffers = {}
        self.expected = {}
        self._on_close = ExitStack()

    def prepare(self, seed):
        for target in self.targets:
            handles = self.buffers.setdefault(target, [])
            while len(handles) < 3:
                allocation = self.worker.remote_malloc(worker=target, nbytes=self.nbytes)
                self._on_close.callback(self.worker.remote_free, allocation)
                handles.append(allocation)
            lhs = self.inputs + seed + target
            rhs = np.full_like(lhs, 2 + target)
            poison = np.full_like(lhs, np.nan)
            for handle, data in zip(handles, (lhs, rhs, poison)):
                self.worker.remote_copy_to(handle, data.ctypes.data, self.nbytes)
            self.expected[target] = lhs + rhs

    def dispatch(self, orch, handle, config):
        for target, handles in self.buffers.items():
            args = TaskArgs()
            for index, allocation in enumerate(handles):
                args.add_tensor(
                    RemoteTensorRef(allocation, shape=(self.elements,), dtype=DataType.FLOAT32),
                    TensorArgType.OUTPUT_EXISTING if index == 2 else TensorArgType.INPUT,
                )
            orch.submit_next_level(handle, args, config, worker=target)

    def task_completed(self):
        for target, expected in self.expected.items():
            actual = np.empty_like(expected)
            self.worker.remote_copy_from(self.buffers[target][2], actual.ctypes.data, self.nbytes)
            np.testing.assert_array_equal(actual, expected, err_msg=f"L2 worker {target}")
        self.expected.clear()

    def close(self):
        # Hook close runs after Worker.close() has drained and released endpoint resources.
        if self.worker._initialized:  # noqa: SLF001
            self._on_close.close()
        else:
            self._on_close.pop_all()
        self.buffers.clear()


def startup(context):
    global _verification  # noqa: PLW0603 -- process-local state shared by the hook and remote callable
    _verification = _Verification(context.inner_worker, context.parameters["targets"], context.parameters["tiles"])
    return _verification


def nested_orch(orch, args: TaskArgs, config: CallConfig) -> None:
    assert _verification is not None
    handle = get_inner_handle(_digest_from_args(args).hex())
    _verification.prepare(int(args.scalar(4)))
    _verification.dispatch(orch, handle, config)


def controller(context) -> None:
    topology = context.topology
    params = context.startup_parameters
    chip = ChipCallable.from_bytes(params["chip_image"])
    children = topology.children_of(0)
    targets = [spec.worker_id for spec in children]
    worker = context.create_worker()
    handle = worker.register(chip)
    samples = []
    controller_cpu_ns = []
    if topology.controller_level == 3:
        verify = _Verification(worker, targets, params["tiles"])

        def dispatch(orch, args, config):
            verify.dispatch(orch, handle, config)

        try:
            for index in range(params["warmup"] + params["rounds"]):
                verify.prepare(3 + index * 11)
                start = time.perf_counter_ns()
                cpu = time.process_time_ns()
                worker.run(dispatch, config=CallConfig())
                cpu = time.process_time_ns() - cpu
                elapsed = time.perf_counter_ns() - start
                verify.task_completed()
                if index >= params["warmup"]:
                    samples.append(elapsed)
                    controller_cpu_ns.append(cpu)
        finally:
            verify.close()
        scope = "L3 run through CHIP completion, excluding explicit preparation and readback"
        calls_per_run = len(targets)
    else:
        remote = worker.register(RemoteCallable(f"{_TARGET}:nested_orch"), workers=targets)
        worker.init()
        digest = bytes(handle.digest)

        for index in range(params["warmup"] + params["rounds"]):
            tasks = []
            for target in targets:
                args = TaskArgs()
                for offset in range(0, len(digest), 8):
                    args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))
                args.add_scalar(3 + index * 11 + target * 97)
                tasks.append((target, args))

            def dispatch(orch, args, config, tasks=tasks):
                for target, task_args in tasks:
                    orch.submit_next_level(remote, task_args, config, worker=target)

            start = time.perf_counter_ns()
            cpu = time.process_time_ns()
            worker.run(dispatch, config=CallConfig())
            cpu = time.process_time_ns() - cpu
            elapsed = time.perf_counter_ns() - start
            if index >= params["warmup"]:
                samples.append(elapsed)
                controller_cpu_ns.append(cpu)
        scope = "L4 run including L3 input staging, CHIP completion, readback and golden"
        calls_per_run = sum(len(topology.children_of(spec.rank)) for spec in children)

    ordered = sorted(samples)
    print(
        json.dumps(
            {
                "scope": scope,
                "samples_ns": samples,
                "controller_cpu_ns": controller_cpu_ns,
                "p50_ns": ordered[math.ceil(0.50 * len(samples)) - 1],
                "p99_ns": ordered[math.ceil(0.99 * len(samples)) - 1],
                "chip_calls_per_run": calls_per_run,
                "core_tasks_per_chip_call": params["tiles"],
                "verified_chip_calls_per_second": calls_per_run * len(samples) * 1e9 / sum(samples),
            }
        ),
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-chip-image", type=Path, help="Compile on CPU and write the callable image")
    parser.add_argument("--platform", default="a2a3")
    parser.add_argument("--runtime", default="tensormap_and_ringbuffer")
    parser.add_argument("--topology")
    parser.add_argument("--chip-image", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--python")
    parser.add_argument("--tiles", type=int, default=1, help="Core vector-add tasks in each CHIP submission")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    options = parser.parse_args()
    if options.prepare_chip_image is not None:
        callable_obj = _build_chip_callable(options.platform, options.runtime, tiled=True)
        options.prepare_chip_image.write_bytes(ctypes.string_at(callable_obj.buffer_ptr(), callable_obj.buffer_size()))
        return 0
    if not options.topology or not options.chip_image:
        parser.error("--topology and --chip-image are required to run")
    if options.tiles < 1 or options.rounds < 1 or options.warmup < 0:
        parser.error("--tiles and --rounds must be positive, and --warmup must be nonnegative")
    topology = MpiDirectTopology.load(options.topology)
    reports = {}
    startup_by_rank = {
        0: {
            "parameters": {
                "chip_image": options.chip_image.read_bytes(),
                "tiles": options.tiles,
                "rounds": options.rounds,
                "warmup": options.warmup,
            }
        }
    }
    for spec in topology.children_of(0):
        if spec.level == 3:
            startup_by_rank[spec.rank] = {
                "startup_hook": {
                    "import_path": f"{_TARGET}:startup",
                    "parameters": {
                        "targets": [c.worker_id for c in topology.children_of(spec.rank)],
                        "tiles": options.tiles,
                    },
                }
            }
    start = time.perf_counter_ns()
    status = run_supervisor(
        options.topology,
        f"{_TARGET}:controller",
        mpirun_path=options.mpirun,
        python_executable=options.python,
        cleanup_reports=reports,
        startup_by_rank=startup_by_rank,
    )
    if status:
        return status
    if set(reports) != set(range(topology.world_size)) or any(
        report.cleanup != "succeeded" for report in reports.values()
    ):
        raise RuntimeError(f"incomplete MPI cleanup: {reports}")
    print(json.dumps({"job_elapsed_ns": time.perf_counter_ns() - start, "clean_ranks": len(reports)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
