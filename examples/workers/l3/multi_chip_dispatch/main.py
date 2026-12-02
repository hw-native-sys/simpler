#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run two local MPI chip ranks and check their vector sums in one host SubWorker."""

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import Worker

from examples.workers.mpi_chip_application import run_chip_application
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

HERE = os.path.dirname(os.path.abspath(__file__))

N_ROWS = 128
N_COLS = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--platform", required=True, choices=["a2a3sim", "a2a3", "a5sim", "a5"])
    parser.add_argument("-d", "--device", default="0-1", help="Device range, e.g. '0-1' or '4-5'. Two chips required.")
    return parser.parse_args()


def parse_device_range(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        ids = list(range(lo, hi + 1))
    else:
        ids = [int(spec)]
    if len(ids) != 2:
        raise ValueError(f"multi_chip_dispatch needs exactly 2 devices, got {ids}")
    return ids


def build_chip_callable(platform: str) -> ChipCallable:
    """Same as L2 vector_add — see ../../l2/vector_add/main.py for the walk-through."""
    kc = KernelCompiler(platform=platform)
    runtime = "tensormap_and_ringbuffer"
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = kc.get_orchestration_include_dirs(runtime)

    kernel_bytes = kc.compile_incore(
        source_path=os.path.join(HERE, "kernels/aiv/vector_add_kernel.cpp"),
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=include_dirs,
    )
    if not platform.endswith("sim"):
        from simpler_setup.elf_parser import extract_text_section  # noqa: PLC0415

        kernel_bytes = extract_text_section(kernel_bytes)

    orch_bytes = kc.compile_orchestration(
        runtime_name=runtime,
        source_path=os.path.join(HERE, "kernels/orchestration/vector_add_orch.cpp"),
    )
    core_callable = CoreCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        binary=kernel_bytes,
    )
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        func_name="vector_add_orchestration",
        binary=orch_bytes,
        children=[(0, core_callable)],
    )


def verify_outputs(args) -> None:
    inputs = np.arange(N_ROWS * N_COLS, dtype=np.float32)
    for child_id, output in enumerate(args):
        actual = np.frombuffer(output.buffer, dtype=np.float32)
        np.testing.assert_array_equal(actual, inputs + child_id + 2)


def application() -> None:
    worker = Worker.current()
    chip = worker.register(ChipCallable.from_bytes(Path(sys.argv[1]).read_bytes()))
    check = worker.register(verify_outputs)
    shapes = (N_ROWS, N_COLS)
    inputs = np.arange(N_ROWS * N_COLS, dtype=np.float32)
    with ExitStack() as allocations:
        buffers = []
        for child_id in range(2):
            data = (inputs + child_id, np.full_like(inputs, 2), np.full_like(inputs, np.nan))
            row = []
            for values in data:
                buf = worker.create_buffer(values.nbytes)
                allocations.callback(worker.release_buffer, buf)
                with buf.host_view() as view:
                    np.frombuffer(view, dtype=np.float32)[:] = values
                row.append(buf)
            buffers.append(row)

        def orchestrate(orch, _args, cfg):
            outputs = TaskArgs()
            for child_id, (lhs, rhs, out) in enumerate(buffers):
                args = TaskArgs()
                args.add_tensor(lhs.tensor(shapes, DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(rhs.tensor(shapes, DataType.FLOAT32), TensorArgType.INPUT)
                args.add_tensor(out.tensor(shapes, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                orch.submit_next_level(chip, args, cfg, worker=child_id)
                outputs.add_tensor(out.tensor(shapes, DataType.FLOAT32), TensorArgType.INPUT)
            orch.submit_sub(check, outputs)

        worker.run(orchestrate, config=CallConfig())
    print("[multi_chip_dispatch] both chip outputs passed the host SubWorker golden check")


def run(platform: str, device_ids: list[int]) -> int:
    """Compile once before starting the MPI application."""
    if len(device_ids) != 2:
        raise ValueError("multi_chip_dispatch requires exactly two chips")
    topology = MpiDirectTopology.local(platform, device_ids=device_ids, num_sub_workers=1)
    callable_obj = build_chip_callable(platform)
    return run_chip_application(topology, "examples.workers.l3.multi_chip_dispatch.main:application", callable_obj)


def main() -> int:
    cli = parse_args()
    return run(cli.platform, parse_device_range(cli.device))


if __name__ == "__main__":
    sys.exit(main())
