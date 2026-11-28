#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3 Worker API demo — one orchestration, two chips, one SubWorker.

Dispatches the same vector_add ChipCallable to two chips (each with its own
input tensors), then runs a Python SubWorker that depends on the chip outputs.

Primitives introduced over L2 (see ../../l2/vector_add/main.py for the L2 version):

  * Worker-owned host Buffers          — shared by chip and sub processes
  * TaskArgs + TensorArgType tags        — INPUT / OUTPUT_EXISTING drive DAG deps
  * Worker.register(python_fn)           — register Python callable runnable as a sub task
  * Worker(level=3, device_ids=[...], num_sub_workers=N) — multi-chip + sub fork-and-serve
  * orch.submit_next_level(cb, args, cfg, worker=i)  — submit a chip task
  * orch.submit_sub(handle, args)        — submit a Python sub task

Run:
    python examples/workers/l3/multi_chip_dispatch/main.py -p a2a3sim -d 0-1
"""

import argparse
import os
import sys

# Workaround for the duplicate-libomp abort when homebrew numpy and pip torch
# coexist in one macOS process. Harmless on Linux. Must be set before
# ``import torch``. See docs/troubleshooting/macos-libomp-collision.md.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402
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


def run(platform: str, device_ids: list[int]) -> int:
    """Core logic — callable from both CLI and pytest."""
    print(f"[multi_chip_dispatch] devices={device_ids}")

    # --- 1. Worker(level=3, ...) construction. No fork / no ACL yet.
    worker = Worker(
        level=3,
        platform=platform,
        runtime="tensormap_and_ringbuffer",
        device_ids=device_ids,
        num_sub_workers=1,
    )

    # --- 2. Register the Python SubWorker callable BEFORE init().
    # Register before init() so startup can seed child registries and pre-warm
    # chip callables before the first DAG dispatch.
    def subworker(sub_args: TaskArgs) -> None:
        # sub_args carries the tensors we tagged INPUT on submit_sub below.
        # In this demo we just print confirmation; a real app might write
        # results to disk or trigger the next pipeline stage.
        print(f"[multi_chip_dispatch] subworker fired (received {sub_args.tensor_count()} tensor refs) ✅")

    sub_handle = worker.register(subworker)

    # --- 3. Compile the ChipCallable once, reused on both chips.
    print(f"[multi_chip_dispatch] compiling kernels for {platform}...")
    chip_callable = build_chip_callable(platform)

    # Register the ChipCallable so submit_next_level takes a handle.
    chip_handle = worker.register(chip_callable)

    shape = (N_ROWS, N_COLS)
    print("[multi_chip_dispatch] init worker...")
    try:
        # A2A3 uses Direct MPI and A5 hardware can start chips with exec.
        # Both consume named storage. The A5 simulator can inherit Torch FDs.
        if platform != "a5sim" or torch.multiprocessing.get_sharing_strategy() != "file_descriptor":
            worker.init()
            nbytes = N_ROWS * N_COLS * 4
            host_buffers = [[worker.create_buffer(nbytes) for _ in range(3)] for _ in device_ids]
        else:
            host_buffers = [
                [worker.create_buffer(torch.empty(shape, dtype=torch.float32).share_memory_()) for _ in range(3)]
                for _ in device_ids
            ]
            worker.init()

        # Fill the shared input and output storage in place after startup.
        torch.manual_seed(42)
        expected = []
        for a, b, out in host_buffers:
            a_values = torch.frombuffer(a.host_view(), dtype=torch.float32).normal_()
            b_values = torch.frombuffer(b.host_view(), dtype=torch.float32).normal_()
            expected.append(a_values + b_values)
            del a_values, b_values
            torch.frombuffer(out.host_view(), dtype=torch.float32).zero_()

        # Define the orchestration function. It runs in the parent
        # process once per worker.run() call. Each ``orch.submit_*`` adds a
        # node to the DAG; the scheduler (running on C++ threads) actually
        # dispatches the nodes to child processes.
        def orch_fn(orch, _args, cfg):
            # Submit one chip task per device. ``worker=i`` pins the task to
            # the i-th ChipWorker. TensorArgType drives dependency tracking:
            #   INPUT           = "must be ready before task starts"
            #   OUTPUT_EXISTING = "task writes to this pre-allocated tensor"
            for i, (a, b, out) in enumerate(host_buffers):
                chip_args = TaskArgs()
                chip_args.add_tensor(a.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                chip_args.add_tensor(b.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                chip_args.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                orch.submit_next_level(chip_handle, chip_args, cfg, worker=i)

            # Sub task that depends on both chip outputs. Tagging the two
            # output tensors INPUT tells the scheduler to wait for
            # both chip tasks to finish before running the sub.
            sub_args = TaskArgs()
            for _, _, out in host_buffers:
                sub_args.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
            orch.submit_sub(sub_handle, sub_args)

        # Run the DAG. Worker.run() opens a scope, invokes orch_fn,
        # drains the DAG to completion, then closes the scope.
        print("[multi_chip_dispatch] running DAG (2 chip tasks + 1 sub)...")
        worker.run(orch_fn, args=None, config=CallConfig())

        # Verify the bytes written to each shared output.
        for i, (_, _, out) in enumerate(host_buffers):
            actual = torch.frombuffer(out.host_view(), dtype=torch.float32)
            max_diff = float(torch.max(torch.abs(actual - expected[i])))
            matches = torch.allclose(actual, expected[i], rtol=1e-5, atol=1e-5)
            del actual
            print(f"[multi_chip_dispatch] chip {i}: max |out - expected| = {max_diff:.3e}")
            assert matches, f"chip {i} result mismatch"

        for buffers in host_buffers:
            for buf in buffers:
                worker.release_buffer(buf)

        print("[multi_chip_dispatch] all golden checks PASSED ✅")
    finally:
        # close() shuts down the sub and chip child processes.
        worker.close()
    return 0


def main() -> int:
    cli = parse_args()
    return run(cli.platform, parse_device_range(cli.device))


if __name__ == "__main__":
    sys.exit(main())
