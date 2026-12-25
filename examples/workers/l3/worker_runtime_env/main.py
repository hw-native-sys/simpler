#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Initialize L3 with one TMR capacity shared by its L2 tasks.

The chip child receives its ring sizes at startup. Three vector_add
submissions share the same capacity and inherit per-run diagnostics.
"""

import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402
from simpler import WorkerSpec
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    RuntimeEnv,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

HERE = os.path.dirname(os.path.abspath(__file__))
# Reuse the L2 vector_add kernel verbatim — this example only varies ring sizing.
VECTOR_ADD_KERNELS = os.path.join(HERE, "..", "..", "l2", "vector_add", "kernels")

N_ROWS = 128
N_COLS = 128

L2_TASKS = [
    {"label": "first", "a": 2.0, "b": 3.0},
    {"label": "second", "a": 5.0, "b": 7.0},
    {"label": "third", "a": 1.0, "b": 4.0},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--platform", required=True, choices=["a2a3sim", "a2a3"])
    parser.add_argument("-d", "--device", type=int, default=0, help="Single device id; the L2 tasks run serially.")
    return parser.parse_args()


def build_chip_callable(platform: str) -> ChipCallable:
    """Compile the reused vector_add sources into a ChipCallable.

    See ../../l2/vector_add/main.py for the lifecycle walk-through.
    """
    kc = KernelCompiler(platform=platform)
    runtime = "tensormap_and_ringbuffer"
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = kc.get_orchestration_include_dirs(runtime)

    kernel_bytes = kc.compile_incore(
        source_path=os.path.join(VECTOR_ADD_KERNELS, "aiv", "vector_add_kernel.cpp"),
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=include_dirs,
    )
    if not platform.endswith("sim"):
        from simpler_setup.elf_parser import extract_text_section  # noqa: PLC0415

        kernel_bytes = extract_text_section(kernel_bytes)

    orch_bytes = kc.compile_orchestration(
        runtime_name=runtime,
        source_path=os.path.join(VECTOR_ADD_KERNELS, "orchestration", "vector_add_orch.cpp"),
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


def run(platform: str, device_id: int, *, transport: str = "auto") -> int:
    """Core logic — callable from both CLI and pytest."""
    print(f"[worker_runtime_env] device={device_id}, {len(L2_TASKS)} L2 tasks")

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device_id)]),
        transport=transport,
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )

    print(f"[worker_runtime_env] compiling kernels for {platform}...")
    chip_callable = build_chip_callable(platform)
    chip_handle = worker.register(chip_callable)

    print("[worker_runtime_env] init worker...")
    env = RuntimeEnv(
        ring_task_window=[128, 64, 32, 16],
        ring_heap=8 * 1024 * 1024,
        ring_dep_pool=256,
    )
    try:
        worker.init(runtime_env=env)
        shape = (N_ROWS, N_COLS)
        count = N_ROWS * N_COLS
        buffers = []
        for spec in L2_TASKS:
            row = [worker.create_buffer(count * 4) for _ in range(3)]
            for buffer, value in zip(row, (spec["a"], spec["b"], 0.0)):
                with buffer.host_view() as view:
                    torch.frombuffer(view, dtype=torch.float32).fill_(value)
            buffers.append(row)

        def orch_fn(orch, _args, config):
            for a, b, out in buffers:
                chip_args = TaskArgs()
                chip_args.add_tensor(a.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                chip_args.add_tensor(b.tensor(shape, DataType.FLOAT32), TensorArgType.INPUT)
                chip_args.add_tensor(out.tensor(shape, DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                orch.submit_next_level(chip_handle, chip_args, config, worker=0)

        print(f"[worker_runtime_env] running DAG ({len(L2_TASKS)} L2 tasks)...")
        entry = worker.register(orch_fn, kind="orch")
        worker.run(entry, args=None, config=CallConfig())

        for spec, (_, _, output) in zip(L2_TASKS, buffers):
            expected = spec["a"] + spec["b"]
            with output.host_view() as view:
                actual = torch.frombuffer(view, dtype=torch.float32).clone()
                max_diff = float(torch.max(torch.abs(actual - expected)))
                print(f"[worker_runtime_env] {spec['label']}: max |out - expected| = {max_diff:.3e}")
                assert torch.allclose(actual, torch.full_like(actual, expected), rtol=1e-5, atol=1e-5), (
                    f"{spec['label']} mismatch"
                )
        for row in buffers:
            for buffer in row:
                worker.release_buffer(buffer)

        print("[worker_runtime_env] all golden checks PASSED ✅")
    finally:
        worker.close()
    return 0


def main() -> int:
    cli = parse_args()
    return run(cli.platform, cli.device)


if __name__ == "__main__":
    sys.exit(main())
