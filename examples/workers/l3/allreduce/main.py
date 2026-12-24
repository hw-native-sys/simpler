#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Minimal distributed allreduce example — onephase mesh-direct algorithm.

This is the simplest "how to do a collective" feature demo.  Each rank
stages its private vector into the HCCL window, waits for peers via a
signal barrier, then reads every peer's slot and accumulates locally.

For the full algorithm corpus (twophase, ring, bidirectional_ring, ibing)
see the scene tests at ``tests/st/worker/collectives/allreduce/``.

Run:
    python examples/workers/l3/allreduce/main.py -p a2a3sim -d 0-1

"""

from __future__ import annotations

import argparse
import math
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402
from simpler.task_interface import (  # noqa: E402
    ArgDirection,
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CoreCallable,
    DataType,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.worker import Worker  # noqa: E402

from simpler_setup.elf_parser import extract_text_section  # noqa: E402
from simpler_setup.hardware import fabric_transport, verify_l2_transport  # noqa: E402
from simpler_setup.kernel_compiler import KernelCompiler  # noqa: E402
from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_F32 = DataType.FLOAT32

_KERNEL_AIV = os.path.join(HERE, "kernels", "aiv", "allreduce_onephase_kernel.cpp")
_KERNEL_ORCH = os.path.join(HERE, "kernels", "orchestration", "allreduce_onephase_orch.cpp")

ALLREDUCE_COUNT = 256
DTYPE_NBYTES = 4  # float32
K_MAX_SUPPORTED_RANKS = 16


def parse_device_range(spec: str) -> list[int]:
    """Parse a device range string like ``0-1`` or a single device id."""
    if "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        ids = list(range(lo, hi + 1))
    else:
        ids = [int(spec)]
    if not (2 <= len(ids) <= K_MAX_SUPPORTED_RANKS):
        raise ValueError(f"allreduce needs between 2 and {K_MAX_SUPPORTED_RANKS} devices, got {len(ids)} ({ids})")
    return ids


def build_chip_callable(platform: str) -> ChipCallable:
    """Compile the onephase allreduce kernel + orchestration shim."""
    kc = KernelCompiler(platform=platform)
    runtime = "tensormap_and_ringbuffer"
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = kc.get_orchestration_include_dirs(runtime)

    kernel_include_dirs = list(include_dirs) + [str(kc.project_root / "src" / "common")]
    kernel_bytes = kc.compile_incore(
        source_path=_KERNEL_AIV,
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=kernel_include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_bytes = extract_text_section(kernel_bytes)

    orch_bytes = kc.compile_orchestration(
        runtime_name=runtime,
        source_path=_KERNEL_ORCH,
    )
    core_callable = CoreCallable.build(
        signature=[ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT],
        binary=kernel_bytes,
    )
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT],
        func_name="allreduce_orchestration",
        config_name="allreduce_orchestration_config",
        binary=orch_bytes,
        children=[(0, core_callable)],
    )


def expected_output(nranks: int) -> list[float]:
    """output[i] = sum_r (i + r*100) = nranks*i + 100 * nranks*(nranks-1)/2."""
    return [float(nranks * i + 100 * nranks * (nranks - 1) // 2) for i in range(ALLREDUCE_COUNT)]


def check_outputs(outputs: list[torch.Tensor]) -> bool:
    expected = torch.tensor(expected_output(len(outputs)), dtype=torch.float32)
    ok = True
    for i, output in enumerate(outputs):
        max_diff = float(torch.max(torch.abs(output - expected)))
        print(f"[allreduce] chip {i}: max |out - expected| = {max_diff:.3e}")
        if not math.isfinite(max_diff) or max_diff > 1e-3:
            ok = False
    return ok


def run(device_ids: list[int], platform: str = "a2a3", *, l2_transport: str | None = None, **placement) -> int:
    """Core logic — callable from both CLI and pytest."""
    nranks = len(device_ids)
    if not (2 <= nranks <= K_MAX_SUPPORTED_RANKS):
        raise ValueError(f"allreduce needs between 2 and {K_MAX_SUPPORTED_RANKS} devices, got {nranks}")

    float_elems = ALLREDUCE_COUNT
    signal_tail_nbytes = K_MAX_SUPPORTED_RANKS * DTYPE_NBYTES
    scratch_nbytes = float_elems * DTYPE_NBYTES + signal_tail_nbytes
    window_size = max(scratch_nbytes, 4 * 1024)

    print(f"[allreduce] platform={platform} devices={device_ids} nranks={nranks}")

    host_inputs = [
        torch.tensor([i + rank * 100 for i in range(ALLREDUCE_COUNT)], dtype=torch.float32).share_memory_()
        for rank in range(nranks)
    ]
    host_outputs = [torch.zeros(ALLREDUCE_COUNT, dtype=torch.float32).share_memory_() for _ in range(nranks)]

    print("[allreduce] compiling onephase kernel...")
    chip_callable = build_chip_callable(platform)

    worker = Worker(
        level=3,
        l2_transport=l2_transport,
        **placement,
        platform=platform,
        runtime="tensormap_and_ringbuffer",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    chip_handle = worker.register(chip_callable)

    try:
        print("[allreduce] init worker...")
        # Explicit placement creates an MPI session before init, even on default-mailbox platforms.
        expected = "mpi" if worker._mpi_direct_session is not None else l2_transport
        worker.init()
        verify_l2_transport(worker, expected, len(device_ids), platform=platform)

        domains = []

        def orch_fn(orch, _args, cfg):
            handle = orch.allocate_domain(
                name="default",
                members=list(range(nranks)),
                window_size=window_size,
                buffers=[CommBufferSpec(name="scratch", dtype="float32", count=float_elems, nbytes=scratch_nbytes)],
            )
            domains.append(handle)
            args_list = []
            for i in range(nranks):
                domain = handle.member(i)
                chip_args = TaskArgs()
                chip_args.add_tensor(
                    worker.make_tensor_arg(host_inputs[i], shapes=(ALLREDUCE_COUNT,), dtype=_F32),
                    TensorArgType.INPUT,
                )
                chip_args.add_tensor(
                    worker.make_tensor_arg(host_outputs[i], shapes=(ALLREDUCE_COUNT,), dtype=_F32),
                    TensorArgType.OUTPUT_EXISTING,
                )
                chip_args.add_tensor(
                    Tensor(domain.buffers["scratch"], shapes=(float_elems,), dtype=_F32), TensorArgType.INOUT
                )
                chip_args.add_scalar(nranks)
                chip_args.add_domain_context(handle, i)
                args_list.append(chip_args)
            orch.submit_next_level_group(chip_handle, args_list, cfg, workers=list(range(nranks)))

        print(f"[allreduce] running {nranks}-chip allreduce DAG...")
        entry = worker.register(orch_fn, kind="orch")
        worker.run(entry, args=None, config=CallConfig())

        assert domains[0].freed and not worker.live_domains
        if not check_outputs(host_outputs):
            print("[allreduce] golden check FAILED")
            return 1
        print("[allreduce] all ranks matched golden ✅")
        return 0
    finally:
        worker.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--platform", default="a2a3", help="Platform backend, e.g. a2a3 or a2a3sim.")
    parser.add_argument(
        "-d", "--device", default="0-1", help="Device range, e.g. '0-1' or '0-3'. 2 to 16 chips required."
    )
    parser.add_argument(
        "--l2-transport", choices=["mailbox", "mpi"], help="Override automatic A2 mailbox / A3 MPI selection."
    )
    cli = parser.parse_args()
    devices = parse_device_range(cli.device)
    transport = fabric_transport(cli.platform, devices, cli.l2_transport)
    return run(devices, platform=cli.platform, l2_transport=transport)


if __name__ == "__main__":
    sys.exit(main())
