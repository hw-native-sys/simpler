#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3 demo: one chip belonging to two communication domains.

Three chip workers form two domains whose *membership* overlaps — the
overlap is structural, not temporal, and the two domains' collectives never
run concurrently:

  left   = workers [0, 1]
  right  = workers [1, 2]        # chip 1 is in both

Chip 1 belongs to both domains — rank 1 in `left`, rank 0 in `right` — and
receives an independent ChipDomainContext, with its own scratch pointer and
device_ctx, in each domain's own reduction run. The two contexts are never
live at the same time. `reduce_out` and `affine_out` are keyed by
(domain, chip), so chip 1 writes a distinct result per domain — that pair of
values is what the golden check makes sharp.

Three synchronous `worker.run` calls, each its own DAG: one allreduce per
domain, then a final run holding both affine groups. A domain allocated in
a run stays live for exactly that run, and reduce precedes affine by the
run boundary rather than by a dependency edge.

Run:
    python examples/workers/l3/dual_domain_overlap/main.py -p a2a3sim -d 0-2
    python examples/workers/l3/dual_domain_overlap/main.py -p a2a3    -d 0-2
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402
from simpler.buffer import Buffer  # noqa: E402
from simpler.task_interface import (  # noqa: E402
    ArgDirection,
    CallConfig,
    ChipCallable,
    ChipDomainContext,
    CommBufferSpec,
    CoreCallable,
    DataType,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.worker import Worker  # noqa: E402

from simpler_setup.elf_parser import extract_text_section  # noqa: E402
from simpler_setup.kernel_compiler import KernelCompiler  # noqa: E402
from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: E402
from simpler_setup.torch_interop import empty_shared_tensor  # noqa: E402

_F32 = DataType.FLOAT32

HERE = os.path.dirname(os.path.abspath(__file__))

COUNT = 256
DTYPE_NBYTES = 4
SIGNAL_TAIL_NBYTES = 16 * 4
SCRATCH_NBYTES = COUNT * DTYPE_NBYTES + SIGNAL_TAIL_NBYTES
COMM_MAX_RANK_NUM = 64
DOMAINS = {
    "left": [0, 1],
    "right": [1, 2],
}


def parse_device_range(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        ids = list(range(lo, hi + 1))
    else:
        ids = [int(spec)]
    if len(ids) != 3:
        raise ValueError(f"dual_domain_overlap needs exactly 3 devices, got {ids}")
    return ids


def _kernel_compiler(platform: str) -> tuple[KernelCompiler, str, list[str], list[str]]:
    kc = KernelCompiler(platform=platform)
    runtime = "tensormap_and_ringbuffer"
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = kc.get_orchestration_include_dirs(runtime)
    kernel_include_dirs = list(include_dirs) + [str(kc.project_root / "src" / "common")]
    return kc, pto_isa_root, list(include_dirs), kernel_include_dirs


def build_allreduce_callable(platform: str) -> ChipCallable:
    kc, pto_isa_root, _, kernel_include_dirs = _kernel_compiler(platform)
    runtime = "tensormap_and_ringbuffer"
    kernel_bytes = kc.compile_incore(
        source_path=os.path.join(HERE, "kernels/aiv/domain_allreduce_sum.cpp"),
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=kernel_include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_bytes = extract_text_section(kernel_bytes)
    orch_bytes = kc.compile_orchestration(
        runtime_name=runtime,
        source_path=os.path.join(HERE, "kernels/orchestration/domain_allreduce_orch.cpp"),
    )
    core_callable = CoreCallable.build(
        signature=[ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT],
        binary=kernel_bytes,
    )
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT],
        func_name="domain_allreduce_orchestration",
        binary=orch_bytes,
        children=[(0, core_callable)],
    )


def build_affine_callable(platform: str) -> ChipCallable:
    kc, pto_isa_root, _, kernel_include_dirs = _kernel_compiler(platform)
    runtime = "tensormap_and_ringbuffer"
    kernel_bytes = kc.compile_incore(
        source_path=os.path.join(HERE, "kernels/aiv/affine_kernel.cpp"),
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=kernel_include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_bytes = extract_text_section(kernel_bytes)
    orch_bytes = kc.compile_orchestration(
        runtime_name=runtime,
        source_path=os.path.join(HERE, "kernels/orchestration/affine_orch.cpp"),
    )
    core_callable = CoreCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        binary=kernel_bytes,
    )
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        func_name="affine_orchestration",
        binary=orch_bytes,
        children=[(0, core_callable)],
    )


def _domain_tensor_map(worker: Worker) -> dict[str, dict[int, Buffer]]:
    return {
        name: {
            worker_idx: worker.create_buffer(empty_shared_tensor((COUNT,), torch.float32).zero_()) for worker_idx in ids
        }
        for name, ids in DOMAINS.items()
    }


WINDOW_SIZE = max(SCRATCH_NBYTES, 4 * 1024)


def _scratch_buffers() -> list[CommBufferSpec]:
    return [CommBufferSpec(name="scratch", dtype="float32", count=COUNT, nbytes=SCRATCH_NBYTES)]


def _add_domain_scratch(args: TaskArgs, domain: ChipDomainContext) -> None:
    args.add_tensor(Tensor(domain.buffers["scratch"], shapes=(COUNT,), dtype=_F32), TensorArgType.INOUT)
    args.add_scalar(domain.domain_size)
    args.add_scalar(domain.device_ctx)


def _verify_outputs(host_x, scale, bias, reduce_out, affine_out) -> bool:
    ok = True
    for domain_name, worker_indices in DOMAINS.items():
        expected_reduce = sum(
            torch.frombuffer(host_x[worker_idx].host_view(), dtype=torch.float32) for worker_idx in worker_indices
        )
        for worker_idx in worker_indices:
            scale_value = torch.frombuffer(scale[worker_idx].host_view(), dtype=torch.float32)
            bias_value = torch.frombuffer(bias[worker_idx].host_view(), dtype=torch.float32)
            expected_affine = expected_reduce * scale_value + bias_value
            actual_reduce = torch.frombuffer(reduce_out[domain_name][worker_idx].host_view(), dtype=torch.float32)
            actual_affine = torch.frombuffer(affine_out[domain_name][worker_idx].host_view(), dtype=torch.float32)
            reduce_diff = float(torch.max(torch.abs(actual_reduce - expected_reduce)))
            affine_diff = float(torch.max(torch.abs(actual_affine - expected_affine)))
            print(
                f"[dual_domain_overlap] {domain_name} worker {worker_idx}: "
                f"reduce_diff={reduce_diff:.3e} affine_diff={affine_diff:.3e}"
            )
            if not torch.isfinite(actual_reduce).all():
                ok = False
                print(f"  reduce_out sample: {actual_reduce[:4].tolist()}")
            if not torch.isfinite(actual_affine).all():
                ok = False
                print(f"  affine_out sample: {actual_affine[:4].tolist()}")
            if reduce_diff > 1e-3 or affine_diff > 1e-3:
                ok = False
    return ok


def run(platform: str, device_ids: list[int]) -> int:
    nranks = len(device_ids)
    assert nranks == 3
    print(f"[dual_domain_overlap] platform={platform} devices={device_ids}")

    print("[dual_domain_overlap] compiling kernels...")
    allreduce_cc = build_allreduce_callable(platform)
    affine_cc = build_affine_callable(platform)

    worker = Worker(
        level=3,
        l2_transport="mailbox",
        platform=platform,
        runtime="tensormap_and_ringbuffer",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    allreduce_handle = worker.register(allreduce_cc)
    affine_handle = worker.register(affine_cc)

    try:
        host_x = [
            worker.create_buffer(torch.arange(COUNT, out=empty_shared_tensor((COUNT,), torch.float32)).add_(rank * 100))
            for rank in range(nranks)
        ]
        scale = [
            worker.create_buffer(empty_shared_tensor((COUNT,), torch.float32).fill_(0.5 + rank * 0.01))
            for rank in range(nranks)
        ]
        bias = [
            worker.create_buffer(empty_shared_tensor((COUNT,), torch.float32).fill_(10.0 + rank))
            for rank in range(nranks)
        ]
        reduce_out = _domain_tensor_map(worker)
        affine_out = _domain_tensor_map(worker)

        print("[dual_domain_overlap] init worker...")
        worker.init()

        def reduce_orch_fn(domain_name: str):
            def _orch_fn(orch, _args, cfg):
                worker_indices = DOMAINS[domain_name]
                with orch.allocate_domain(
                    name=domain_name,
                    workers=worker_indices,
                    window_size=WINDOW_SIZE,
                    buffers=_scratch_buffers(),
                ) as handle:
                    args_list = []
                    for worker_idx in worker_indices:
                        domain = handle[worker_idx]
                        print(
                            f"[dual_domain_overlap] {domain_name} chip {worker_idx}: "
                            f"rank={domain.domain_rank}/{domain.domain_size} "
                            f"scratch=0x{domain.buffers['scratch'].base:x} ctx=0x{domain.device_ctx:x}"
                        )
                        args = TaskArgs()
                        args.add_tensor(host_x[worker_idx].tensor((COUNT,), _F32), TensorArgType.INPUT)
                        args.add_tensor(
                            reduce_out[domain_name][worker_idx].tensor((COUNT,), _F32), TensorArgType.OUTPUT_EXISTING
                        )
                        _add_domain_scratch(args, domain)
                        args_list.append(args)
                    orch.submit_next_level_group(allreduce_handle, args_list, cfg, workers=worker_indices)

            return _orch_fn

        def affine_orch_fn(orch, _args, cfg):
            for domain_name, worker_indices in DOMAINS.items():
                args_list = []
                for worker_idx in worker_indices:
                    args = TaskArgs()
                    args.add_tensor(reduce_out[domain_name][worker_idx].tensor((COUNT,), _F32), TensorArgType.INPUT)
                    args.add_tensor(scale[worker_idx].tensor((COUNT,), _F32), TensorArgType.INPUT)
                    args.add_tensor(bias[worker_idx].tensor((COUNT,), _F32), TensorArgType.INPUT)
                    args.add_tensor(
                        affine_out[domain_name][worker_idx].tensor((COUNT,), _F32), TensorArgType.OUTPUT_EXISTING
                    )
                    args_list.append(args)
                orch.submit_next_level_group(affine_handle, args_list, cfg, workers=worker_indices)

        print("[dual_domain_overlap] running two-domain DAG...")
        for domain_name in DOMAINS:
            worker.run(reduce_orch_fn(domain_name), args=None, config=CallConfig())
        worker.run(affine_orch_fn, args=None, config=CallConfig())

        if not _verify_outputs(host_x, scale, bias, reduce_out, affine_out):
            print("[dual_domain_overlap] golden check FAILED")
            return 1
        print("[dual_domain_overlap] all golden checks PASSED")
        return 0
    finally:
        worker.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--platform", required=True, choices=["a2a3sim", "a2a3"])
    parser.add_argument("-d", "--device", default="0-2", help="Device range, e.g. '0-2'. Three chips required.")
    cli = parser.parse_args()
    return run(cli.platform, parse_device_range(cli.device))


if __name__ == "__main__":
    sys.exit(main())
