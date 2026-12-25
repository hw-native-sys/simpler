#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Small L3 multi-communication-domain communication demo.

Three chip workers use two overlapping domains, allocated on demand from
inside the orch function:

  even = workers [0, 2]
  tail = workers [1, 2]

The example allocates each domain via ``orch.allocate_domain`` and runs one
small allreduce in each.  It verifies that:

  * the handle exposes only its participating workers;
  * the ``workers`` list order defines the dense ``domain_rank``;
  * overlapping domains have independent scratch storage;
  * each domain transfers data only among its own participants.

Run:
    python examples/workers/l3/domain_rank_map/main.py -p a2a3sim -d 0-2
    python examples/workers/l3/domain_rank_map/main.py -p a2a3    -d 0-2
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402
from simpler import WorkerSpec
from simpler.task_interface import (  # noqa: E402
    ArgDirection,
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CommDomainHandle,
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
OVERLAP_DIR = os.path.join(HERE, "../dual_domain_overlap")
COUNT = 256
DTYPE_NBYTES = 4
SIGNAL_TAIL_NBYTES = 16 * 4
SCRATCH_NBYTES = COUNT * DTYPE_NBYTES + SIGNAL_TAIL_NBYTES
DOMAINS = {
    "even": [0, 2],
    "tail": [1, 2],
}


def parse_device_range(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        ids = list(range(lo, hi + 1))
    else:
        ids = [int(spec)]
    if len(ids) != 3:
        raise ValueError(f"domain_rank_map needs exactly 3 devices, got {ids}")
    return ids


WINDOW_SIZE = max(SCRATCH_NBYTES, 4096)


def _scratch_buffers() -> list[CommBufferSpec]:
    return [CommBufferSpec(name="scratch", dtype="float32", count=COUNT, nbytes=SCRATCH_NBYTES)]


def build_allreduce_callable(platform: str) -> ChipCallable:
    kc = KernelCompiler(platform=platform)
    runtime = "tensormap_and_ringbuffer"
    pto_isa_root = ensure_pto_isa_root()
    include_dirs = kc.get_orchestration_include_dirs(runtime)
    kernel_include_dirs = list(include_dirs) + [str(kc.project_root / "src" / "common")]
    kernel_bytes = kc.compile_incore(
        source_path=os.path.join(OVERLAP_DIR, "kernels/aiv/domain_allreduce_sum.cpp"),
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=kernel_include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_bytes = extract_text_section(kernel_bytes)
    orch_bytes = kc.compile_orchestration(
        runtime_name=runtime,
        source_path=os.path.join(OVERLAP_DIR, "kernels/orchestration/domain_allreduce_orch.cpp"),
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


def _add_domain_scratch(args: TaskArgs, handle: CommDomainHandle, rank: int) -> None:
    scratch = handle.member(rank).buffers["scratch"]
    args.add_tensor(Tensor(scratch, shapes=(COUNT,), dtype=_F32), TensorArgType.INOUT)
    args.add_scalar(len(handle.members))
    args.add_domain_context(handle, rank)


def run(platform: str, device_ids: list[int], *, transport: str = "auto") -> int:
    print(f"[domain_rank_map] platform={platform} devices={device_ids}")
    host_inputs = {
        worker_idx: torch.tensor(
            [worker_idx * 100 + i for i in range(COUNT)],
            dtype=torch.float32,
        ).share_memory_()
        for worker_idx in range(len(device_ids))
    }
    outputs = {
        name: {worker_idx: torch.zeros(COUNT, dtype=torch.float32).share_memory_() for worker_idx in worker_indices}
        for name, worker_indices in DOMAINS.items()
    }

    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        transport=transport,
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )
    print("[domain_rank_map] compiling communication kernel...")
    allreduce_handle = worker.register(build_allreduce_callable(platform))

    # `ok` is mutated by the orch closures; wrap in a list for nonlocal write.
    state = {"ok": True}
    # workers order → expected dense domain_rank, per domain.
    expected_rank = {
        "even": {0: 0, 2: 1},
        "tail": {1: 0, 2: 1},
    }

    def verify_orch_fn(orch, _args, _cfg):
        """Allocate both overlapping domains at once and verify the rank map.

        Submits no tasks — purely inspects the handles, then releases.  Both
        live simultaneously so we can assert chip 2's two domains carve
        distinct scratch identities and contents.
        """
        even = orch.allocate_domain(
            name="even", workers=DOMAINS["even"], window_size=WINDOW_SIZE, buffers=_scratch_buffers()
        )
        tail = orch.allocate_domain(
            name="tail", workers=DOMAINS["tail"], window_size=WINDOW_SIZE, buffers=_scratch_buffers()
        )
        try:
            for name, handle in (("even", even), ("tail", tail)):
                for rank, worker_idx in enumerate(DOMAINS[name]):
                    member = handle.member(rank)
                    print(
                        f"[domain_rank_map] {name} chip {worker_idx}: domain_rank={member.domain_rank} "
                        f"domain_size={len(handle.members)}"
                    )
                    if member.global_device_rank != worker_idx or member.domain_rank != expected_rank[name][worker_idx]:
                        print(f"[domain_rank_map] unexpected membership: {member}")
                        state["ok"] = False
                if len(handle.members) != 2:
                    print(f"[domain_rank_map] unexpected member count: {len(handle.members)}")
                    state["ok"] = False
            if {member.global_device_rank for member in tail.members} != set(DOMAINS["tail"]):
                print(f"[domain_rank_map] unexpected tail members: {tail.members}")
                state["ok"] = False
            # The common chip must have two independent scratch allocations.
            even_scratch = even.member(1).buffers["scratch"]
            tail_scratch = tail.member(1).buffers["scratch"]
            if even_scratch.identity == tail_scratch.identity:
                print("[domain_rank_map] scratch identities alias")
                state["ok"] = False
            orch.copy_to_domain(even, 1, b"even", buffer="scratch")
            orch.copy_to_domain(tail, 1, b"tail", buffer="scratch")
            if (actual := orch.copy_from_domain(even, 1, 4, buffer="scratch")) != b"even":
                print(f"[domain_rank_map] even scratch mismatch: {actual!r}")
                state["ok"] = False
            if (actual := orch.copy_from_domain(tail, 1, 4, buffer="scratch")) != b"tail":
                print(f"[domain_rank_map] tail scratch mismatch: {actual!r}")
                state["ok"] = False
        finally:
            tail.release()
            even.release()

    def reduce_orch_fn(domain_name: str):
        def _orch_fn(orch, _args, cfg):
            with orch.allocate_domain(
                name=domain_name,
                workers=DOMAINS[domain_name],
                window_size=WINDOW_SIZE,
                buffers=_scratch_buffers(),
            ) as handle:
                args_list = []
                for rank, worker_idx in enumerate(DOMAINS[domain_name]):
                    args = TaskArgs()
                    args.add_tensor(
                        worker.make_tensor_arg(host_inputs[worker_idx], shapes=(COUNT,), dtype=_F32),
                        TensorArgType.INPUT,
                    )
                    args.add_tensor(
                        worker.make_tensor_arg(outputs[domain_name][worker_idx], shapes=(COUNT,), dtype=_F32),
                        TensorArgType.OUTPUT_EXISTING,
                    )
                    _add_domain_scratch(args, handle, rank)
                    args_list.append(args)
                orch.submit_next_level_group(allreduce_handle, args_list, cfg, workers=DOMAINS[domain_name])

        return _orch_fn

    try:
        print("[domain_rank_map] init worker...")
        worker.init()
        verify_l2_transport(worker, transport, len(device_ids), platform=platform)

        print("[domain_rank_map] verifying domain rank map...")
        verify_entry = worker.register(verify_orch_fn, kind="orch")
        worker.run(verify_entry, args=None, config=CallConfig())

        # Run each domain's allreduce in its own DAG (separate runs keep the
        # overlapping chip 2 from juggling two collectives concurrently).
        print("[domain_rank_map] running one allreduce per domain...")
        for domain_name in DOMAINS:
            reduce_entry = worker.register(reduce_orch_fn(domain_name), kind="orch")
            worker.run(reduce_entry, args=None, config=CallConfig())

        ok = state["ok"]
        for domain_name, worker_indices in DOMAINS.items():
            expected_tensor = sum(host_inputs[worker_idx] for worker_idx in worker_indices)
            for worker_idx in worker_indices:
                got = outputs[domain_name][worker_idx]
                max_diff = float(torch.max(torch.abs(got - expected_tensor)))
                print(f"[domain_rank_map] {domain_name} worker {worker_idx}: max_diff={max_diff:.3e}")
                if max_diff > 1e-3:
                    ok = False

        if not ok:
            print("[domain_rank_map] checks FAILED")
            return 1
        print("[domain_rank_map] communication checks PASSED")
        return 0
    finally:
        worker.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--platform", required=True, choices=["a2a3sim", "a2a3"])
    parser.add_argument("-d", "--device", default="0-2", help="Device range, e.g. '0-2'. Three chips required.")
    parser.add_argument(
        "--transport",
        choices=["auto", "mailbox", "mpi"],
        default="auto",
        help="Override automatic A2 mailbox / A3 MPI selection.",
    )
    cli = parser.parse_args()
    devices = parse_device_range(cli.device)
    transport = fabric_transport(cli.platform, devices, cli.transport)
    return run(cli.platform, devices, transport=transport)


if __name__ == "__main__":
    sys.exit(main())
