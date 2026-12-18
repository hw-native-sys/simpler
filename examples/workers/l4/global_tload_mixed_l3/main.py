#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run one local L3 and one remote L3 rank through a Global CommDomain peer TLOAD."""

from __future__ import annotations

import contextlib
import struct
from pathlib import Path

from simpler.callable_identity import CallableHandle
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CommDomainHandle,
    CommDomainRef,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
)

from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

COUNT = 256
FLOAT_NBYTES = 4
WINDOW_SIZE = 4096
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def _domain_args(domain, local_index: int, chip: CallableHandle) -> TaskArgs:
    args = TaskArgs()
    args.add_scalar(int.from_bytes(domain.ref.owner_instance_id, "little"))
    args.add_scalar(domain.ref.domain_id)
    args.add_scalar(domain.ref.generation)
    args.add_scalar(local_index)
    args.add_handle(chip)
    return args


def _decode_task(orch, args):
    ref = CommDomainRef(args.scalar(0).to_bytes(8, "little"), args.scalar(1), args.scalar(2))
    return orch.get_domain(ref), args.scalar(3), args.handle(0)


def remote_rank_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    """Each L3 borrows the domain and forwards the TLOAD task to its own L2."""
    domain, target, chip = _decode_task(orch, args)
    context = domain[target]
    task = TaskArgs()
    task.add_tensor(context.buffers["input"].tensor((COUNT,), DataType.FLOAT32), TensorArgType.INPUT)
    task.add_tensor(context.buffers["result"].tensor((COUNT,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    task.add_scalar(context.domain_size)
    task.add_domain_context(domain, context.domain_rank)
    _REMOTE_KEEPALIVE[:] = [task]
    orch.submit_next_level(chip, task, cfg, worker=target)


def _build_tload_callable(platform: str, runtime: str) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    compiler = KernelCompiler(platform=platform)
    include_dirs = list(compiler.get_orchestration_include_dirs(runtime))
    include_dirs.append(str(compiler.project_root / "src" / "common"))
    kernel_binary = compiler.compile_incore(
        source_path=str(kernels / "aiv" / "global_tload_kernel.cpp"),
        core_type="aiv",
        pto_isa_root=ensure_pto_isa_root(),
        extra_include_dirs=include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_binary = extract_text_section(kernel_binary)
    orch_binary = compiler.compile_orchestration(
        runtime_name=runtime,
        source_path=str(kernels / "orchestration" / "global_tload_orch.cpp"),
    )
    core = CoreCallable.build(signature=[ArgDirection.IN, ArgDirection.OUT], binary=kernel_binary)
    return ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.OUT],
        func_name="global_tload_orchestration",
        config_name="global_tload_orchestration_config",
        binary=orch_binary,
        children=[(0, core)],
    )


def _input_values(rank: int) -> tuple[float, ...]:
    return tuple(float(rank * 100 + index) for index in range(COUNT))


def _expected_values(rank_count: int) -> tuple[float, ...]:
    rank_bias = 100 * rank_count * (rank_count - 1) // 2
    return tuple(float(rank_count * index + rank_bias) for index in range(COUNT))


def run(*, platform="a2a3", runtime="tensormap_and_ringbuffer", **placement) -> int:
    program = _build_tload_callable(platform, runtime)
    worker = make_worker(platform=platform, runtime=runtime, **placement)
    domain_handle: CommDomainHandle | None = None
    parent_keepalive: list[TaskArgs] = []
    try:
        nodes = worker.topology.workers
        members = [(node.worker_id, chip.worker_id) for node in nodes for chip in node.workers]
        chips = {node: worker.register(program, subtree=node) for node in nodes}
        rank_handle = worker.register(remote_rank_orch, workers=nodes)
        worker.init()

        def build_and_run(orch, _args, cfg):
            nonlocal domain_handle
            domain = orch.allocate_domain(
                name="global-tload-mixed-l3",
                members=members,
                window_size=WINDOW_SIZE,
                buffers=(
                    CommBufferSpec("input", "float32", COUNT, COUNT * FLOAT_NBYTES),
                    CommBufferSpec("result", "float32", COUNT, COUNT * FLOAT_NBYTES),
                ),
                retain_after_run=True,
            )
            for rank in range(len(members)):
                orch.copy_to_domain(
                    domain,
                    rank,
                    struct.pack(f"<{COUNT}f", *_input_values(rank)),
                    buffer="input",
                )
            # Run the first chip of each L3 as one group. Dispatch the remaining chips individually.
            group = [_domain_args(domain, node.workers[0].worker_id, chips[node]) for node in nodes]
            parent_keepalive.extend(group)
            orch.submit_next_level_group(rank_handle, group, cfg, workers=nodes)
            for node in nodes:
                for chip in node.workers[1:]:
                    task = _domain_args(domain, chip.worker_id, chips[node])
                    parent_keepalive.append(task)
                    orch.submit_next_level(rank_handle, task, cfg, worker=node)
            domain_handle = domain

        worker.run(build_and_run, args=None, config=CallConfig())
        if domain_handle is None:
            raise RuntimeError("the Global CommDomain was not allocated")
        observed: list[tuple[float, ...]] = []

        def read_and_release(orch, _args, _cfg):
            domain = orch.get_domain("global-tload-mixed-l3")
            try:
                for rank in range(len(members)):
                    raw = orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="result")
                    observed.append(tuple(float(value) for value in struct.unpack(f"<{COUNT}f", raw)))
            finally:
                domain.release()

        worker.run(read_and_release, args=None, config=CallConfig())

        expected = _expected_values(len(members))
        failed_ranks: list[int] = []
        for rank, result in enumerate(observed):
            max_diff = max(abs(actual - wanted) for actual, wanted in zip(result, expected))
            print(f"[global-tload-mixed-l3] member={members[rank]} rank={rank} max_diff={max_diff:.3e}")
            if max_diff > 1e-3:
                failed_ranks.append(rank)
        if failed_ranks:
            raise AssertionError(f"peer TLOAD golden mismatch on rank(s) {failed_ranks}")

        print("global_tload_mixed_l3 passed")
        return 0
    finally:
        parent_keepalive.clear()
        if domain_handle is not None and not domain_handle.freed:
            with contextlib.suppress(Exception):
                domain_handle.release()
        worker.close()


def main() -> int:
    return run(**vars(parse_args(__doc__, "0")))


if __name__ == "__main__":
    raise SystemExit(main())
