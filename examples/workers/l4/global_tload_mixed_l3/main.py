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

import struct
from functools import partial
from pathlib import Path

from simpler.callable_identity import CallableHandle
from simpler.task_interface import (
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
from simpler.worker import RemoteCallable

from examples.workers.l4.mpi_tree import parse_tree_args, run_tree
from examples.workers.l4.prepare_images import controller_chip
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

REMOTE_ORCH_TARGET = "examples.workers.l4.global_tload_mixed_l3.main:remote_rank_orch"
COUNT = 256
FLOAT_NBYTES = 4
WINDOW_SIZE = 4096
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def _digest_from_scalars(args: TaskArgs, start: int) -> bytes:
    return b"".join(int(args.scalar(start + index)).to_bytes(8, "little") for index in range(4))


def _submit_tload_task(orch, chip_handle: CallableHandle, args: TaskArgs, cfg: CallConfig) -> TaskArgs:
    domain_id = int(args.scalar(0))
    local_worker_id = int(args.scalar(1))
    context = orch.get_global_domain(domain_id)[local_worker_id]

    chip_args = TaskArgs()
    chip_args.add_tensor(
        Tensor(context.buffers["input"], shapes=(COUNT,), dtype=DataType.FLOAT32),
        TensorArgType.INPUT,
    )
    chip_args.add_tensor(
        Tensor(context.buffers["result"], shapes=(COUNT,), dtype=DataType.FLOAT32),
        TensorArgType.OUTPUT_EXISTING,
    )
    chip_args.add_scalar(context.domain_size)
    chip_args.add_scalar(context.device_ctx)
    orch.submit_next_level(chip_handle, chip_args, cfg, worker=local_worker_id)
    return chip_args


def remote_rank_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    """Submit the peer-TLOAD chip task from the L3 rank."""
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    if args.scalar_count() != 6:
        raise ValueError("remote TLOAD task expects domain_id, local_worker_id, and four digest scalars")
    chip_handle = get_inner_handle(_digest_from_scalars(args, 2).hex())
    _REMOTE_KEEPALIVE[:] = [_submit_tload_task(orch, chip_handle, args, cfg)]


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


def _add_digest_scalars(task_args: TaskArgs, digest: bytes) -> None:
    if len(digest) != 32:
        raise ValueError("inner chip callable digest must be 32 bytes")
    for offset in range(0, 32, 8):
        task_args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))


def _input_values(rank: int) -> tuple[float, ...]:
    return tuple(float(rank * 100 + index) for index in range(COUNT))


def _expected_values(rank_count: int) -> tuple[float, ...]:
    rank_bias = 100 * rank_count * (rank_count - 1) // 2
    return tuple(float(rank_count * index + rank_bias) for index in range(COUNT))


def controller(context):
    nodes = context.topology.children_of(0)
    ids = [node.worker_id for node in nodes]
    chips = [[child.worker_id for child in context.topology.children_of(node.rank)] for node in nodes]
    members = [(node, chip) for node, local_chips in zip(ids, chips) for chip in local_chips]
    count = len(members)
    worker = context.create_worker()
    chip = worker.register(controller_chip(context, "peer_tload"))
    rank_task = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=ids)
    worker.init()

    def task_args(domain, local_id):
        args = TaskArgs()
        args.add_scalar(domain.domain_id)
        args.add_scalar(local_id)
        _add_digest_scalars(args, chip.digest)
        return args

    def execute(orch, _args, cfg, *, grouped):
        domain = orch.get_or_allocate_domain(
            name="global-tload",
            members=members,
            window_size=WINDOW_SIZE,
            buffers=(
                CommBufferSpec("input", "float32", COUNT, COUNT * FLOAT_NBYTES),
                CommBufferSpec("result", "float32", COUNT, COUNT * FLOAT_NBYTES),
            ),
            retain_after_run=True,
        )
        for rank in range(count):
            values = [v + int(grouped) for v in _input_values(rank)]
            orch.copy_to_global_domain(domain, rank, struct.pack(f"<{COUNT}f", *values), buffer="input")
            orch.copy_to_global_domain(
                domain, rank, struct.pack(f"<{COUNT}f", *([float("nan")] * COUNT)), buffer="result"
            )
        if grouped:
            # Batch every pair of sibling L3s; asymmetric groups address the remaining L2s individually.
            for offset in range(max(map(len, chips))):
                selected = [
                    (node, local_chips[offset]) for node, local_chips in zip(ids, chips) if offset < len(local_chips)
                ]
                tasks = [task_args(domain, leaf) for _, leaf in selected]
                orch.submit_next_level_group(rank_task, tasks, cfg, workers=[node for node, _ in selected])
        else:
            for node, leaf in members:
                orch.submit_next_level(rank_task, task_args(domain, leaf), cfg, worker=node)

    def verify(orch, _args, _cfg, *, grouped):
        domain = orch.get_domain("global-tload")
        expected = tuple(v + int(grouped) * count for v in _expected_values(count))
        for rank in range(count):
            raw = orch.copy_from_global_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="result")
            if struct.unpack(f"<{COUNT}f", raw) != expected:
                raise AssertionError(f"peer TLOAD golden mismatch on domain rank {rank}, grouped={grouped}")
        if grouped:
            domain.release()

    for grouped in (False, True):
        worker.run(partial(execute, grouped=grouped))
        worker.run(partial(verify, grouped=grouped))
    print("global TLOAD directed and grouped goldens passed")


def run(**kwargs):
    return run_tree("examples.workers.l4.global_tload_mixed_l3.main:controller", **kwargs)


if __name__ == "__main__":
    raise SystemExit(run(**vars(parse_tree_args(__doc__, default_devices="0"))))
