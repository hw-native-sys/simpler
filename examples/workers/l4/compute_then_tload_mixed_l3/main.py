#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compute on both L2s first, then run a Global CommDomain peer TLOAD in the same Worker lifetime."""

from __future__ import annotations

import struct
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

from examples.workers.l4.global_tload_mixed_l3.main import REMOTE_ORCH_TARGET as TLOAD_TARGET
from examples.workers.l4.mpi_tree import parse_tree_args, run_tree
from examples.workers.l4.prepare_images import controller_chip
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

REMOTE_COMPUTE_TARGET = "examples.workers.l4.compute_then_tload_mixed_l3.main:remote_compute_orch"
COUNT = 256
FLOAT_NBYTES = 4
WINDOW_SIZE = 4096
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def _digest_from_scalars(args: TaskArgs, start: int) -> bytes:
    return b"".join(int(args.scalar(start + index)).to_bytes(8, "little") for index in range(4))


def _window_tensor(context, buffer_name: str):
    return Tensor(context.buffers[buffer_name], shapes=(COUNT,), dtype=DataType.FLOAT32)


def _submit_compute_task(orch, chip_handle: CallableHandle, args: TaskArgs, cfg: CallConfig) -> TaskArgs:
    domain_id = int(args.scalar(0))
    local_worker_id = int(args.scalar(1))
    context = orch.get_global_domain(domain_id)[local_worker_id]

    chip_args = TaskArgs()
    chip_args.add_tensor(_window_tensor(context, "lhs"), TensorArgType.INPUT)
    chip_args.add_tensor(_window_tensor(context, "rhs"), TensorArgType.INPUT)
    chip_args.add_tensor(_window_tensor(context, "input"), TensorArgType.OUTPUT_EXISTING)
    orch.submit_next_level(chip_handle, chip_args, cfg, worker=local_worker_id)
    return chip_args


def remote_compute_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    """Submit the vector-add chip task from the L3 rank."""
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    if args.scalar_count() != 6:
        raise ValueError("remote compute task expects domain_id, local_worker_id, and four digest scalars")
    chip_handle = get_inner_handle(_digest_from_scalars(args, 2).hex())
    _REMOTE_KEEPALIVE.append(_submit_compute_task(orch, chip_handle, args, cfg))


def _build_chip_callable(
    *,
    platform: str,
    runtime: str,
    kernel_name: str,
    orch_name: str,
    signature: list[ArgDirection],
    func_name: str,
    config_name: str,
) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    compiler = KernelCompiler(platform=platform)
    include_dirs = list(compiler.get_orchestration_include_dirs(runtime))
    include_dirs.append(str(compiler.project_root / "src" / "common"))
    kernel_binary = compiler.compile_incore(
        source_path=str(kernels / "aiv" / kernel_name),
        core_type="aiv",
        pto_isa_root=ensure_pto_isa_root(),
        extra_include_dirs=include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_binary = extract_text_section(kernel_binary)
    orch_binary = compiler.compile_orchestration(
        runtime_name=runtime,
        source_path=str(kernels / "orchestration" / orch_name),
    )
    core = CoreCallable.build(signature=signature, binary=kernel_binary)
    return ChipCallable.build(
        signature=signature,
        func_name=func_name,
        config_name=config_name,
        binary=orch_binary,
        children=[(0, core)],
    )


def _build_compute_callable(platform: str, runtime: str) -> ChipCallable:
    return _build_chip_callable(
        platform=platform,
        runtime=runtime,
        kernel_name="local_add_kernel.cpp",
        orch_name="local_add_orch.cpp",
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT],
        func_name="local_add_orchestration",
        config_name="local_add_orchestration_config",
    )


def _add_digest_scalars(task_args: TaskArgs, digest: bytes) -> None:
    if len(digest) != 32:
        raise ValueError("inner chip callable digest must be 32 bytes")
    for offset in range(0, 32, 8):
        task_args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))


def _lhs_values(rank: int) -> tuple[float, ...]:
    return tuple(float(rank * 100 + index) for index in range(COUNT))


def _rhs_values(rank: int) -> tuple[float, ...]:
    return tuple(float(rank * 10 + 2 * index) for index in range(COUNT))


def _expected_compute(rank: int) -> tuple[float, ...]:
    return tuple(lhs + rhs for lhs, rhs in zip(_lhs_values(rank), _rhs_values(rank)))


def _expected_communication(rank_count: int) -> tuple[float, ...]:
    rank_results = tuple(_expected_compute(rank) for rank in range(rank_count))
    return tuple(sum(rank_result[index] for rank_result in rank_results) for index in range(COUNT))


def _unpack_floats(raw: bytes) -> tuple[float, ...]:
    return tuple(float(value) for value in struct.unpack(f"<{COUNT}f", raw))


def _remote_args(domain, digest: bytes) -> TaskArgs:
    args = TaskArgs()
    args.add_scalar(domain.domain_id)
    args.add_scalar(0)
    _add_digest_scalars(args, digest)
    return args


def controller(context):
    nodes = context.topology.children_of(0)
    ids = [node.worker_id for node in nodes]
    worker = context.create_worker()
    compute_handle = worker.register(controller_chip(context, "local_add"))
    tload_handle = worker.register(controller_chip(context, "peer_tload"))
    compute_rank = worker.register(RemoteCallable(REMOTE_COMPUTE_TARGET), workers=ids)
    tload_rank = worker.register(RemoteCallable(TLOAD_TARGET), workers=ids)
    worker.init()

    def dispatch(orch, domain, chip, target, cfg):
        for node in ids:
            orch.submit_next_level(target, _remote_args(domain, chip.digest), cfg, worker=node)

    def compute_phase(orch, _args, cfg):
        domain = orch.allocate_global_domain(
            name="compute-then-tload",
            members=[(node, 0) for node in ids],
            window_size=WINDOW_SIZE,
            retain_after_run=True,
            buffers=[
                CommBufferSpec(name, "float32", COUNT, COUNT * FLOAT_NBYTES)
                for name in ("lhs", "rhs", "input", "result")
            ],
        )
        for rank in range(len(ids)):
            orch.copy_to_domain(domain, rank, struct.pack(f"<{COUNT}f", *_lhs_values(rank)), buffer="lhs")
            orch.copy_to_domain(domain, rank, struct.pack(f"<{COUNT}f", *_rhs_values(rank)), buffer="rhs")
        dispatch(orch, domain, compute_handle, compute_rank, cfg)

    def communication_phase(orch, _args, cfg):
        domain = orch.get_domain("compute-then-tload")
        for rank in range(len(ids)):
            raw = orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="input")
            if _unpack_floats(raw) != _expected_compute(rank):
                raise AssertionError(f"compute golden mismatch for domain rank {rank}")
        dispatch(orch, domain, tload_handle, tload_rank, cfg)

    def verify(orch, _args, _cfg):
        domain = orch.get_domain("compute-then-tload")
        expected = _expected_communication(len(ids))
        try:
            for rank in range(len(ids)):
                raw = orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="result")
                if _unpack_floats(raw) != expected:
                    raise AssertionError(f"peer TLOAD golden mismatch for domain rank {rank}")
        finally:
            domain.release()

    worker.run(compute_phase)
    worker.run(communication_phase)
    worker.run(verify)
    print("compute_then_tload_mixed_l3 passed")


def run(**kwargs):
    return run_tree("examples.workers.l4.compute_then_tload_mixed_l3.main:controller", **kwargs)


if __name__ == "__main__":
    raise SystemExit(run(**vars(parse_tree_args(__doc__, default_devices="0"))))
