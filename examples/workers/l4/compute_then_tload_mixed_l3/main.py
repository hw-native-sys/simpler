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

import contextlib
import struct
from pathlib import Path

from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CommDomainHandle,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
)

from examples.workers.l4.global_tload_mixed_l3.main import (
    COUNT,
    FLOAT_NBYTES,
    WINDOW_SIZE,
    _build_tload_callable,
    _decode_task,
    _domain_args,
    remote_rank_orch,
)
from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

RANK_LABELS = ("local", "remote")
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def remote_compute_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    """Add the two inputs on the chip that owns this domain member."""
    domain, target, chip = _decode_task(orch, args)
    buffers = domain[target].buffers
    task = TaskArgs()
    for name in ("lhs", "rhs", "input"):
        direction = TensorArgType.OUTPUT_EXISTING if name == "input" else TensorArgType.INPUT
        task.add_tensor(buffers[name].tensor((COUNT,), DataType.FLOAT32), direction)
    _REMOTE_KEEPALIVE[:] = [task]
    orch.submit_next_level(chip, task, cfg, worker=target)


def _build_compute_callable(platform: str, runtime: str) -> ChipCallable:
    signature = [ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT]
    kernels = Path(__file__).resolve().parent / "kernels"
    compiler = KernelCompiler(platform=platform)
    include_dirs = list(compiler.get_orchestration_include_dirs(runtime))
    include_dirs.append(str(compiler.project_root / "src" / "common"))
    kernel_binary = compiler.compile_incore(
        source_path=str(kernels / "aiv" / "local_add_kernel.cpp"),
        core_type="aiv",
        pto_isa_root=ensure_pto_isa_root(),
        extra_include_dirs=include_dirs,
    )
    if not platform.endswith("sim"):
        kernel_binary = extract_text_section(kernel_binary)
    orch_binary = compiler.compile_orchestration(
        runtime_name=runtime,
        source_path=str(kernels / "orchestration" / "local_add_orch.cpp"),
    )
    core = CoreCallable.build(signature=signature, binary=kernel_binary)
    return ChipCallable.build(
        signature=signature,
        func_name="local_add_orchestration",
        config_name="local_add_orchestration_config",
        binary=orch_binary,
        children=[(0, core)],
    )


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


def _max_diff(actual: tuple[float, ...], expected: tuple[float, ...]) -> float:
    return max(abs(observed - wanted) for observed, wanted in zip(actual, expected))


def run(*, platform="a2a3", runtime="tensormap_and_ringbuffer", **placement) -> int:
    compute = _build_compute_callable(platform, runtime)
    tload = _build_tload_callable(platform, runtime)
    worker = make_worker(platform=platform, runtime=runtime, devices_per_host=1, **placement)
    domain_handle: CommDomainHandle | None = None
    parent_keepalive: list[TaskArgs] = []
    try:
        nodes = worker.topology.workers
        compute_handles = [worker.register(compute, subtree=node) for node in nodes]
        tload_handles = [worker.register(tload, subtree=node) for node in nodes]
        compute_task = worker.register(remote_compute_orch, workers=nodes)
        tload_task = worker.register(remote_rank_orch, workers=nodes)
        worker.init()

        def dispatch(orch, cfg, domain, target, handles):
            parent_keepalive[:] = [_domain_args(domain, 0, handle) for handle in handles]
            orch.submit_next_level_group(target, parent_keepalive, cfg, workers=nodes)

        def compute_phase(orch, _args, cfg):
            nonlocal domain_handle
            domain = orch.allocate_domain(
                name="compute-then-tload-mixed-l3",
                members=[(node.worker_id, 0) for node in nodes],
                window_size=WINDOW_SIZE,
                buffers=(
                    CommBufferSpec("lhs", "float32", COUNT, COUNT * FLOAT_NBYTES),
                    CommBufferSpec("rhs", "float32", COUNT, COUNT * FLOAT_NBYTES),
                    CommBufferSpec("input", "float32", COUNT, COUNT * FLOAT_NBYTES),
                    CommBufferSpec("result", "float32", COUNT, COUNT * FLOAT_NBYTES),
                ),
                retain_after_run=True,
            )
            for rank in range(len(RANK_LABELS)):
                orch.copy_to_domain(domain, rank, struct.pack(f"<{COUNT}f", *_lhs_values(rank)), buffer="lhs")
                orch.copy_to_domain(domain, rank, struct.pack(f"<{COUNT}f", *_rhs_values(rank)), buffer="rhs")
            dispatch(orch, cfg, domain, compute_task, compute_handles)
            domain_handle = domain

        # run() drains the DAG before returning, so the compute tasks are
        # complete on both L2s before the communication phase reads their
        # outputs or issues any peer TLOAD.
        worker.run(compute_phase, args=None, config=CallConfig())
        if domain_handle is None:
            raise RuntimeError("the Global CommDomain was not allocated")
        observed_compute: list[tuple[float, ...]] = []
        observed_communication: list[tuple[float, ...]] = []

        def communication_phase(orch, _args, cfg):
            domain = orch.get_domain("compute-then-tload-mixed-l3")
            for rank in range(len(RANK_LABELS)):
                raw = orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="input")
                observed_compute.append(_unpack_floats(raw))
            dispatch(orch, cfg, domain, tload_task, tload_handles)

        worker.run(communication_phase, args=None, config=CallConfig())

        def verify_phase(orch, _args, _cfg):
            domain = orch.get_domain("compute-then-tload-mixed-l3")
            try:
                for rank in range(len(RANK_LABELS)):
                    raw = orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="result")
                    observed_communication.append(_unpack_floats(raw))
            finally:
                domain.release()

        worker.run(verify_phase, args=None, config=CallConfig())

        failed: list[str] = []
        for rank, result in enumerate(observed_compute):
            max_diff = _max_diff(result, _expected_compute(rank))
            print(f"[compute-then-tload-mixed-l3] compute {RANK_LABELS[rank]} rank={rank} max_diff={max_diff:.3e}")
            if max_diff > 1e-5:
                failed.append(f"compute rank {rank}")

        expected_communication = _expected_communication(len(RANK_LABELS))
        for rank, result in enumerate(observed_communication):
            max_diff = _max_diff(result, expected_communication)
            print(
                f"[compute-then-tload-mixed-l3] communication {RANK_LABELS[rank]} rank={rank} max_diff={max_diff:.3e}"
            )
            if max_diff > 1e-3:
                failed.append(f"communication rank {rank}")
        if failed:
            raise AssertionError(f"golden mismatch: {', '.join(failed)}")

        print("compute_then_tload_mixed_l3 passed")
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
