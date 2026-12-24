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
import math
import struct
from pathlib import Path

from simpler.callable_identity import CallableHandle
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CommDomainHandle,
    CommDomainRef,
    DataType,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import RemoteCallable

from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

REMOTE_ORCH_TARGET = "examples.workers.l4.global_tload_mixed_l3.main:remote_rank_orch"
COUNT = 256
FLOAT_NBYTES = 4
WINDOW_SIZE = 4096
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def _add_digest_scalars(task_args: TaskArgs, digest: bytes) -> None:
    if len(digest) != 32:
        raise ValueError("inner chip callable digest must be 32 bytes")
    for offset in range(0, 32, 8):
        task_args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))


def _domain_args(domain, local_index: int, chip: CallableHandle) -> TaskArgs:
    args = TaskArgs()
    args.add_scalar(int.from_bytes(domain.ref.owner_instance_id, "little"))
    args.add_scalar(domain.ref.domain_id)
    args.add_scalar(domain.ref.generation)
    args.add_scalar(local_index)
    _add_digest_scalars(args, chip.digest)
    return args


def _decode_task(orch, args):
    ref = CommDomainRef(args.scalar(0).to_bytes(8, "little"), args.scalar(1), args.scalar(2))
    digest = b"".join(args.scalar(i).to_bytes(8, "little") for i in range(4, 8))
    return orch.get_domain(ref), args.scalar(3), get_inner_handle(digest.hex())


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


def _build_tload_callable(
    platform: str, runtime: str = "tensormap_and_ringbuffer", *, cache_only: bool = False
) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    signature = [ArgDirection.IN, ArgDirection.OUT]
    spec = {
        "orchestration": {
            "source": str(kernels / "orchestration" / "global_tload_orch.cpp"),
            "function_name": "global_tload_orchestration",
            "config_name": "global_tload_orchestration_config",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "core_type": "aiv",
                "signature": signature,
                "source": str(kernels / "aiv" / "global_tload_kernel.cpp"),
            },
        ],
    }
    key = l3_compile_cache_key(__name__, "_build_tload_callable", "tload", platform, runtime)
    return compile_chip_callable_spec(spec, platform, runtime, key, cache_only=cache_only)


def _input_values(rank: int) -> tuple[float, ...]:
    return tuple(float(rank * 100 + index) for index in range(COUNT))


def _expected_values(rank_count: int) -> tuple[float, ...]:
    rank_bias = 100 * rank_count * (rank_count - 1) // 2
    return tuple(float(rank_count * index + rank_bias) for index in range(COUNT))


def _max_diff(actual: tuple[float, ...], expected: tuple[float, ...]) -> float:
    if len(actual) != len(expected):
        return math.inf
    return max(abs(value - wanted) if math.isfinite(value) else math.inf for value, wanted in zip(actual, expected))


def run(*, platform="a2a3", runtime="tensormap_and_ringbuffer", cache_only=False, **placement) -> int:
    program = _build_tload_callable(platform, runtime, cache_only=cache_only)
    worker, members = make_worker(platform=platform, runtime=runtime, **placement)
    domain_handle: CommDomainHandle | None = None
    parent_keepalive: list[TaskArgs] = []
    try:
        nodes = [0, 1]
        chip = worker.register(program)
        rank_handle = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=nodes)
        worker.init()

        def build_and_run(orch, _args, cfg):
            nonlocal domain_handle
            if runtime == "host_build_graph":
                cfg.outer_calendar_hash = 0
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
            group = [_domain_args(domain, 0, chip) for _ in nodes]
            parent_keepalive.extend(group)
            orch.submit_next_level_group(rank_handle, group, cfg, workers=nodes)
            for node, slot in members:
                if slot:
                    task = _domain_args(domain, slot, chip)
                    parent_keepalive.append(task)
                    orch.submit_next_level(rank_handle, task, cfg, worker=node)
            domain_handle = domain

        build_entry = worker.register(build_and_run, kind="orch")
        worker.run(build_entry, args=None, config=CallConfig())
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

        read_entry = worker.register(read_and_release, kind="orch")
        worker.run(read_entry, args=None, config=CallConfig())

        expected = _expected_values(len(members))
        failed_ranks: list[int] = []
        for rank, result in enumerate(observed):
            max_diff = _max_diff(result, expected)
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
