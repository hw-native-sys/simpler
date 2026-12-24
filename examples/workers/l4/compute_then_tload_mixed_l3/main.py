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
    DataType,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import RemoteCallable

from examples.workers.l4.global_tload_mixed_l3.main import (
    COUNT,
    FLOAT_NBYTES,
    REMOTE_ORCH_TARGET,
    WINDOW_SIZE,
    _build_tload_callable,
    _decode_task,
    _domain_args,
    _max_diff,
)
from examples.workers.l4.two_host import make_worker, parse_args
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key

REMOTE_COMPUTE_TARGET = "examples.workers.l4.compute_then_tload_mixed_l3.main:remote_compute_orch"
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


def _build_compute_callable(
    platform: str, runtime: str = "tensormap_and_ringbuffer", *, cache_only: bool = False
) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    signature = [ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT]
    spec = {
        "orchestration": {
            "source": str(kernels / "orchestration" / "local_add_orch.cpp"),
            "function_name": "local_add_orchestration",
            "config_name": "local_add_orchestration_config",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "core_type": "aiv",
                "signature": signature,
                "source": str(kernels / "aiv" / "local_add_kernel.cpp"),
            },
        ],
    }
    key = l3_compile_cache_key(__name__, "_build_compute_callable", "compute", platform, runtime)
    return compile_chip_callable_spec(spec, platform, runtime, key, cache_only=cache_only)


def _lhs_values(rank: int, round_index: int) -> tuple[float, ...]:
    return tuple(float(round_index * 1000 + rank * 100 + index) for index in range(COUNT))


def _rhs_values(rank: int) -> tuple[float, ...]:
    return tuple(float(rank * 10 + 2 * index) for index in range(COUNT))


def _expected_compute(rank: int, round_index: int) -> tuple[float, ...]:
    return tuple(float(round_index * 1000 + rank * 110 + 3 * index) for index in range(COUNT))


def _unpack_floats(raw: bytes) -> tuple[float, ...]:
    return tuple(float(value) for value in struct.unpack(f"<{COUNT}f", raw))


def run(*, platform="a2a3", runtime="tensormap_and_ringbuffer", cache_only=False, **placement) -> int:
    compute = _build_compute_callable(platform, runtime, cache_only=cache_only)
    tload = _build_tload_callable(platform, runtime, cache_only=cache_only)
    worker, members = make_worker(platform=platform, runtime=runtime, devices_per_host=1, **placement)
    domain_handle: CommDomainHandle | None = None
    parent_keepalive: list[TaskArgs] = []
    try:
        nodes = [0, 1]
        compute_handle = worker.register(compute)
        tload_handle = worker.register(tload)
        compute_task = worker.register(RemoteCallable(REMOTE_COMPUTE_TARGET), workers=nodes)
        tload_task = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=nodes)
        worker.init()

        def dispatch(orch, cfg, domain, target, handle):
            parent_keepalive[:] = [_domain_args(domain, 0, handle) for _ in nodes]
            orch.submit_next_level_group(target, parent_keepalive, cfg, workers=nodes)

        def compute_phase(orch, _args, cfg):
            nonlocal domain_handle
            if domain_handle is None:
                domain = orch.allocate_domain(
                    name="compute-then-tload-mixed-l3",
                    members=members,
                    window_size=WINDOW_SIZE,
                    buffers=tuple(
                        CommBufferSpec(name, "float32", COUNT, COUNT * FLOAT_NBYTES)
                        for name in ("lhs", "rhs", "input", "result")
                    ),
                    retain_after_run=True,
                )
                domain_handle = domain
            else:
                domain = orch.get_domain("compute-then-tload-mixed-l3")
                if domain.ref != domain_handle.ref:
                    raise AssertionError("the retained domain changed between rounds")
            offset, _ = domain.buffer_range("input")
            if offset != 2 * COUNT * FLOAT_NBYTES:
                raise AssertionError(f"unexpected peer input offset {offset}")
            print(f"[compute-then-tload-mixed-l3] round={round_index} domain={domain.ref.domain_id} offset={offset}")
            for rank in range(len(members)):
                lhs = struct.pack(f"<{COUNT}f", *_lhs_values(rank, round_index))
                orch.copy_to_domain(domain, rank, lhs, buffer="lhs")
                orch.copy_to_domain(domain, rank, struct.pack(f"<{COUNT}f", *_rhs_values(rank)), buffer="rhs")
            dispatch(orch, cfg, domain, compute_task, compute_handle)

        def communication_phase(orch, _args, cfg):
            domain = orch.get_domain("compute-then-tload-mixed-l3")
            dispatch(orch, cfg, domain, tload_task, tload_handle)

        def verify_phase(orch, _args, _cfg):
            domain = orch.get_domain("compute-then-tload-mixed-l3")
            for rank, label in enumerate(RANK_LABELS):
                local = _unpack_floats(orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="input"))
                total = _unpack_floats(orch.copy_from_domain(domain, rank, COUNT * FLOAT_NBYTES, buffer="result"))
                # With one chip per host, removing the local addend isolates the peer's contribution.
                peer = tuple(value - own for value, own in zip(total, local))
                local_diff = _max_diff(local, _expected_compute(rank, round_index))
                peer_diff = _max_diff(peer, _expected_compute(1 - rank, round_index))
                print(
                    f"[compute-then-tload-mixed-l3] round={round_index} {label} rank={rank} "
                    f"local_diff={local_diff:.3e} peer_diff={peer_diff:.3e}"
                )
                if local_diff > 1e-5 or peer_diff > 1e-3:
                    raise AssertionError(f"round {round_index} rank {rank} local or peer TLOAD mismatch")

        # Each synchronous run drains both chips before the next phase touches their windows.
        compute_phase_entry = worker.register(compute_phase, kind="orch")
        communication_phase_entry = worker.register(communication_phase, kind="orch")
        verify_phase_entry = worker.register(verify_phase, kind="orch")
        for round_index in range(2):
            worker.run(compute_phase_entry, args=None, config=CallConfig())
            worker.run(communication_phase_entry, args=None, config=CallConfig())
            worker.run(verify_phase_entry, args=None, config=CallConfig())

        if domain_handle is None:
            raise RuntimeError("the Global CommDomain was not allocated")
        domain_handle.release()
        if not domain_handle.freed:
            raise AssertionError("the retained domain was not reclaimed")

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
