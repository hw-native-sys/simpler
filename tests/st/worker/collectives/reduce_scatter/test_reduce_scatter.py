#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Scene test for distributed reduce_scatter.

NOTE: Each nranks gets its own SceneTestCase subclass (not multiple CASES per
class) because multiple cases within a single class exhibit a Worker state-leak
that causes golden-mismatch failures on sequential worker.run() calls.
"""

import ctypes

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar as SScalar
from simpler_setup import SceneTestCase, TaskArgsBuilder, scene_test
from simpler_setup import TensorArg as STensor

from .._helpers import (
    COUNT_PER_RANK,
    DTYPE_NBYTES,
    SIGNAL_TAIL_NBYTES,
    CollectiveReduceOp,
    generic_collective_orch_fn,
    reduce_scatter_expected_output,
)


def reduce_scatter_orch_fn(orch, callables, task_args, config):
    nranks = int(task_args.nranks.value)
    scratch_nbytes = nranks * COUNT_PER_RANK * DTYPE_NBYTES + SIGNAL_TAIL_NBYTES
    window_size = max(scratch_nbytes, 4 * 1024)
    reduce_op_val = 0
    if hasattr(task_args, "reduce_op"):
        reduce_op_val = int(task_args.reduce_op.value)
    try:
        CollectiveReduceOp(reduce_op_val)
    except ValueError as exc:
        raise ValueError(f"invalid reduce_scatter reduce_op: {reduce_op_val}") from exc
    generic_collective_orch_fn(
        orch,
        callables,
        task_args,
        config,
        chip_name="reduce_scatter",
        float_elems=nranks * COUNT_PER_RANK,
        scratch_nbytes=scratch_nbytes,
        window_size=window_size,
        post_scalars=[reduce_op_val],
    )


_CALLABLE = {
    "orchestration": reduce_scatter_orch_fn,
    "callables": [
        {
            "name": "reduce_scatter",
            "orchestration": {
                "source": "kernels/orchestration/reduce_scatter_orch.cpp",
                "function_name": "reduce_scatter_orchestration",
                "config_name": "reduce_scatter_orchestration_config",
                "signature": [D.IN, D.OUT, D.INOUT],
            },
            "incores": [
                {
                    "func_id": 0,
                    "source": "kernels/aiv/reduce_scatter_kernel.cpp",
                    "core_type": "aiv",
                    "signature": [D.IN, D.OUT, D.INOUT],
                }
            ],
        }
    ],
}


def _make_args(nranks, reduce_op=0):
    specs = []
    for r in range(nranks):
        inp = torch.tensor([i + r * 100 for i in range(nranks * COUNT_PER_RANK)], dtype=torch.float32).share_memory_()
        out = torch.zeros(COUNT_PER_RANK, dtype=torch.float32).share_memory_()
        specs.append(STensor(f"in_{r}", inp))
        specs.append(STensor(f"out_{r}", out))
    specs.append(SScalar("nranks", ctypes.c_int64(nranks)))
    specs.append(SScalar("reduce_op", ctypes.c_int64(reduce_op)))
    return TaskArgsBuilder(*specs)


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a3", "a2a3sim"))
class TestReduceScatterP2(SceneTestCase):
    CALLABLE = _CALLABLE
    CASES = [
        {
            "name": "p2",
            "platforms": ["a2a3sim", "a2a3", "a5sim"],
            "manual": ["a2a3sim", "a5sim", "a2a3"],
            "config": {"device_count": 2},
            "params": {"nranks": 2, "reduce_op": 0},
        }
    ]

    def generate_args(self, params):
        return _make_args(params["nranks"], params["reduce_op"])

    def compute_golden(self, args, params):
        for r in range(params["nranks"]):
            expected = torch.tensor(
                reduce_scatter_expected_output(params["nranks"], r, CollectiveReduceOp(params["reduce_op"])),
                dtype=torch.float32,
            )
            getattr(args, f"out_{r}").copy_(expected)


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a3", "a2a3sim"))
class TestReduceScatterP4(SceneTestCase):
    CALLABLE = _CALLABLE
    CASES = [
        {
            "name": "p4",
            "platforms": ["a2a3sim", "a2a3", "a5sim"],
            "manual": True,
            "config": {"device_count": 4},
            "params": {"nranks": 4, "reduce_op": 0},
        }
    ]

    def generate_args(self, params):
        return _make_args(params["nranks"], params["reduce_op"])

    def compute_golden(self, args, params):
        for r in range(params["nranks"]):
            expected = torch.tensor(
                reduce_scatter_expected_output(params["nranks"], r, CollectiveReduceOp(params["reduce_op"])),
                dtype=torch.float32,
            )
            getattr(args, f"out_{r}").copy_(expected)


@scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a3", "a2a3sim"))
class TestReduceScatterP2MaxMinProd(SceneTestCase):
    """ReduceScatter — 2-rank, non-Sum reduce ops."""

    CALLABLE = _CALLABLE
    CASES = [
        {
            "name": "p2_max",
            "manual": ["a2a3"],
            "platforms": ["a2a3sim", "a2a3", "a5sim"],
            "config": {"device_count": 2},
            "params": {"nranks": 2, "reduce_op": 1},
        },
        {
            "name": "p2_min",
            "manual": ["a2a3"],
            "platforms": ["a2a3sim", "a2a3", "a5sim"],
            "config": {"device_count": 2},
            "params": {"nranks": 2, "reduce_op": 2},
        },
        {
            "name": "p2_prod",
            "manual": ["a2a3"],
            "platforms": ["a2a3sim", "a2a3", "a5sim"],
            "config": {"device_count": 2},
            "params": {"nranks": 2, "reduce_op": 3},
        },
    ]

    def generate_args(self, params):
        return _make_args(params["nranks"], params["reduce_op"])

    def compute_golden(self, args, params):
        for r in range(params["nranks"]):
            expected = torch.tensor(
                reduce_scatter_expected_output(params["nranks"], r, CollectiveReduceOp(params["reduce_op"])),
                dtype=torch.float32,
            )
            getattr(args, f"out_{r}").copy_(expected)


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
