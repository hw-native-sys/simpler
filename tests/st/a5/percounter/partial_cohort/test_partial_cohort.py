#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check each logical block, its physical placement and its live rendezvous."""

import ctypes
import os
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test

pytestmark = pytest.mark.skipif(
    os.getenv("SIMPLER_BUILD_PERCOUNTER") != "1", reason="requires the opt-in A5 PerCounter runtime"
)


@scene_test(level=2, runtime="percounter")
class TestPartialCohort(SceneTestCase):
    CALLABLE = {
        "orchestration": {"source": "orch.cpp", "function_name": "aicpu_orchestration_entry", "signature": [D.INOUT]},
        "incores": [
            {"func_id": i, "name": role, "source": "kernel.cpp", "core_type": role, "signature": [D.INOUT]}
            for i, role in enumerate(("aic", "aiv"))
        ],
    }
    CASES = [
        {"name": f"{role}_{kind}", "platforms": ["a5"], "params": {"vector": v, "skew": skew}}
        for v, role in [(0, "aic"), (1, "aiv"), (7, "mix"), (3, "mix3"), (5, "mix5"), (6, "mix6")]
        for skew, kind in enumerate(("balanced", "skew", "rotating"))
        if v not in (3, 5, 6) or skew == 2
    ]

    def _run_and_validate_l2(self, worker, callable_obj, case, rounds=1, **kwargs):
        if case["params"]["skew"] != 2:
            return super()._run_and_validate_l2(worker, callable_obj, case, rounds=rounds, **kwargs)
        for i in range(rounds):
            self.slow_parity = i % 2
            super()._run_and_validate_l2(worker, callable_obj, case, rounds=1, **kwargs)

    def generate_args(self, params):
        roles = 3 if params["vector"] > 1 else 1
        out = torch.zeros(9 * roles * 64 * 16, dtype=torch.int32)
        if params["skew"] == 2:
            width = 64 if params["vector"] == 1 else 32
            out.view(9, roles, 64, 16)[0, :, :width, 15] = (torch.arange(width) + self.slow_parity) % 2 == 0
        return TaskArgsBuilder(
            TensorArg("out", out),
            Scalar("vector", ctypes.c_int64(params["vector"])),
            Scalar("skew", ctypes.c_int64(params["skew"])),
        )

    def compute_golden(self, args, params):
        pass  # Physical IDs come from the kernel; validate invariants below.

    def compare_outputs(self, test_args, golden_args, output_names, params):
        if params["vector"] > 1:
            output = test_args.out.reshape(9, 3, 64, 16)
            physical = output[..., 3]
            # The fixed full-width prefix records the three physical IDs of every cluster.
            clusters = {tuple(ids) for ids in physical[0, :, :32].T.tolist()}
            assert len(clusters) == 32 and all(len(set(physical[0, role, :32].tolist())) == 32 for role in range(3))
            for task in range(9):
                n = 4 if task else 32
                mask = params["vector"] if task else 7
                active = [r for r in range(3) if mask & (1 << r)]
                for role in set(range(3)) - set(active):
                    assert not torch.any(output[task, role])
                slots = output[task, active, :n]
                assert torch.all(slots[..., 0] == 1) and torch.all(slots[..., 1] == 0)
                assert torch.all(slots[..., 2] == 100 * task + torch.arange(n))
                teams = {tuple(ids) for ids in physical[task, active, :n].T.tolist()}
                assert len(teams) == n and teams <= {tuple(ids[r] for r in active) for ids in clusters}
                assert not torch.any(output[task, :, n:])
            return
        output = test_args.out.reshape(9, 64, 16)
        width = 64 if params["vector"] == 1 else 32
        for task in range(9):
            n = 4 if task else width
            slots = output[task, :n]
            assert torch.all(slots[:, 0] == 1) and torch.all(slots[:, 1] == 0), (
                task,
                "call count",
                slots[:, :2].tolist(),
            )
            assert torch.equal(slots[:, 2], 100 * task + torch.arange(n, dtype=torch.int32)), (
                task,
                "barrier or block id",
                slots[:, 2].tolist(),
            )
            distinct = slots[:, 3].unique().numel()
            if task:
                assert distinct == n, (task, "cohort physical cores", slots[:, 3].tolist())
            elif distinct != n:
                print("ordinary_prefix_physical_cores", distinct, "blocks", n, flush=True)
            assert not torch.any(output[task, n:]), (task, "out of bounds")
        if params["skew"] == 2:
            prefix = output[0, :width]
            marked = prefix[:, 4].bool()
            assert torch.equal(marked, (torch.arange(width) + self.slow_parity) % 2 == 0)
            slow = prefix[marked]
            ends = slow[:, 8:10].contiguous().view(torch.int64).flatten()
            affected = 0
            for group in output[1:, :4]:
                starts = group[:, 6:8].contiguous().view(torch.int64).flatten()
                affected += int(((group[:, 3, None] == slow[:, 3]) & (starts[:, None] >= ends)).any())
            print("slow_parity", self.slow_parity, "cohorts_after_slow_prefix_on_same_core", affected, flush=True)
        print("prefix_block0_core", int(output[0, 0, 3]), "cohort_cores", output[1:, :4, 3].tolist(), flush=True)


if __name__ == "__main__":
    from simpler_setup.runtime_builder import RuntimeBuilder

    if os.getenv("PC_COHORT_LIB"):
        RuntimeBuilder._LIB_DIR = Path(os.environ["PC_COHORT_LIB"])
    if os.environ.get("PC_COHORT_PREPARE"):
        TestPartialCohort.compile_chip_callable("a5")
    else:
        SceneTestCase.run_module(__name__)
