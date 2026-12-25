#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check a four-block sync-start consumer behind an AIC or a full wave of AIVs.

Each consumer checks its share of the producer writes. A full wave can need a
global drain until the scheduler observes enough producer ACKs. The scheduler
test EarlySyncStartLocalOwner controls ACK and FIN to verify local staging
in both idle and pending slots.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.tools.dfx_output import execution_directories
from simpler_setup.tools.swimlane_converter import read_perf_data

FLOATS_PER_CACHE_LINE = 16
MAX_CONSUMER_BLOCKS = 8
MAX_PRODUCER_BLOCKS = 72
OUTPUT_CACHE_LINES = MAX_CONSUMER_BLOCKS + MAX_PRODUCER_BLOCKS


@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestSyncStartEarlyLocalOwner(SceneTestCase):
    RTOL = 0
    ATOL = 0

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/sync_start_early_local_owner_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT],
        },
        "incores": [
            {
                "func_id": 0,
                "name": "PRODUCER_AIC",
                "source": "../../spmd_multiblock_aiv/kernels/aiv/kernel_spmd_write.cpp",
                "core_type": "aic",
                "signature": [D.INOUT],
            },
            {
                "func_id": 1,
                "name": "SYNC_START_CONSUMER_AIV",
                "source": "kernels/aiv/kernel_spmd_consume.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT],
            },
            {
                "func_id": 2,
                "name": "PRODUCER_AIV",
                "source": "../../spmd_multiblock_aiv/kernels/aiv/kernel_spmd_write.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT],
            },
        ],
    }

    CASES = [
        {
            "name": "local_idle",
            "platforms": ["a2a3sim", "a2a3"],
            "manual": True,
            "params": {"mode": 0, "consumer_blocks": 4},
        },
        {
            "name": "local_pending",
            "platforms": ["a2a3sim", "a2a3"],
            "manual": True,
            "params": {"mode": 1, "consumer_blocks": 4},
        },
    ]

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("output", torch.full((OUTPUT_CACHE_LINES * FLOATS_PER_CACHE_LINE,), -1.0, dtype=torch.float32)),
            Scalar("mode", int(params["mode"])),
            Scalar("consumer_blocks", int(params["consumer_blocks"])),
        )

    def compute_golden(self, args, params):
        for block_idx in range(int(params["consumer_blocks"])):
            args.output[block_idx * FLOATS_PER_CACHE_LINE] = float(block_idx)

    def _build_config(self, config_dict, *args, **kwargs):
        config = super()._build_config(config_dict, *args, **kwargs)
        self._trace_perf_level = config.enable_chip_swimlane
        if self._trace_perf_level >= 3:
            assert config.output_prefix, "chip swimlane enabled without an output prefix"
            self._trace_prefix = Path(config.output_prefix)
            self._previous_executions = set(execution_directories(self._trace_prefix))
        return config

    def compare_outputs(self, test_args, golden_args, output_names, params):
        super().compare_outputs(test_args, golden_args, output_names, params)
        if getattr(self, "_trace_perf_level", 0) < 3:
            return

        # Repeated cases can share a timestamped prefix.
        [current] = set(execution_directories(self._trace_prefix)) - self._previous_executions
        perf_path = current / "chip_swimlane_records.json"
        assert perf_path.exists(), f"chip_swimlane_records.json missing under {perf_path.parent}"

        perf = read_perf_data(perf_path)
        assert int(perf.get("chip_swimlane_level", 0)) >= 3, f"scheduler phases missing from {perf_path}"
        phase_records = [record for thread in perf.get("scheduler_records", []) for record in thread]
        assert phase_records, f"scheduler phase capture is empty under {perf_path}"
        blocks = Counter()
        for record in phase_records:
            blocks[record["phase"]] += int(record.get("tasks_processed", 0))

        expected = int(params["consumer_blocks"])
        # The producer and consumer receive consecutive task IDs in the same manual scope.
        _, consumer = sorted({task["task_id"] for task in perf["tasks"]})
        cohort = [task for task in perf["tasks"] if task["task_id"] == consumer]
        assert len(cohort) == expected and len({task["core_id"] for task in cohort}) == expected, (
            f"expected {expected} distinct consumer cores, artifact={perf_path}"
        )

        early = blocks["early_dispatch"]
        if {"drain", "drain_prepare", "drain_publish"}.intersection(blocks):
            assert params["mode"] == 1, f"idle AIVs entered global drain: {blocks}, artifact={perf_path}"
            assert early == 0 and blocks["drain_publish"] == expected, (
                f"incomplete sync-start drain: {blocks}, expected {expected} blocks, artifact={perf_path}"
            )
        else:
            # A producer that finishes before early staging leaves the whole cohort ready.
            assert early in (0, expected), f"partial early dispatch: {early}/{expected} blocks, artifact={perf_path}"


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
