#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph Execution preserves MIX active slots and multi-block SPMD metadata."""

import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import Scalar, SceneTestCase, TaskArgsBuilder, TensorArg, scene_test
from simpler_setup.tools._runtime_dispatch import CALENDAR_MODEL
from simpler_setup.tools.swimlane_converter import read_perf_data

FLOATS_PER_CACHE_LINE = 16
SLOTS_PER_BLOCK = 3
MAX_CLUSTERS = 36
TOTAL_FLOATS = MAX_CLUSTERS * SLOTS_PER_BLOCK * FLOATS_PER_CACHE_LINE


@pytest.mark.scheduler_mode("calendar")
@scene_test(level=2, runtime="host_build_graph")
class TestGraphExecutionMixSpmdHostBuildGraphA5(SceneTestCase):
    RTOL = 0
    ATOL = 0

    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/graph_execution_mix_spmd_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT, D.INOUT, D.INOUT, D.SCALAR],
        },
        "incores": [
            {
                "func_id": 0,
                "source": "kernels/aic/kernel_spmd_mix.cpp",
                "core_type": "aic",
                "signature": [D.INOUT],
            },
            {
                "func_id": 1,
                "source": "kernels/aiv/kernel_spmd_mix.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT],
            },
            {
                "func_id": 2,
                "source": "kernels/aiv/kernel_spmd_mix.cpp",
                "core_type": "aiv",
                "signature": [D.INOUT],
            },
        ],
    }

    CASES = [
        {
            "name": "record_then_replay_mix_spmd",
            "platforms": ["a5sim", "a5"],
            "params": {},
        },
        {
            "name": "partial_sync_2",
            "platforms": ["a5sim", "a5"],
            "params": {"blocks": 2},
        },
    ]

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("blocks_1", torch.zeros(TOTAL_FLOATS, dtype=torch.float32)),
            TensorArg("blocks_2", torch.zeros(TOTAL_FLOATS, dtype=torch.float32)),
            TensorArg("blocks_3", torch.zeros(TOTAL_FLOATS, dtype=torch.float32)),
            Scalar("blocks", params.get("blocks", 0)),
        )

    def compute_golden(self, args, params):
        # The exact whole-device cluster count is platform-provided. Validate
        # it from the first execution and require both Graph replays to match.
        pass

    def compare_outputs(self, test_args, golden_args, output_names, params):
        outputs = [test_args.blocks_1, test_args.blocks_2, test_args.blocks_3]
        assert torch.equal(outputs[0], outputs[1])
        assert torch.equal(outputs[0], outputs[2])

        cache_line_heads = outputs[0].reshape(-1, FLOATS_PER_CACHE_LINE)[:, 0]
        nonzero = torch.nonzero(cache_line_heads, as_tuple=False)
        assert nonzero.numel() > 0, "SPMD Graph did not execute any non-zero block"
        cluster_count = int(cache_line_heads.max().item()) + 1
        assert 1 < cluster_count <= MAX_CLUSTERS
        if params.get("blocks"):
            assert cluster_count == params["blocks"], "partial cohort did not execute its requested block count"

        expected = torch.zeros_like(cache_line_heads)
        for block_idx in range(cluster_count):
            begin = block_idx * SLOTS_PER_BLOCK
            expected[begin : begin + SLOTS_PER_BLOCK] = float(block_idx)
        assert torch.equal(cache_line_heads, expected)

    def _run_and_validate_l2(self, worker, callable_obj, case, **kwargs):
        """Check per-lane kernel IDs on Graph replays and execution coverage in L4 captures."""
        # Exercise the exporter and decoder on the existing two-block case in the default ST run.
        capture = case["params"].get("blocks") and not kwargs.get("output_prefix") and kwargs.get("rounds", 1) == 1
        with TemporaryDirectory() if capture else nullcontext() as temp:
            if temp:
                kwargs.update(enable_chip_swimlane=2, output_prefix=temp)
            super()._run_and_validate_l2(worker, callable_obj, case, **kwargs)
            level = kwargs.get("enable_chip_swimlane", 0)
            if level in (1, 2, 4):
                if getattr(worker, "_config", {}).get("collect_across_runs"):
                    worker.flush_diagnostics()
                self._check_graph_capture(Path(kwargs["output_prefix"]), case, level)

    @staticmethod
    def _check_graph_capture(prefix, case, level):
        captures = list(prefix.rglob("chip_swimlane_records.json"))
        assert len(captures) == 1, captures
        data = read_perf_data(captures[0])
        assert data["scheduler_model"] == CALENDAR_MODEL
        raw = json.loads(captures[0].read_text())
        if level in (1, 2):
            assert raw["graph_kernel_ids"] == [[[0, 1, 2]]]
            instances = [(row["shell"], row["template_index"]) for row in data["graph_instances"]]
            assert instances == [(0, 0), (1, 0), (2, 0)]
        else:
            # Three adjacent Graphs share two boundaries, including on idle lanes.
            sync_by_worker = defaultdict(list)
            for event in data["calendar_task_events"]["boundary_records"]:
                if event["kind"] in ("sync_all_issued", "sync_all_received"):
                    sync_by_worker[event["worker_id"]].append((event["boundary"], event["kind"]))
            expected_sync = [(i, kind) for i in (1, 2) for kind in ("sync_all_issued", "sync_all_received")]
            assert sync_by_worker == {worker: expected_sync for worker in range(raw["metadata"]["num_cores"])}
        cohorts = defaultdict(list)
        for row in data["tasks"]:
            if level in (1, 2):
                assert row["func_id"] == row["subtask_slot"] == row["cluster_lane"]
            cohorts[row["task_id"]].append(row)
        assert len(cohorts) == 3, "each Graph invocation must execute its own MIX sync cohort"
        if level in (1, 2):
            assert {cohort[0]["parent_task_id"] for cohort in cohorts.values()} == {0, 1, 2}
        for cohort in cohorts.values():
            (count,) = {row["block_num"] for row in cohort}
            assert count == case["params"].get("blocks", count)
            expected = {(block, lane) for block in range(count) for lane in range(SLOTS_PER_BLOCK)}
            assert len(cohort) == len(expected)
            assert {(row["block_idx"], row["cluster_lane"]) for row in cohort} == expected


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
