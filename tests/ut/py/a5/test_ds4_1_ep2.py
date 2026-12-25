# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for the standalone EP2 worker and capture reports."""

import json

import pytest

from tests.st.a5.host_build_graph.ds4_1_ep2_2card import report, run


def test_worker_keeps_device_order_without_starting_chips():
    with run.build_worker([6, 3]) as worker:
        assert [chip.device_id for chip in worker.topology.workers] == [6, 3]
    with pytest.raises(ValueError, match="distinct"):
        run.build_worker([3, 3])


def test_mix_requires_a_cube_even_when_the_block_count_matches():
    deps = {"tasks": [{"task_id": "47", "block_num": 1, "kernel_ids": [48, 49, 49]}]}
    blocks = [[worker, 47, 1, 10, 12, 0, 0, 1] for worker in range(3)]
    end = {"status": 0, "dropped_records": 0}
    collection = dict(
        verdict="published",
        processing_complete=True,
        metadata_complete=True,
        execution_end=end,
        not_received_buffers=0,
        unpublished_loss=0,
        transport_retired_records=0,
    )
    records = dict(
        chip_swimlane_level=2,
        metadata=dict(core_types=["aic", "aiv", "aiv"], collection=collection, clock_freq_hz=1000000),
        calendar_task_events={"dropped": 0},
        aicore_tasks=blocks,
    )
    assert report.l2_summary(records, deps, 0)["executions_by_core_type"] == {"aic": 1, "aiv": 2}
    blocks[0][0] = 2
    with pytest.raises(ValueError, match="core type"):
        report.l2_summary(records, deps, 0)
    blocks[0][0] = 0
    records["chip_swimlane_level"] = 1
    with pytest.raises(ValueError, match="requires an L2"):
        report.l2_summary(records, deps, 0)
    records["chip_swimlane_level"] = 2
    end["dropped_records"] = 1
    with pytest.raises(ValueError, match="incomplete"):
        report.l2_summary(records, deps, 0)


def test_report_rejects_mixed_captures_and_preserves_prior_results(tmp_path):
    (tmp_path / "program.json").write_text(json.dumps({"program_id": "A"}))
    (tmp_path / "run.json").write_text(json.dumps({"capture": "graph", "program_id": "A"}))
    timing = tmp_path / "timing"
    timing.mkdir()
    (timing / "run.json").write_text(json.dumps({"capture": "l2", "program_id": "B"}))
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="prepared program"):
        report.report(tmp_path, tmp_path, timing, out)
    assert not out.exists()
    out.mkdir()
    with pytest.raises(FileExistsError):
        report.report(tmp_path, tmp_path, None, out)
