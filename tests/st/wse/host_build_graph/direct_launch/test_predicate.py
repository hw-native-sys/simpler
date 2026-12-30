#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Predicate readiness and false-dispatch retirement over fixed SRAM views."""

import json
from functools import lru_cache
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, RunPreparationRefused, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.wse.host_build_graph.fixed_sram_layout import copy_from, copy_to, layout_view, release_view
from tests.st.wse.host_build_graph.scene_helpers import build_callable, convert_swimlane

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@lru_cache
def build_predicate(platform):
    here = Path(__file__).parent / "kernels"
    return build_callable(
        platform,
        here,
        "predicate_orch.cpp",
        [D.INOUT] * 3,
        [("predicate_value.cpp", [D.INOUT, D.IN, D.IN])],
    )


@pytest.mark.parametrize(
    ("enabled", "level", "gate_core"),
    [
        pytest.param(False, 1, 0, marks=pytest.mark.manual(["wsesim"])),
        pytest.param(False, 2, 0, marks=pytest.mark.manual(["wsesim"])),
        pytest.param(True, 2, 0, marks=pytest.mark.manual(["wsesim"])),
        pytest.param(True, 2, 2, id="remote-gate"),
    ],
)
def test_predicate_fixed_sram(tmp_path, st_platform, st_device_ids, enabled, level, gate_core):
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    worker.init()
    try:
        handle = worker.register(build_predicate(st_platform))
        values = [torch.full((16,), -1.0), torch.full((16,), -1.0), torch.full((16,), -1, dtype=torch.int32)]
        windows, args = [], TaskArgs()
        for index, value in enumerate(values):
            window = layout_view(worker, value.nbytes, core=(0, 1, gate_core)[index])
            copy_to(worker, window, value)
            args.add_tensor(
                window.tensor(shapes=(16,), dtype=DataType.INT32 if index == 2 else DataType.FLOAT32),
                TensorArgType.INOUT,
            )
            windows.append(window)
        args.add_scalar(2 if enabled else 1)
        config = CallConfig()
        config.enable_chip_swimlane = level
        config.output_prefix = str(tmp_path)
        if gate_core != 0:
            with pytest.raises(RunPreparationRefused):
                worker.run(handle, args, config)
            assert (tmp_path / "wse_prepare_error.txt").read_text().strip() == "WSE predicate cannot read remote SRAM"
            assert not (tmp_path / "wse_events.jsonl").exists()
        else:
            worker.run(handle, args, config)
        for value, window in zip(values, windows):
            copy_from(worker, value, window)
            release_view(worker, window)
        worker.unregister(handle)
        if gate_core != 0:
            assert all(torch.all(value == -1) for value in values)
            return
        expected = 999.0 if enabled else 42.0
        assert values[0][0].item() == values[1][0].item() == expected
        assert values[2][0].item() == int(enabled)
        assert all(torch.all(value[1:] == -1) for value in values)
        rows = [json.loads(line) for line in (tmp_path / "wse_events.jsonl").read_text().splitlines()]
        events = rows[1:]
        done = {e["task"]: e["seq"] for e in events if e["kind"] == 6}
        assert len(done) == rows[0]["expected_tasks"] == 4
        skipped = [e for e in events if e["kind"] == 11]
        assert len(skipped) == (0 if enabled else 1)
        trace = convert_swimlane(tmp_path)["traceEvents"]
        intervals = [e for e in trace if e.get("cat") == "wse.kernel"]
        assert len(intervals) == 4 - len(skipped)
        skipped_blocks = {(e["task"], e["core"], e["pe"]) for e in skipped}

        def placement(e):
            return e["args"]["task"], e["args"]["core_id"], e["args"]["pe_id"]

        if level == 1:
            assert all(e["ph"] == "M" or e.get("cat") == "wse.kernel" for e in trace)
        else:
            assert skipped_blocks == {placement(e) for e in trace if e["name"] == "Block skipped"}
        assert skipped_blocks.isdisjoint(placement(e) for e in intervals)
        assert done[0] < done[2] < done[3]
        assert done[1] < done[2]
    finally:
        worker.close()
