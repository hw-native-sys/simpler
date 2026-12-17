#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOL = Path(__file__).resolve().parents[5] / ".claude/skills/dsv41-scheduler-benchmark/scripts/placement_bound.py"


@pytest.fixture
def bound():
    spec = importlib.util.spec_from_file_location("placement_bound", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_order_preserves_lane_order_and_completion_edges(bound):
    nodes = {
        0: {"sync": False, "units": [(0, 1, "lane0", 103)]},
        1: {"sync": False, "units": [(0, 1, "lane0", 107), (1, 1, "lane1", 109)]},
        2: {"sync": False, "units": []},
        3: {"sync": False, "units": [(0, 1, "lane1", 11)]},
    }
    positions = {(1, 0, 1): 100, (1, 1, 1): 110, (0, 0, 1): 300, (3, 0, 1): 400}
    ticks, schedule = bound.fixed_order(nodes, [(0, 2), (2, 3), (1, 3)], positions)
    assert ticks == 221
    assert [(s["task"], s["owner"], s["start"]) for s in schedule] == [
        (0, "lane0", 107),
        (1, "lane0", 0),
        (1, "lane1", 0),
        (3, "lane1", 210),
    ]


@pytest.mark.parametrize(("sync", "expected"), [(False, 13), (True, 17)])
def test_mix_roles_and_start_cohort_share_model_start(bound, sync, expected):
    nodes = {
        0: {"sync": False, "units": [(0, 0, "aic0", 10)]},
        1: {"sync": sync, "units": [(0, 0, "aic0", 3), (0, 1, "aiv0", 2), (1, 0, "aic1", 7)]},
    }
    positions = {(0, 0, 0): 0, (1, 0, 0): 20, (1, 0, 1): 21, (1, 1, 0): 22}
    ticks, schedule = bound.fixed_order(nodes, [], positions)
    assert ticks == expected
    assert [u["start"] for u in schedule] == [0, 10, 10, 10 if sync else 0]


def test_fixed_order_rejects_conflicting_common_start(bound):
    nodes = {0: {"sync": True, "units": [(0, 1, "lane", 10), (1, 1, "lane", 10)]}}
    with pytest.raises(ValueError, match="common-start"):
        bound.fixed_order(nodes, [], {(0, 0, 1): 0, (0, 1, 1): 10})


@pytest.fixture
def trace():
    events = [
        dict(
            kind="kernel_end",
            task_id=t,
            worker_id=0,
            cluster_index=2,
            cluster_lane=2,
            block_index=0,
            block_count=1,
            cycles=start + 13,
            kernel_start_cycles=start,
            dispatch_cycles=start - 1,
            finish_cycles=start + 15,
        )
        for t, start in ((0, 100), (2, 200))
    ]
    return {
        "chip_swimlane_level": 2,
        "metadata": {
            "runtime": "percounter",
            "scheduler_model": "calendar",
            "core_types": ["aiv"],
            "clock_freq_hz": 1000000000,
        },
        "calendar_task_events": {
            "records": events,
            "boundary_records": [],
            "folded_task_ids": [],
            "inline_completed_task_ids": [],
            "dropped": 0,
            "unmatched_deferred_updates": 0,
            "placement_tasks": [
                {"mask": 2, "blocks": 1, "sync_start": False, "fanin": []},
                {"mask": 0, "blocks": 1, "sync_start": False, "fanin": [0]},
                {"mask": 2, "blocks": 1, "sync_start": False, "fanin": [1]},
            ],
        },
        "aicore_tasks": [[0, 0, 1, 100, 113, 0, 0, 1], [0, 2, 2, 200, 213, 0, 0, 1]],
    }


def test_cli_joins_bound_attributes_and_worker_intervals(bound, trace, tmp_path, monkeypatch):
    capture = tmp_path / "chip_swimlane_records.json"
    output = tmp_path / "bound.json"
    capture.write_text(json.dumps(trace))
    validation = tmp_path / "bound-validation.json"
    receipt = {
        "passed": True,
        "device_count": 1,
        "captures": {"trace": "wrong digest"},
        "case": "operator",
        "chip_callables": {"chip": {"runtime": "percounter", "id": "test"}},
    }
    validation.write_text(json.dumps(receipt))
    monkeypatch.setattr("sys.argv", [str(TOOL), str(capture), str(validation), str(output)])
    with pytest.raises(ValueError, match="golden validation"):
        bound.main()
    receipt["captures"]["trace"] = hashlib.sha256(capture.read_bytes()).hexdigest()
    validation.write_text(json.dumps(receipt))
    bound.main()
    result = json.loads(output.read_text())
    assert result["lower_ticks"] == result["model_ticks"] == 26
    assert result["observed_kernel_span_ticks"] == 113
    assert result["workers"] == {"cluster2/lane2": 0}
    assert [(s["role"], s["start"]) for s in result["model_schedule"]] == [(1, 0), (1, 13)]
    with pytest.raises(FileExistsError):
        bound.main()


@pytest.mark.parametrize("problem", ["worker", "block", "missing", "unknown", "predicate", "drops", "defer", "edge"])
def test_rejects_incomplete_or_inconsistent_evidence(bound, trace, problem):
    capture = trace["calendar_task_events"]
    if problem == "worker":
        trace["aicore_tasks"][0][0] += 1
    elif problem == "block":
        trace["aicore_tasks"][0][-1] += 1
    elif problem == "missing":
        del capture["placement_tasks"]
    elif problem == "unknown":
        capture["placement_tasks"][2]["fanin"] = [7]
    elif problem == "predicate":
        capture["records"].pop()
        trace["aicore_tasks"].pop()
    elif problem == "drops":
        capture["dropped"] = 1
    elif problem == "defer":
        capture["records"].append({**capture["records"][0], "kind": "defer_registered", "deferred_group": 1})
    else:
        trace["aicore_tasks"][0][4] = 210
        capture["records"][0].update(cycles=210, finish_cycles=211)
    with pytest.raises(ValueError):
        bound.analyze(trace)


def test_validation_receipt_requires_fresh_successful_replay(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("lib_b8_replay", TOOL.with_name("lib_b8_replay.py"))
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    prepared = {
        "runtime_dir": str(runtime),
        "case": {"case_id": "operator"},
        "chip_callables": {"chip": {"runtime": "percounter", "id": "test"}},
    }
    monkeypatch.setitem(sys.modules, "pypto.runtime", SimpleNamespace(runner=SimpleNamespace(_generate_swimlane=None)))
    receipt = tmp_path / "bound-validation.json"
    with pytest.raises(ValueError, match="correctness"), replay.bound_capture(tmp_path, prepared):
        raise ValueError("correctness failed")
    assert not receipt.exists()
    with pytest.raises(ValueError, match="No chip swimlane records"), replay.bound_capture(tmp_path, prepared):
        pass
    with replay.bound_capture(tmp_path, prepared):
        raw = runtime / "dfx_outputs"
        raw.mkdir()
        (raw / "chip_swimlane_records.json").write_bytes(b"trace")
    result = json.loads(receipt.read_text())
    assert result["passed"] and result["captures"] == {
        "chip_swimlane_records.json": hashlib.sha256(b"trace").hexdigest()
    }
    with pytest.raises(FileExistsError, match="Archive"), replay.bound_capture(tmp_path, prepared):
        pass


@pytest.mark.parametrize(("mask", "physical_lane", "role"), [(2, 2, 1), (4, 1, 2)])
def test_standalone_vector_keeps_logical_role_and_observed_lane(bound, trace, mask, physical_lane, role):
    capture = trace["calendar_task_events"]
    for task in (capture["placement_tasks"][0], capture["placement_tasks"][2]):
        task["mask"] = mask
    for event in capture["records"]:
        event["cluster_lane"] = physical_lane
    result = bound.analyze(trace)
    assert {(s["role"], s["owner"]) for s in result["model_schedule"]} == {(role, f"cluster2/lane{physical_lane}")}
