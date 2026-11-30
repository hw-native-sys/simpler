#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib
import json
import struct
from pathlib import Path

import pytest

pytestmark = pytest.mark.manual
PRODUCTION = Path(__file__).resolve().parents[1] / "production"


@pytest.fixture
def bound(monkeypatch):
    monkeypatch.syspath_prepend(str(PRODUCTION))
    return importlib.import_module("placement_bound")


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
def capture(tmp_path):
    run = tmp_path / "capture" / "run0"
    run.mkdir(parents=True)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "case.json").write_text(json.dumps({"device_count": 1, "flavor": "pypto_lib_latest", "case": "engram"}))
    plan = (
        struct.pack("<2Q", 0x4453563431523031, 104)
        + bytes(56)
        + b"".join(struct.pack("<4IQ8i", 2, 0, 0, 0, source, -1, 0, -1, 1, 0, 0, -1, 0) for source in (71, 72, 73))
    )
    (bundle / "plan-rank0.bin").write_bytes(plan)
    (run.parent / "replay-plan.bin").write_bytes(plan)
    (run.parent / "result.json").write_text(
        json.dumps(
            {
                "runtime": "percounter",
                "ranks": 1,
                "passed": True,
                "snapshot_inputs": True,
                "validated_against_fused_prefix": True,
                "rounds": 1,
                "warmup": 0,
            }
        )
    )
    (run / "source-task-map.txt").write_text("71 0\n72 1\n73 2\n")
    (run / "deps.json").write_text(
        json.dumps(
            {
                "tasks": [{"task_id": t, "kernel_ids": [-1, 0, -1], "block_num": 1} for t in range(3)],
                "edges": [{"pred": 0, "succ": 1}, {"pred": 1, "succ": 2}],
            }
        )
    )
    trace = {
        "chip_swimlane_level": 2,
        "metadata": {"runtime": "percounter", "clock_freq_hz": 1_000_000_000, "core_types": ["aiv"]},
        "aicore_tasks": [[0, t, t + 1, 100 * t + 500, 100 * t + 513, 0, 1] for t in range(3)],
        "percounter_task_events": {
            "dropped": 0,
            "unmatched_deferred_updates": 0,
            "folded_task_ids": [],
            "inline_completed_task_ids": [],
            "records": [
                {
                    "kind": "kernel_end",
                    "worker_id": 0,
                    "cluster_index": 2,
                    "cluster_lane": 2,
                    "task_id": t,
                    "block_index": 0,
                    "block_count": 1,
                    "run_epoch": 1,
                    "dispatch_cycles": 100 * t + 499,
                    "kernel_start_cycles": 100 * t + 500,
                    "cycles": 100 * t + 513,
                    "finish_cycles": 100 * t + 552,
                }
                for t in range(3)
            ],
        },
    }
    trace_path = run / "chip_swimlane_records.json"
    trace_path.write_text(json.dumps(trace))
    return bundle, run, trace_path


def test_cli_uses_raw_kernel_return_ticks_and_preserves_physical_lane(bound, capture, tmp_path, monkeypatch):
    bundle, run, _ = capture
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["placement_bound.py", str(bundle), str(run.parent), str(output)])
    bound.main()
    result = json.loads((output / "run0.json").read_text())
    assert result["clock_freq_hz"] == 1_000_000_000
    assert result["observed_kernel_span_ticks"] == 213
    assert result["lower_ticks"] == 39
    assert result["workers"] == {"cluster2/lane2": 0}
    assert [(unit["owner"], unit["role"], unit["duration"]) for unit in result["model_schedule"]] == [
        ("cluster2/lane2", 1, 13)
    ] * 3


@pytest.mark.parametrize(
    ("mutation", "message"),
    [("deferred", "Deferred completion"), ("worker", "disagree"), ("epoch", "disagree"), ("blocks", "block count")],
)
def test_rejects_unsupported_and_inconsistent_trace(bound, capture, mutation, message):
    _, run, path = capture
    trace = json.loads(path.read_text())
    if mutation == "deferred":
        event = trace["percounter_task_events"]["records"][0]
        trace["percounter_task_events"]["records"].append({**event, "kind": "defer_registered"})
    elif mutation == "epoch":
        trace["aicore_tasks"][0][6] += 1
    elif mutation == "blocks":
        trace["percounter_task_events"]["records"][0]["block_count"] += 1
    else:
        trace["aicore_tasks"][0][4] += 1
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match=message):
        bound.read_round(run, {71: False, 72: False, 73: False}, {71, 72, 73})


def test_cli_rejects_plan_with_only_start_bit_changed(bound, capture, tmp_path, monkeypatch):
    bundle, run, _ = capture
    plan = bundle / "plan-rank0.bin"
    data = bytearray(plan.read_bytes())
    sync_offset = struct.calcsize("<2Q") + struct.calcsize("<4IQ8i") + struct.calcsize("<4IQ4i")
    struct.pack_into("<i", data, sync_offset, 1)
    plan.write_bytes(data)
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["placement_bound.py", str(bundle), str(run.parent), str(output)])
    with pytest.raises(ValueError, match="does not match"):
        bound.main()
    assert not output.exists()


def test_cli_does_not_mix_old_results(bound, capture, tmp_path, monkeypatch):
    bundle, run, _ = capture
    output = tmp_path / "output"
    output.mkdir()
    old = output / "run9.json"
    old.write_text("{}")
    monkeypatch.setattr("sys.argv", ["placement_bound.py", str(bundle), str(run.parent), str(output)])
    with pytest.raises(ValueError, match="new output directory"):
        bound.main()
    assert list(output.iterdir()) == [old]


@pytest.mark.parametrize(
    ("extra_gap", "observed", "status"),
    [(False, 110, "MODEL_EXCEEDS_OBSERVED_SPAN"), (True, 131, "EXACT_COMMON_START_MODEL")],
)
def test_staggered_mix_cannot_report_model_as_lower_bound(
    bound, capture, tmp_path, monkeypatch, extra_gap, observed, status
):
    bundle, run, _ = capture
    nodes = {
        0: {"sync": False, "units": [(0, 0, "cluster1/lane0", 20)]},
        1: {
            "sync": True,
            "units": [
                (0, 0, "cluster0/lane0", 100),
                (0, 1, "cluster0/lane1", 100),
                (1, 0, "cluster1/lane0", 1),
                (1, 1, "cluster1/lane1", 1),
            ],
        },
    }
    starts = {(0, 0, 0): 0, (1, 0, 0): 10, (1, 0, 1): 10, (1, 1, 0): 21, (1, 1, 1): 21}
    if extra_gap:
        nodes[2] = {"sync": False, "units": [(0, 0, "cluster2/lane0", 1)]}
        starts[2, 0, 0] = 130
    monkeypatch.setattr(bound, "read_round", lambda *_: (nodes, [], starts, {}, 1_000_000_000, observed))
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["placement_bound.py", str(bundle), str(run.parent), str(output)])
    bound.main()
    result = json.loads((output / "run0.json").read_text())
    assert result["status"] == status
    assert result["model_ticks"] == 120
    assert result["lower_ticks"] == 100
