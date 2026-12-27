#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""HBG calendar profiling levels, task milestones and stream reuse."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.scene_test import compile_chip_callable_spec
from simpler_setup.tools._core_swimlane_convert import read_capture_metadata
from simpler_setup.tools._runtime_dispatch import CALENDAR_MODEL, HBG_RUNTIME
from simpler_setup.tools.hbg import display
from simpler_setup.tools.swimlane_converter import generate_chrome_trace_json, read_perf_data
from tests.st.a5.core_swimlane import check_core_only, check_exported_intervals

pytestmark = [
    pytest.mark.platforms(["a5", "a5sim"]),
    pytest.mark.runtime(HBG_RUNTIME),
    pytest.mark.device_count(1),
    pytest.mark.manual,
]

# Exceeds one 1024-record buffer per AIC even on the widest supported A5.
BLOCKS = 16385
PROFILE_BLOCKS = 17
TASKS = 3
EXECUTIONS = BLOCKS * TASKS
STRIDE = 16


def build_callable(platform):
    kernels = Path(__file__).resolve().parents[2] / "spmd_multiblock_aic/kernels"
    spec = {
        "orchestration": {
            "source": str(Path(__file__).resolve().parent / "kernels/orchestration/streaming_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.INOUT, D.IN],
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(kernels / "aic/kernel_stamp_block.cpp"),
                "core_type": "aic",
                "signature": [D.INOUT],
            },
        ],
    }
    return compile_chip_callable_spec(spec, platform, HBG_RUNTIME, (str(__file__), platform, HBG_RUNTIME))


def test_l1_rotates_and_reuses_buffers(st_platform, st_device_ids, tmp_path):
    worker = Worker(WorkerSpec(2, device_id=int(st_device_ids[0])), platform=st_platform, runtime=HBG_RUNTIME)
    try:
        handle = worker.register(build_callable(st_platform))
        worker.init()
        memory = worker.device_memory()
        host = torch.zeros(EXECUTIONS * STRIDE, dtype=torch.float32)
        golden = torch.zeros_like(host)
        golden[::STRIDE] = torch.arange(BLOCKS, dtype=torch.float32).repeat(TASKS)
        golden[1::STRIDE] = BLOCKS
        buffer = memory.malloc(host.nbytes)
        try:
            args = TaskArgs()
            args.add_tensor(buffer.tensor(shapes=(EXECUTIONS * STRIDE,), dtype=DataType.FLOAT32), TensorArgType.INOUT)
            args.add_scalar(BLOCKS)
            previous_sequence = 0
            for run, level in enumerate((1, 0, 1)):
                host.zero_()
                worker.copy_to(buffer, host)
                config = CallConfig()
                config.enable_chip_swimlane = level
                output = tmp_path / f"run{run}"
                output.mkdir()
                config.output_prefix = str(output)
                worker.run(handle, args, config)
                worker.copy_from(host, buffer)
                torch.testing.assert_close(host, golden, rtol=0, atol=0)
                paths = list(output.rglob("chip_swimlane_records.json"))
                if level == 0:
                    assert not paths
                    continue
                assert len(paths) == 1
                capture = json.loads(paths[0].read_text())
                assert capture["metadata"]["runtime"] == HBG_RUNTIME
                assert capture["metadata"]["scheduler_model"] == CALENDAR_MODEL
                assert capture["chip_swimlane_level"] == 1
                rows = capture["aicore_tasks"]
                assert len(rows) == EXECUTIONS
                assert len({(r[0], r[2]) for r in rows}) == EXECUTIONS
                assert Counter(r[1] for r in rows) == {0: BLOCKS, 1: BLOCKS, 2: BLOCKS}
                assert all(r[4] >= r[3] > 0 and r[7] == BLOCKS for r in rows)
                assert {r[6] for r in rows if r[1] == 0} == set(range(BLOCKS))
                counts = Counter(r[0] for r in rows)
                assert max(counts.values()) > 1024
                assert all(1 <= r[2] <= counts[r[0]] for r in rows)
                end = capture["metadata"]["collection"]["execution_end"]
                assert end["sequence"] > previous_sequence and end["status"] == end["dropped_records"] == 0, end
                assert all(len(row) == 8 for row in rows)
                assert all(end["start_cycle"] <= row[3] <= row[4] <= end["end_cycle"] for row in rows), end
                previous_sequence = end["sequence"]
        finally:
            memory.free(buffer)
    finally:
        worker.close()


def _check_task_milestones(milestones, blocks, level):
    assert milestones["dropped"] == milestones["unmatched_deferred_updates"] == 0
    boundary_records = milestones["boundary_records"]
    assert all(record["cycles"] > 0 for record in boundary_records)
    per_block = defaultdict(list)
    for event in milestones["records"]:
        if event["kind"] in (
            "handoff_load_binding",
            "handoff_wait_barrier",
            "handoff_prefetch_binding",
            "handoff_signal_barrier",
            "handoff_relay_barrier",
            "handoff_spill_row",
            "handoff_mix_arrival",
        ):
            assert level == 2 and 0 < event["cycles"] <= event["end_cycles"]
            continue
        per_block[(event["task_id"], event["block_index"])].append(event)
    assert len(per_block) == blocks * TASKS
    for events in per_block.values():
        by_kind = {e["kind"]: e for e in events}
        expected = {"kernel_end", "completion_issue"}
        if level >= 3:
            expected.update(("row_begin", "inputs_ready", "ready", "local_retired"))
        assert len(events) == len(expected) and by_kind.keys() == expected
        kernel, completion = by_kind["kernel_end"], by_kind["completion_issue"]
        assert 0 < kernel["dispatch_cycles"] <= kernel["kernel_start_cycles"] <= kernel["cycles"]
        assert kernel["cycles"] <= kernel["finish_cycles"] <= completion["cycles"]
        if level == 2:
            assert kernel["finish_cycles"] == kernel["cycles"]
            assert kernel["row_index"] >= 0 and 0 < kernel["row_begin_cycles"] <= kernel["dispatch_cycles"]
        if level >= 3:
            assert by_kind["row_begin"]["cycles"] <= by_kind["inputs_ready"]["cycles"] <= by_kind["ready"]["cycles"]
            assert by_kind["ready"]["cycles"] <= kernel["dispatch_cycles"]
            assert completion["cycles"] <= by_kind["local_retired"]["cycles"]
        assert completion["contribution"] == 1
        assert all(e["block_count"] == blocks for e in events)
        assert len({e["worker_id"] for e in events}) == 1


@pytest.mark.parametrize(
    "levels",
    [
        pytest.param((1, 0, 1), id="1"),
        pytest.param((2, 0, 2), id="2"),
        pytest.param((3, 0, 3), id="3"),
        pytest.param((4, 0, 4), id="4"),
        pytest.param((1, 3, 1, 4, 2, 0, 3), id="mixed"),
    ],
)
def test_profile_levels(st_platform, st_device_ids, tmp_path, levels):
    _run_profile_levels(st_platform, st_device_ids, tmp_path, levels)


@pytest.mark.platforms(["a5"])
@pytest.mark.parametrize("levels", [pytest.param((2,), id="window"), pytest.param((1, 2, 3, 4, 0), id="continuous")])
def test_core_swimlane_worker_bindings(st_platform, st_device_ids, tmp_path, levels):
    _run_profile_levels(st_platform, st_device_ids, tmp_path, levels, core_swimlane=True)
    for run, level in enumerate(levels):
        root = tmp_path / f"run{run}"
        (path,) = root.rglob("core_swimlane/core_swimlane.bin")
        if not level:
            assert not list(root.rglob("chip_swimlane_records.json"))
            check_core_only(path, HBG_RUNTIME, PROFILE_BLOCKS * TASKS)
            continue
        (chip_path,) = root.rglob("chip_swimlane_records.json")
        assert path.parent.parent == chip_path.parent
        chip = json.loads(chip_path.read_bytes())
        capture = read_capture_metadata(path)
        assert chip["chip_swimlane_level"] == level
        assert len(chip["aicore_tasks"]) == PROFILE_BLOCKS * TASKS
        _check_calendar_timing(chip, PROFILE_BLOCKS, level)
        end = chip["metadata"]["collection"]["execution_end"]
        assert capture["capture_complete"]
        assert (capture["execution_sequence"], capture["recording_key"]) == (end["sequence"], end["recording_key"])
        assert all(core["task_marks"] for core in capture["cores"] if core["worker_id"] is not None)
        check_exported_intervals(path, chip["aicore_tasks"], HBG_RUNTIME)
        if level >= 3:
            _check_calendar_bindings(capture, chip)


def _check_calendar_bindings(capture, chip):
    # Calendar streams carry the AICore's own physical ID, independent of the L0 handshake.
    by_physical = {core["physical_core_id"]: core for core in capture["cores"]}
    streams = chip["scheduler_records"]["streams"]
    assert {row[0] for row in chip["aicore_tasks"]} <= {s["worker_id"] for s in streams}
    for stream in streams:
        core = by_physical[stream["physical_core_id"]]
        assert core["worker_id"] == stream["worker_id"], core
        assert {1: "aic", 2: "aiv"}[core["core_type"]] == stream["core_type"], core


def _check_calendar_timing(raw, blocks, level):
    if level >= 2:
        rows = raw["aicore_tasks"]
        timing = raw["scheduler_tasks"]
        assert timing["producer"] == "aicore"
        assert timing["finish_boundary"] == ("kernel_return" if level == 2 else "output_fence")
        assert {(r[0], r[1]) for r in timing["records"]} == {(r[0], r[2]) for r in rows}
        _check_task_milestones(raw["calendar_task_events"], blocks, level)
        assert all(
            event["kind"] == "calendar_exit_wait" and event["boundary"] == 0
            for event in raw["calendar_task_events"]["boundary_records"]
        )
        assert any(
            0 < r["ready_publish_start_cycles"] <= r["ready_publish_end_cycles"]
            for r in raw["aicpu_lifecycle_records"]
            if "ready_publish_start_cycles" in r
        )
        assert any(r["sinks_observed_cycles"] for r in raw["aicpu_lifecycle_records"] if "sinks_observed_cycles" in r)
    else:
        assert not raw.get("scheduler_tasks", {}).get("records")
        assert "calendar_task_events" not in raw


def _run_profile_levels(st_platform, st_device_ids, tmp_path, levels, *, core_swimlane=False):
    blocks = PROFILE_BLOCKS
    retained = core_swimlane and len(levels) > 1
    # Keep the sampler running across level changes. A stopped A5 sampler
    # can return zero bytes after a restart on the same Worker.
    worker = Worker(
        WorkerSpec(2, device_id=int(st_device_ids[0])),
        platform=st_platform,
        runtime=HBG_RUNTIME,
        collect_across_runs=retained,
    )
    try:
        handle = worker.register(build_callable(st_platform))
        worker.init()
        memory = worker.device_memory()
        host = torch.zeros(blocks * TASKS * STRIDE, dtype=torch.float32)
        golden = torch.zeros_like(host)
        golden[::STRIDE] = torch.arange(blocks, dtype=torch.float32).repeat(TASKS)
        golden[1::STRIDE] = blocks
        buffer = memory.malloc(host.nbytes)
        try:
            args = TaskArgs()
            args.add_tensor(buffer.tensor(shapes=(host.numel(),), dtype=DataType.FLOAT32), TensorArgType.INOUT)
            args.add_scalar(blocks)
            for run, level in enumerate(levels):
                worker.copy_to(buffer, torch.zeros_like(host))
                config = CallConfig()
                config.enable_chip_swimlane = level
                config.enable_core_swimlane = core_swimlane
                output = tmp_path / f"run{run}"
                output.mkdir()
                config.output_prefix = str(output)
                worker.run(handle, args, config)
                worker.copy_from(host, buffer)
                torch.testing.assert_close(host, golden, rtol=0, atol=0)
                if retained:
                    # The level-2 Worker publishes retained captures by close().
                    continue
                paths = list(output.rglob("chip_swimlane_records.json"))
                if level == 0:
                    assert not paths
                    continue
                assert len(paths) == 1
                raw = json.loads(paths[0].read_text())
                assert raw["chip_swimlane_level"] == level
                assert raw["metadata"]["runtime"] == HBG_RUNTIME
                assert raw["metadata"]["scheduler_model"] == CALENDAR_MODEL
                rows = raw["aicore_tasks"]
                assert len(rows) == blocks * TASKS
                _check_calendar_timing(raw, blocks, level)
                if level >= 3:
                    streams = raw["scheduler_records"]["streams"]
                    assert streams and all(s["capture"]["dropped"] == 0 for s in streams)
                    kinds = {r["kind"] for s in streams for r in s["records"]}
                    assert {"scalar_window", "scalar_trace_finish"} <= kinds
                    memory_prefixes = (
                        "scalar_bypass_",
                        "scalar_atomic_",
                        "scalar_ssbuf_",
                        "scalar_soc_sram_",
                        "scalar_dsb_",
                        "scalar_dcci_",
                    )
                    if level == 4:
                        binding_tasks = {
                            r["task_id"]
                            for stream in streams
                            for r in stream["records"]
                            if r["kind"] == "scalar_percounter_load_calendar_binding"
                        }
                        assert binding_tasks and binding_tasks <= {row[1] for row in rows}
                        assert {
                            "scalar_percounter_calendar_execute_lane",
                            "scalar_soc_sram_add_issue",
                            "scalar_ssbuf_store",
                        } <= kinds
                        adds = [
                            m
                            for s in streams
                            for m in s["metrics"]
                            if "operand" in m and s["records"][m["record_index"]]["kind"] == "scalar_soc_sram_add_issue"
                        ]
                        assert adds and all(
                            m["address"] and m["memory_space"] == "SoC SRAM" and m["operand"] == 1 for m in adds
                        )
                    else:
                        assert not any(kind.startswith(memory_prefixes) for kind in kinds)
                else:
                    assert not raw.get("scheduler_records", {}).get("streams")
                if level >= 2:
                    data = read_perf_data(paths[0])
                    profiles = data.get("scalar_profiles", [])
                    assert bool(profiles) == (level >= 3)
                    assert all(p["complete"] for p in profiles)
                    if profiles:
                        assert sum(p["kernel_cycles"] for p in profiles) == sum(r[4] - r[3] for r in rows)
                    assert all(sum(p["exclusive_cycles"].values()) == p["window_cycles"] for p in profiles)
                    assert all((p["function_min_cycles"] == 0) == (level == 4) for p in profiles)
                    trace = output / "swimlane.json"
                    generate_chrome_trace_json(
                        data["tasks"],
                        str(trace),
                        runtime_name=HBG_RUNTIME,
                        scheduler_model=CALENDAR_MODEL,
                        scheduler_phases=data.get("scheduler_records"),
                        scheduler_streams=data.get("scheduler_streams"),
                        scalar_profiles=profiles,
                        aicpu_lifecycle_records=data.get("aicpu_lifecycle_records"),
                        scheduler_task_producer=data["scheduler_task_producer"],
                        chip_swimlane_level=level,
                        calendar_task_events=data["calendar_task_events"],
                    )
                    events = json.loads(trace.read_text())["traceEvents"]
                    assert any(e.get("pid") == 2 and e.get("name") == "trace_finish" for e in events) == (level >= 3)
                    if level == 2:
                        starts = [e for e in events if e["ph"] == "X" and e["cat"] == "calendar_task_timing"]
                        assert all(
                            "Kernel execution" not in e["name"] and e["args"].get("kind") != "output_fence"
                            for e in starts
                        )
                        workers = [
                            e for e in events if e["pid"] == 4 and e["ph"] == "X" and "kernel-duration-us" in e["args"]
                        ]
                        assert len(workers) == blocks * TASKS
                        assert all(e["name"].startswith(display(e["args"]["taskId"]) + "-") for e in workers)
                        tracks = {
                            e["tid"]: e["args"]["name"]
                            for e in events
                            if e["pid"] == 4 and e["ph"] == "M" and e["name"] == "thread_name"
                        }
                        actual = sorted(
                            (tracks[e["tid"]], e["args"]["taskId"], e["ts"], e["ts"] + e["dur"]) for e in workers
                        )
                        expected = sorted(
                            (f"Cluster {r['cluster_index']:02d} · C", r["task_id"], r["kernel_start_us"], r["time_us"])
                            for r in data["calendar_task_events"]["records"]
                            if r["kind"] == "kernel_end"
                        )
                        assert len(actual) == len(expected) == blocks * TASKS
                        for bar, kernel in zip(actual, expected, strict=True):
                            assert bar[:2] == kernel[:2]
                            assert bar[2:] == pytest.approx(kernel[2:], rel=0, abs=1e-8)
                    milestones = Counter(e["args"]["kind"] for e in events if e.get("pid") == 3 and e.get("ph") == "i")
                    assert milestones["kernel_end"] == blocks * TASKS
                    if level >= 3:
                        assert milestones["row_begin"] == milestones["local_retired"] == blocks * TASKS
                assert bool(raw.get("host_orchestrator_phases")) == (level == 4)
        finally:
            memory.free(buffer)
    finally:
        worker.close()
