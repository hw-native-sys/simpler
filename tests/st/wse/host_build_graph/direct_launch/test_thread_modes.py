# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run a single-thread vector operator alone and in a mixed-mode Graph."""

import json
import os
import uuid
from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.tools.wse.group_trace import append_barrier_events
from tests.st.wse.host_build_graph.fixed_sram_layout import copy_from, copy_to, layout_view, release_view
from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, convert_swimlane

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]
KERNELS = Path(__file__).parent / "kernels"
AFFINE = ("single_thread_affine.cpp", [D.INOUT, D.SCALAR])


def run_with_capture(worker, handle, args, config):
    with pytest.MonkeyPatch.context() as env:
        if config.enable_chip_swimlane:
            env.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
            if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
                env.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
                env.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
        worker.run(handle, args, config)


def check_kernel_tracks(path, executor_cores):
    trace = convert_swimlane(path)
    metadata = trace["metadata"]
    assert metadata["wse_swimlane_version"] == 3 and metadata["chip_swimlane_level"] == 2
    append_barrier_events(trace, path, {"capture_id": metadata["memory_capture_id"]})
    events = trace["traceEvents"]
    lanes = {e["tid"]: e["args"]["name"] for e in events if e["pid"] == 1 and e["name"] == "thread_name"}
    assert sorted(name for name in lanes.values() if name.endswith("/ Executor")) == [
        f"Core {core} / Executor" for core in executor_cores
    ]
    slices = [e for e in events if e.get("cat") == "wse.kernel"]
    evidence = metadata["barrier_evidence"]
    assert evidence["status"] == "complete", evidence["diagnostics"]
    assert evidence["dispatches"] == 1
    assert evidence["kernel_intervals"] == sum(e["args"]["pe_id"] is not None for e in slices)
    for event in slices:
        core, pe = event["args"]["core_id"], event["args"]["pe_id"]
        assert lanes[event["tid"]] == (f"Core {core} / Executor" if pe is None else f"Core {core} / PE {pe}")
    return slices


def test_single_thread_affine(tmp_path, st_platform, st_device_ids):
    program = build_callable(st_platform, KERNELS, "single_thread_affine_orch.cpp", [D.INOUT, D.SCALAR], [AFFINE])
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        values = array("I", range(257))
        bias = 7
        view = layout_view(worker, len(values) * values.itemsize, memory="global")
        try:
            copy_to(worker, view, values)
            args = TaskArgs()
            args.add_tensor(view.tensor(shapes=(len(values),), dtype=DataType.UINT32), TensorArgType.INOUT)
            args.add_scalar(bias)
            run_with_capture(worker, worker.register(program), args, capture_config(tmp_path))
            copy_from(worker, values, view)
            assert list(values) == [2 * i + bias for i in range(len(values))]
        finally:
            release_view(worker, view)

    records = json.loads((tmp_path / "chip_swimlane_records.json").read_text())["pe_records"]
    assert not any(r["kind"] in {"KERNEL_BEGIN", "KERNEL_END", "WORKER_RETURN"} for r in records)
    for kind in ("CORE_KERNEL_BEGIN", "CORE_KERNEL_END"):
        calls = [r for r in records if r["kind"] == kind]
        assert sorted((r["block_idx"], r["core_id"]) for r in calls) == [(0, 2), (1, 6), (2, 2)]
        assert all(r["mode"] == "SINGLE_THREAD" and r["pe_id"] is None and r["participants"] == 1 for r in calls)
    (done,) = [r["seq"] for r in records if r["kind"] == "TASK_DONE"]
    assert max(r["seq"] for r in records if r["kind"] == "CORE_KERNEL_END") < done
    assert len(check_kernel_tracks(tmp_path, [2, 6])) == 3


def check_trace(path):
    calendar = json.loads((path / "calendar.json").read_text())
    rows = calendar["cores"][2]
    assert len(rows) == 8 and "pes" not in calendar
    capture = json.loads((path / "chip_swimlane_records.json").read_text())
    records = capture["pe_records"]
    raw = [json.loads(line) for line in (path / "wse_events.jsonl").read_text().splitlines()[1:]]
    timing = capture["core_timing"][2]
    assert timing["core_id"] == 2 and timing["worker_rounds"] == 4
    assert 0 <= timing["wake_ns"] <= timing["worker_wait_ns"] <= timing["wall_ns"]
    assert all(t["worker_rounds"] == 0 for t in capture["core_timing"] if t["core_id"] != 2)
    calls = [r for r in records if r["kind"] in {"KERNEL_BEGIN", "CORE_KERNEL_BEGIN"}]
    assert len(calls) == 16
    previous = -1
    for generation, row in enumerate(rows, 1):
        task = row["task"]
        events = [r for r in records if r["task_id"] == task]
        starts = [r for r in calls if r["task_id"] == task]
        assert min(r["seq"] for r in starts) > previous
        (retired,) = [r["seq"] for r in events if r["kind"] == "ROW_RETIRED"]
        (done,) = [r["seq"] for r in events if r["kind"] == "TASK_DONE"]
        (begin,) = [event for event in raw if event["task"] == task and event["kind"] == 4]
        (published,) = [event for event in raw if event["seq"] == done]
        assert published["source"] == "core" and published["pe"] is None
        for event in (begin, published):
            assert event["generation"] == generation
            assert event["tick"] == row["tick"] and event["mode"] == row["mode"]
            assert event["participants"] == len(starts)
        if row["mode"] == "SINGLE_THREAD":
            assert begin["source"] == "core" and begin["pe"] is None
            assert not row["thread_pes"]
            assert [(r["kind"], r["pe_id"]) for r in starts] == [("CORE_KERNEL_BEGIN", None)]
            (end,) = [r["seq"] for r in events if r["kind"] == "CORE_KERNEL_END"]
            assert starts[0]["seq"] < end < done
        else:
            assert row["mode"] == "MULTI_THREAD"
            pes = row["thread_pes"]
            assert begin["source"] == "pe" and pes[begin["rank"]] == begin["pe"]
            assert pes in ([0, 1, 2, 3], [3, 1])
            assert sorted((r["rank"], r["pe_id"]) for r in starts) == list(enumerate(pes))
            returns = [r for r in events if r["kind"] == "WORKER_RETURN"]
            assert sorted(r["pe_id"] for r in returns) == sorted(pes)
            assert max(r["seq"] for r in returns) < done
        assert done < retired
        previous = retired
    slices = check_kernel_tracks(path, [2])
    assert len(slices) == 16 and sum(s["args"]["pe_id"] is None for s in slices) == 4


def test_mixed_calls_and_graph_instances(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        KERNELS,
        "mixed_orch.cpp",
        [D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR],
        [("mixed_pe.cpp", [D.INOUT, D.SCALAR]), AFFINE],
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program)
        for iteration, variant in enumerate((2, 3, 4, 5, 6, 0, 1, 1)):
            views = [layout_view(worker, 16, core=2) for _ in range(2)]
            args = TaskArgs()
            for view in views:
                copy_to(worker, view, array("I", range(4)))
                args.add_tensor(view.tensor(shapes=(4,), dtype=DataType.UINT32), TensorArgType.INOUT)
            scalars = (iteration, 2 * iteration)
            for scalar in (*scalars, variant):
                args.add_scalar(scalar)
            config = CallConfig()
            path = tmp_path / str(iteration)
            config.output_prefix = str(path)
            config.enable_chip_swimlane = 0 if iteration == 7 else 2
            try:
                if variant > 1:
                    with pytest.raises(RuntimeError):
                        worker.run(handle, args, config)
                    assert not (path / "wse_events.jsonl").exists()
                    continue
                run_with_capture(worker, handle, args, config)
                for index, view in enumerate(views):
                    scale, bias = scalars[index], scalars[1 - index]
                    expected = list(range(4))
                    for pes in ((0, 1, 2, 3), (3, 1)):
                        for pe in pes:
                            expected[pe] += (pe + 1) * scale
                        expected = [2 * value + bias for value in expected]
                    values = array("I", [0] * 4)
                    copy_from(worker, values, view)
                    assert list(values) == expected
                if config.enable_chip_swimlane:
                    check_trace(path)
            finally:
                for view in views:
                    release_view(worker, view)
