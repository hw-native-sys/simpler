# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Calendar dispatch of one SS kernel with single-Block and SPMD launches in a WSE Graph."""

import json
from functools import lru_cache
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.wse.host_build_graph.fixed_sram_layout import copy_from, copy_to, layout_view, release_view
from tests.st.wse.host_build_graph.scene_helpers import DEFAULT_PES_PER_CORE, build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]

PE_READY, GO, BLOCK_BEGIN, BLOCK_END, TASK_DONE = 2, 3, 4, 5, 6
QUIESCENT, CORE_RETIRED, RUN_DONE, STOP = 7, 8, 9, 10
CORE_READY = 32


@lru_cache
def build_graph(platform, *, independent=False):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "calendar_graph.cpp",
        [D.IN, D.IN, D.OUT, D.OUT, D.OUT] * (1 if independent else 2) + [D.IN],
        [("fused.cpp", [D.IN, D.IN, D.OUT, D.IN])],
    )


def run_graph(worker, handle, path, instances, *, graph_variant=None, first_core=0):
    args = TaskArgs()
    views = []
    outputs = []
    try:
        for inputs, golden in instances:
            tensors = inputs + [torch.full_like(value, -999.0) for value in golden]
            for index, tensor in enumerate(tensors):
                # Shared inputs and intermediate matrices are consumed on several Cores.
                view = layout_view(
                    worker,
                    tensor.nbytes,
                    core=first_core + len(views),
                    memory="local" if index == len(tensors) - 1 else "global",
                )
                views.append(view)
                copy_to(worker, view, tensor)
                args.add_tensor(
                    view.tensor(shapes=tuple(tensor.shape), dtype=DataType.FLOAT32),
                    TensorArgType.INPUT if index < len(inputs) else TensorArgType.OUTPUT_EXISTING,
                )
                if index >= len(inputs):
                    outputs.append((tensor, view, golden[index - len(inputs)]))
        if graph_variant is not None:
            args.add_scalar(graph_variant)
        config = CallConfig()
        config.output_prefix = str(path)
        config.enable_dep_gen = True
        worker.run(handle, args, config)
        for tensor, view, expected in outputs:
            copy_from(worker, tensor, view)
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    finally:
        for view in views:
            release_view(worker, view)
    header, *events = [json.loads(line) for line in (path / "wse_events.jsonl").read_text().splitlines()]
    return header, events


def assert_pe_lifecycle(header, events):
    ready = [e for e in events if e["kind"] == PE_READY]
    executors = [e for e in events if e["kind"] == CORE_READY]
    assert sorted(e["core"] for e in executors if e["pe"] is None) == list(range(header["core_count"]))
    quiet = [e for e in events if e["kind"] == QUIESCENT]
    lanes = [(core, pe) for core in range(header["core_count"]) for pe in range(DEFAULT_PES_PER_CORE)]
    assert sorted((e["core"], e["pe"]) for e in ready) == lanes
    assert sorted((e["core"], e["pe"]) for e in quiet if e["pe"] is not None) == lanes
    assert sorted(e["core"] for e in quiet if e["pe"] is None) == list(range(header["core_count"]))
    (go,) = [e["seq"] for e in events if e["kind"] == GO]
    (stop,) = [e["seq"] for e in events if e["kind"] == STOP]
    (done,) = [e for e in events if e["kind"] == RUN_DONE]
    completed = [e["seq"] for e in events if e["kind"] == TASK_DONE]
    assert len(completed) == done["value"] == header["expected_tasks"]
    assert max(e["seq"] for e in ready + executors) < go < max(completed) < stop
    retired = [e for e in events if e["kind"] == CORE_RETIRED]
    assert sorted(e["core"] for e in retired) == list(range(header["core_count"]))
    retired_at = {e["core"]: e["seq"] for e in retired}
    assert all(stop < e["seq"] < retired_at[e["core"]] < done["seq"] for e in quiet)


def assert_calendar_matches_dispatch(path, header, events):
    calendar = json.loads((path / "calendar.json").read_text())
    assert calendar["pe_start_ns"] == header["pe_start_ns"]
    assert len(calendar["cores"]) == header["core_count"]
    assert_pe_lifecycle(header, events)
    executions = sorted((e for e in events if e["kind"] in (16, 17)), key=lambda e: e["seq"])
    assert "pes" not in calendar
    for core, queue in enumerate(calendar["cores"]):
        ticks = [row["tick"] for row in queue]
        assert all(before < after for before, after in zip(ticks, ticks[1:]))
        for pe in range(DEFAULT_PES_PER_CORE):
            rows = [row for row in queue if pe in row["thread_pes"]]
            actual = [(e["kind"], e["task"], e["block"]) for e in executions if (e["core"], e["pe"]) == (core, pe)]
            expected = [(kind, row["task"], row["block"]) for row in rows for kind in (16, 17)]
            assert actual == expected
    return calendar["waits"]


def assert_fan_out_and_join(events, first_task):
    # Compare events using IDs local to this invocation. Independent Graphs can interleave.
    events = [dict(e, task=e["task"] - first_task) for e in events if first_task <= e["task"] < first_task + 5]
    begins = {(e["task"], e["block"]): e for e in events if e["kind"] == BLOCK_BEGIN}
    ends = {(e["task"], e["block"]): e for e in events if e["kind"] == BLOCK_END}
    done = {e["task"]: e["seq"] for e in events if e["kind"] == TASK_DONE}
    expected_cores = {(1, 0): 7, (2, 0): 6, (2, 1): 2, (2, 2): 6, (2, 3): 1, (3, 0): 3}
    assert begins.keys() == ends.keys() == expected_cores.keys()
    for kind in (BLOCK_BEGIN, BLOCK_END):
        assert sum(e["kind"] == kind for e in events) == len(expected_cores)
    assert sum(e["kind"] == TASK_DONE for e in events) == len(done) == 5
    for (task, block), core in expected_cores.items():
        begin, end = begins[task, block], ends[task, block]
        assert begin["core"] == end["core"] == core
        assert done[task - 1] < begin["seq"] < end["seq"] < done[task]
    assert done[3] < done[4]


def test_native_graph_one_to_many_to_one(tmp_path, st_platform):
    worker = Worker(WorkerSpec(2, device_id=0), platform=st_platform, runtime="host_build_graph")
    weights = torch.tensor([[[1, 2], [1, -1]], [[2, -1], [0, 1]], [[1, 3], [-1, 2]], [[0, 1], [2, 3]]]).float()
    try:
        worker.init()
        handle = worker.register(build_graph(st_platform))
        starts_ns = []
        for repeat in range(2):
            instances = []
            for instance in range(2):
                x = torch.tensor([[2 + repeat + instance * 3, -3], [-1, 4 - repeat]]).float()
                seed = torch.relu(x @ weights[0])
                branches = torch.relu(seed @ weights)
                joined = torch.relu((branches @ weights).sum(dim=0))
                instances.append(([x, weights], [seed, branches, joined]))
            path = tmp_path / str(repeat)
            header, events = run_graph(worker, handle, path, instances, graph_variant=0, first_core=repeat)
            assert header["expected_tasks"] == 5 * len(instances)
            waits = assert_calendar_matches_dispatch(path, header, events)
            for first_task in (0, 5):
                assert_fan_out_and_join(events, first_task)
                assert first_task + 1 in waits[first_task + 2] and first_task + 2 in waits[first_task + 3]
            shells = json.loads((path / "deps.json").read_text())["tasks"]
            assert len(shells) == 2
            boundary_ids = [{arg["tensor_id"] for arg in shell["args"]} for shell in shells]
            assert len(boundary_ids[0]) == len(boundary_ids[1]) == 5 and boundary_ids[0].isdisjoint(boundary_ids[1])
            starts_ns.append(header["pe_start_ns"])
        assert 0 < starts_ns[0] <= starts_ns[1]
        worker.unregister(handle)
    finally:
        worker.close()


def test_ready_critical_path_precedes_independent_leaf(tmp_path, st_platform):
    worker = Worker(WorkerSpec(2, device_id=0), platform=st_platform, runtime="host_build_graph")
    try:
        worker.init()
        handle = worker.register(build_graph(st_platform, independent=True))
        x = torch.tensor([[3, -2], [1, 4]]).float()
        weight = torch.tensor([[[2, 1], [-1, 3]]]).float()
        first = torch.relu(x @ weight[0])
        golden = [first, first, torch.relu(first @ weight[0])]
        header, events = run_graph(worker, handle, tmp_path, [([x, weight], golden)], graph_variant=1)
        assert header["expected_tasks"] == 5
        starts = sorted((e for e in events if e["kind"] == BLOCK_BEGIN), key=lambda e: e["seq"])
        assert sorted((e["task"], e["block"], e["core"]) for e in starts) == [(1, 0, 0), (2, 0, 0), (3, 0, 0)]
        assert starts[0]["task"] == 2  # Task 1 is the leaf. Task 2 unlocks task 3 on the same Core.
        waits = assert_calendar_matches_dispatch(tmp_path, header, events)
        assert 2 in waits[3]
        worker.unregister(handle)
    finally:
        worker.close()


def test_native_graph_and_top_level_dependency_only_tasks(tmp_path, st_platform):
    worker = Worker(WorkerSpec(2, device_id=0), platform=st_platform, runtime="host_build_graph")
    try:
        worker.init()
        handle = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "kernels",
                "control_graph.cpp",
                [D.IN, D.IN, D.OUT],
                [("fused.cpp", [D.IN, D.IN, D.OUT, D.IN])],
            )
        )
        x = torch.tensor([[1, -3], [2, 1]]).float()
        weight = torch.tensor([[2, 1], [-1, 2]]).float()
        header, events = run_graph(worker, handle, tmp_path, [([x, weight], [torch.relu(x @ weight)])])
        # The Graph chain runs on Core 7. The disconnected dummy pair has no execution placement.
        assert header["expected_tasks"] == 7
        waits = assert_calendar_matches_dispatch(tmp_path, header, events)
        assert waits == [[], [0], [1], [2], [3], [], [5]]
        starts = [(e["task"], e["block"], e["core"]) for e in events if e["kind"] == BLOCK_BEGIN]
        assert starts == [(1, 0, 7)]
        done = sorted((e for e in events if e["kind"] == TASK_DONE), key=lambda e: e["seq"])
        assert [e["task"] for e in done if e["core"] == 7] == [0, 1, 2, 3, 4]
        host = [e for e in done if e["core"] is None and e["pe"] is None and e["source"] == "host_prepare"]
        assert [e["task"] for e in host] == [5, 6] and len(done) == 7
        sram = json.loads((tmp_path / "wse_sram.json").read_text())
        assert {s["owner"] for s in sram["sections"] if s["name"] == "local_task"} == {7}
        worker.unregister(handle)
    finally:
        worker.close()


def test_core_calendar_matches_kernel_identity_and_waits(tmp_path, st_platform, st_device_ids):
    kernel = build_callable(
        st_platform, Path(__file__).parent / "kernels", "core_calendar.cpp", [D.OUT] * 4, [("pe_identity.cpp", [D.OUT])]
    )
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    worker.init()
    try:
        memory = worker.device_memory()
        handle = worker.register(kernel)
        args = TaskArgs()
        # Separate SRAM windows ensure only the two explicit dependencies are present.
        outputs = [torch.full((4, 4), -1, dtype=torch.int64) for _ in range(4)]
        for owner, output in enumerate(outputs):
            address = memory.get_base_addr(coreid=owner)
            worker.copy_to(address, output)
            args.add_tensor(address.tensor(shapes=(4, 4), dtype=DataType.INT64), TensorArgType.OUTPUT_EXISTING)
        config = CallConfig()
        config.output_prefix = str(tmp_path)
        worker.run(handle, args, config)
        for owner, output in enumerate(outputs):
            worker.copy_from(output, memory.get_base_addr(coreid=owner))
    finally:
        worker.close()

    unused = [-1, -1]
    assert [output[:, :2].tolist() for output in outputs] == [
        [[0, 0], unused, unused, unused],
        [[1, 0], unused, unused, unused],
        [unused, unused, [2, 2], [2, 3]],
        [unused, unused, unused, [2, 3]],
    ]
    memory = json.loads((tmp_path / "wse_sram.json").read_text())
    observed = {}
    for output in outputs:
        for core, pe, context, sync_base in output.tolist():
            if pe < 0:
                continue
            cfg = memory["cores"][core]
            assert cfg["runtime_base"] <= context < cfg["base"] + cfg["capacity"]
            assert observed.setdefault(core, context) == context
            assert sync_base == memory["sync_memory"]["base"]
    assert len(set(observed.values())) == len(observed) == 3
    calendar = json.loads((tmp_path / "calendar.json").read_text())
    assert calendar["waits"] == [[], [], [0], [1]]
    ticks = {row["task"]: row["tick"] for queue in calendar["cores"] for row in queue}
    planned = []
    for core, queue in enumerate(calendar["cores"]):
        assert all(a["tick"] < b["tick"] for a, b in zip(queue, queue[1:]))
        for row in queue:
            assert row["mode"] == "MULTI_THREAD" and row["sync_start"] is False
            assert [w["task_id"] for w in row["sync_waits"]] == row["waits"]
            assert all(ticks[producer] < row["tick"] for producer in row["waits"])
            for pe in row["thread_pes"]:
                planned.append((row["task"], row["block"], core, pe, row["waits"]))
    assert sorted(planned) == [
        (0, 0, 0, 0, []),
        (1, 0, 1, 0, []),
        (2, 0, 2, 2, [0]),
        (2, 0, 2, 3, [0]),
        (3, 0, 2, 3, [1]),
    ]
    header, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    assert calendar["pe_start_ns"] == header["pe_start_ns"]
    completed = {e["task"]: e["seq"] for e in events if e["kind"] == TASK_DONE}
    starts = [e for e in events if e["kind"] == 16]
    actual = [(e["task"], e["block"], e["core"], e["pe"]) for e in starts]
    assert sorted(actual) == sorted(row[:4] for row in planned)
    for event in starts:
        assert all(completed[parent] < event["seq"] for parent in calendar["waits"][event["task"]])


def test_120_blocks_on_one_120_core_device(tmp_path, st_platform, st_device_ids):
    # Logical block indices differ from physical Core IDs; all 120 Cores are used.
    cores = [*range(90, 120), *range(90)]
    kernel = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "pe_subset.cpp",
        [D.OUT] * len(cores) + [D.SCALAR] * len(cores),
        [("pe_identity.cpp", [D.OUT])],
    )
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    try:
        worker.init()
        memory = worker.device_memory()
        with pytest.raises((ValueError, IndexError)):
            memory.get_base_addr(coreid=120)
        args = TaskArgs()
        output = torch.full((4, 4), -1, dtype=torch.int64)
        for core in cores:
            window = memory.get_base_addr(coreid=core)
            worker.copy_to(window, output)
            args.add_tensor(window.tensor(shapes=(4, 4), dtype=DataType.INT64), TensorArgType.OUTPUT_EXISTING)
        for core in cores:
            args.add_scalar(core)
        config = CallConfig()
        config.output_prefix = str(tmp_path)
        worker.run(worker.register(kernel), args, config)
        for core in cores:
            worker.copy_from(output, memory.get_base_addr(coreid=core))
            assert output[:, :2].tolist() == [[core, pe] for pe in range(4)]
    finally:
        worker.close()

    header, *events = map(json.loads, (tmp_path / "wse_events.jsonl").read_text().splitlines())
    assert header["core_count"] == 120
    assert_calendar_matches_dispatch(tmp_path, header, events)
    calendar = json.loads((tmp_path / "calendar.json").read_text())
    expected = [[] for _ in range(120)]
    for block, core in enumerate(cores):
        expected[core].append(block)
    assert [[row["block"] for row in queue] for queue in calendar["cores"]] == expected
    assert all(row["thread_pes"] == [0, 1, 2, 3] for queue in calendar["cores"] for row in queue)
