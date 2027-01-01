# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE local SRAM liveness and the preflight boundary for independent copy kernels."""

import json
from enum import IntEnum
from functools import cache
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, RunPreparationRefused, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


class Case(IntEnum):
    ORDERED = 0
    PARALLEL = 1
    GAP = 2
    OVERLAP = 3
    FORWARD = 7
    UNBOUND = 10
    CYCLE = 12
    BAD_KERNEL = 13
    BAD_POOL = 14
    READ_ONLY_DESTINATION = 15
    UNWRITTEN_OUTPUT = 16
    BLOCK_HAZARD = 17
    DISJOINT_BLOCKS = 18
    OUTSIDE_BOUNDARY = 19
    PARTIAL_OUTPUT_READ = 20
    HIDDEN_READER = 21
    EARLY_PRODUCER = 22
    GM_UNWRITTEN = 23
    GM_PARTIAL = 24
    GM_READ_ONLY = 25
    GM_FORWARD = 26
    GM_GRANTED = 27
    THROUGH_PEER = 28
    INDEPENDENT_PEER = 29
    MANUAL_WRITE = 30
    MANUAL_FORWARD = 33
    MANUAL_PARTIAL = 34
    MANUAL_UNORDERED = 35


def _program(st_platform, capacity=2048, peer_pool=2048, *, workspace=False):
    return build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.OUT, D.INOUT, D.SCALAR] if workspace else [D.IN, D.OUT, D.SCALAR],
        [("../../kernels/copy.cpp", [D.IN, D.OUT])],
        pools=((36, peer_pool),) if workspace else ((0, capacity), (36, peer_pool)),
    )


def test_pool_boundary(st_platform, st_device_ids, tmp_path):
    # Same DSO and native signature. The third tensor is either a business
    # workspace or the first private pool. Only the deployment knows which.
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        valid = worker.register(_program(st_platform, 2048, 4))
        invalid = worker.register(_program(st_platform, 2048, 4, workspace=True))
        memory = worker.device_memory()
        src, dst = memory.alloc_local([0, 36], shape=(2048,), dtype=DataType.UINT8)
        (workspace,) = memory.alloc_local([0], shape=(2048,), dtype=DataType.UINT8)
        data = bytearray(i % 251 for i in range(2048))
        guard = bytearray([0xA5]) * 2048
        worker.copy_to(src, data)
        worker.copy_to(dst, guard)
        worker.copy_to(workspace, guard)

        def arguments(include_workspace):
            args = TaskArgs()
            args.add_tensor(src.tensor((2048,), DataType.UINT8), TensorArgType.INPUT)
            args.add_tensor(dst.tensor((2048,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
            if include_workspace:
                args.add_tensor(workspace.tensor((2048,), DataType.UINT8), TensorArgType.INOUT)
            args.add_scalar(int(Case.FORWARD))
            return args

        actual = bytearray(2048)
        for diagnostics in (False, True):
            config = CallConfig()
            if diagnostics:
                config.output_prefix = str(tmp_path)
            with pytest.raises(RunPreparationRefused):
                worker.submit(invalid, arguments(True), config).wait(timeout=60)
            for block in (workspace, dst):
                worker.copy_from(actual, block)
                assert actual == guard
            assert not (tmp_path / "wse_events.jsonl").exists()
        worker.submit(valid, arguments(False)).wait(timeout=60)
        worker.copy_from(actual, dst)
        assert actual == data
        worker.copy_from(actual, workspace)
        assert actual == guard
        memory.free_local([src, dst, workspace])


def test_managed_gm_boundary(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(_program(st_platform))
        memory = worker.device_memory()
        gm = memory.get_base_addr(memory="global")
        src, dst = gm, gm + 4096
        data = bytearray((i + 7) % 251 for i in range(4096))
        guard = bytearray([0xAB]) * 4096
        worker.copy_to(src, data)
        worker.copy_to(gm + 8192, data[2048:])
        for case in (
            Case.GM_UNWRITTEN,
            Case.GM_PARTIAL,
            Case.GM_READ_ONLY,
            Case.MANUAL_WRITE,
            Case.GM_FORWARD,
            Case.GM_GRANTED,
            Case.MANUAL_PARTIAL,
            Case.MANUAL_UNORDERED,
            Case.MANUAL_FORWARD,
        ):
            worker.copy_to(dst, guard)
            args = TaskArgs()
            args.add_tensor(src.tensor((4096,), DataType.UINT8), TensorArgType.INPUT)
            args.add_tensor(dst.tensor((4096,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(int(case))
            if case in (Case.GM_FORWARD, Case.GM_GRANTED, Case.MANUAL_FORWARD):
                worker.submit(handle, args).wait(timeout=60)
                expected = data[2048:] + guard[2048:] if case == Case.GM_GRANTED else data[:2048] * 2
            else:
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args).wait(timeout=60)
                expected = guard
            actual = bytearray(4096)
            worker.copy_from(actual, dst)
            assert actual == expected, case
            worker.copy_from(actual, src)
            assert actual == data, case


def test_hbg_storage_and_communication(st_platform, st_device_ids, tmp_path):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()

        src, dst = memory.alloc_local((0, 36), shape=(4096,), dtype=DataType.UINT8)
        source = bytearray((i * 73 + 11) % 251 for i in range(4096))
        guard = bytearray([0xAB]) * 4096
        worker.copy_to(src, source)

        @cache
        def register(capacity):
            return worker.register(_program(st_platform, capacity, 128))

        def execute(case, *, capacity=2048, reject=False):
            handle = register(capacity)
            worker.copy_to(dst, guard)
            args = TaskArgs()
            args.add_tensor(src.tensor((4096,), DataType.UINT8), TensorArgType.INPUT)
            extent = 2048 if case == Case.OUTSIDE_BOUNDARY else 4096
            args.add_tensor(dst.tensor((extent,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(int(case))
            out = tmp_path / f"{case.name}_{capacity}"
            out.mkdir()
            config = CallConfig()
            config.output_prefix = str(out)
            if reject:
                with pytest.raises(RunPreparationRefused):
                    worker.submit(handle, args, config).wait(timeout=60)
                assert not (out / "wse_events.jsonl").exists()
            else:
                worker.submit(handle, args, config).wait(timeout=60)
            result = bytearray(4096)
            worker.copy_from(result, dst)
            if reject:
                assert result == guard
                return None
            calendar = json.loads((out / "calendar.json").read_text())
            layout = json.loads((out / "wse_sram.json").read_text())
            pools = {p["core"]: p for p in layout["hbg_pools"]}
            assert (pools[0]["bytes"], pools[36]["bytes"]) == (capacity, 128)
            for root in layout["intermediates"]:
                assert root["address"] == pools[root["core"]]["base"] + root["offset"]
            assert all(pool["counter_bytes"] == 0 for pool in pools.values())
            return result, calendar, layout["intermediates"]

        for invalid in (
            Case.GAP,
            Case.OVERLAP,
            Case.UNBOUND,
            Case.CYCLE,
            Case.BAD_KERNEL,
            Case.BAD_POOL,
            Case.READ_ONLY_DESTINATION,
            Case.MANUAL_WRITE,
            Case.OUTSIDE_BOUNDARY,
            Case.PARTIAL_OUTPUT_READ,
            Case.HIDDEN_READER,
            Case.EARLY_PRODUCER,
            Case.BLOCK_HAZARD,
        ):
            execute(invalid, reject=True)

        execute(Case.UNWRITTEN_OUTPUT, capacity=2052, reject=True)
        execute(Case.PARALLEL, capacity=2044, reject=True)
        result, calendar, roots = execute(Case.PARALLEL)
        assert result == source
        assert calendar["waits"] == [[], [0], [], [2]]
        assert [row["task"] for row in calendar["cores"][0]] == [0, 1, 2, 3]
        assert roots[0]["address"] == roots[1]["address"] and roots[0]["peak"] == 2048
        check_transitive_reuse(execute, source)

        result, calendar, roots = execute(Case.ORDERED)
        assert result == source
        assert calendar["waits"] == [[], [0], [1], [2]]
        assert len(roots) == 2
        assert len({r["storage_id"] for r in roots}) == 2
        assert len({r["address"] for r in roots}) == 1
        assert {(r["core"], r["reserved"], r["peak"]) for r in roots} == {(0, 2048, 2048)}
        assert {(r["first_task"], r["last_task"]) for r in roots} == {(0, 1), (2, 3)}
        before, after = sorted(roots, key=lambda r: r["first_task"])
        assert before["reused_from"] == []
        assert after["reused_from"] == [before["storage_id"]]
        old = roots[0]["address"]
        blocker = memory.alloc_local([0], shape=(1024,), dtype=DataType.UINT8)
        assert blocker[0].base == old
        result, calendar, roots = execute(Case.PARALLEL, capacity=4096)
        assert all(root["address"] >= old + 1024 for root in roots)
        memory.free_local(blocker)
        assert result == source
        assert calendar["waits"] == [[], [0], [], [2]]
        assert len(roots) == 2
        first, second = sorted(roots, key=lambda item: item["address"])
        assert first["address"] + first["reserved"] <= second["address"]
        assert first["peak"] == second["peak"] == 4096
        assert first["reused_from"] == second["reused_from"] == []

        result, calendar, roots = execute(Case.DISJOINT_BLOCKS)
        assert result == source[:1024] + guard[1024:]
        assert calendar["waits"] == [[], [0]]

        memory.free_local((src, dst))


def check_transitive_reuse(execute, source):
    # The peer reads the destination. The source is reusable when the
    # local copy kernel returns, even without waiting for the peer.
    result, calendar, roots = execute(Case.INDEPENDENT_PEER)
    assert result == source
    assert calendar["waits"] == [[], [0], [1], [], [3]]
    local = [r for r in roots if r["core"] == 0]
    assert len(local) == 2 and local[0]["address"] == local[1]["address"]
    result, calendar, roots = execute(Case.THROUGH_PEER)
    assert result == source
    assert calendar["waits"] == [[], [0], [1], [2], [3]]
    roots = [root for root in roots if root["core"] == 0]
    assert len(roots) == 2 and roots[0]["address"] == roots[1]["address"]
    assert sorted((r["first_task"], r["last_task"]) for r in roots) == [(0, 1), (3, 4)]


def test_overlapping_external_grants_keep_writer(tmp_path, st_platform, st_device_ids):
    """One alias crosses an allocation subview boundary. The adjacent view is independent."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "aliases.cpp",
        [D.IN, D.IN, D.IN, D.INOUT, D.OUT],
        [("../../kernels/copy.cpp", [D.IN, D.OUT])],
        pools=((36, 4096),),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        src, work = memory.alloc_local([0, 36], shape=(4096,), dtype=DataType.UINT8)
        (dst,) = memory.alloc_local([36], shape=(11264,), dtype=DataType.UINT8)
        data = bytearray(i % 251 for i in range(2048))
        original = bytearray((i * 11 + 7) % 253 for i in range(4096))
        worker.copy_to(src, data)
        worker.copy_to(work, original)
        args = TaskArgs()
        args.add_tensor(src.tensor((2048,), DataType.UINT8), TensorArgType.INPUT)
        for offset, size in ((1024, 2048), (3072, 1024)):
            args.add_tensor((work + offset).tensor((size,), DataType.UINT8), TensorArgType.INPUT)
        args.add_tensor(work.tensor((2048,), DataType.UINT8), TensorArgType.INOUT)
        args.add_tensor(dst.tensor((11264,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
        cfg = CallConfig()
        cfg.output_prefix = str(tmp_path)
        worker.submit(worker.register(program), args, cfg).wait(timeout=60)
        actual = bytearray(11264)
        worker.copy_from(actual, dst)
        assert actual[:3072] == data[1024:] + original[2048:]
        assert actual[3072:5120] == data
        assert actual[5120:7168] == data[:512] + data[:1024] + data[1536:]
        assert actual[7168:9216] == data[1024:1536] + data[:512] + data[1536:] + data[:512]
        assert actual[9216:] == original[1024:3072]
        waits = json.loads((tmp_path / "calendar.json").read_text())["waits"]
        assert [sorted(row) for row in waits] == [
            [],
            [0],
            [1],
            [],
            [1],
            [2, 4],
            [1, 5],
            [4, 6],
            [6],
            [2, 4, 6],
            [5, 7, 8, 9],
        ]
        memory.free_local([src, work, dst])
