# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""WSE local SRAM liveness and the preflight boundary for independent communication rows."""

import json
from enum import IntEnum
from functools import cache
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, RunPreparationRefused, TaskArgs, TensorArgType
from simpler.wse._arena import build_hbg_callable

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


class Case(IntEnum):
    ORDERED = 0
    PARALLEL = 1
    GAP = 2
    OVERLAP = 3
    COUNTER_OVERFLOW = 4
    BAD_STRIDE = 5
    PITCHED = 6
    ALIAS = 7
    ROUNDS = 8
    STALE_ROUND = 9
    UNBOUND = 10
    OVERRUN = 11
    CYCLE = 12
    BAD_METHOD = 13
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
    INTERLEAVED = 31
    INTERSECTING = 32
    MANUAL_FORWARD = 33
    MANUAL_PARTIAL = 34
    MANUAL_UNORDERED = 35


def _program(st_platform, capacity=2048, counter_pool=2048):
    return build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.OUT, D.SCALAR],
        [("../../kernels/copy.cpp", [D.IN, D.OUT])],
        pools=((0, capacity), (36, counter_pool)),
    )


def test_pool_boundary(st_platform, st_device_ids, tmp_path):
    # Same DSO and native signature. The third tensor is either a business
    # workspace or the first private pool. Only the deployment knows which.
    source = Path(__file__).parent / "kernels" / "orchestration.cpp"
    binary = KernelCompiler(st_platform).compile_orchestration("host_build_graph", str(source))

    def build(signature, pools):
        return build_hbg_callable(
            signature=signature,
            pools=pools,
            func_name="aicpu_orchestration_entry",
            binary=binary,
            children=[],
        )

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        valid = worker.register(build([D.IN, D.OUT, D.SCALAR], ((0, 2048), (36, 4))))
        invalid = worker.register(build([D.IN, D.OUT, D.INOUT, D.SCALAR], ((36, 4),)))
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
            args.add_scalar(int(Case.ALIAS))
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

        @cache
        def register(capacity, counter_pool):
            return worker.register(_program(st_platform, capacity, counter_pool))

        src, dst = memory.alloc_local((0, 36), shape=(4096,), dtype=DataType.UINT8)
        source = bytearray((i * 73 + 11) % 251 for i in range(4096))
        guard = bytearray([0xAB]) * 4096
        worker.copy_to(src, source)

        def execute(case, *, capacity=2048, counter_pool=128, reject=False):
            handle = register(capacity, counter_pool)
            worker.copy_to(dst, guard)
            args = TaskArgs()
            args.add_tensor(src.tensor((4096,), DataType.UINT8), TensorArgType.INPUT)
            extent = 2048 if case == Case.OUTSIDE_BOUNDARY else 4096
            args.add_tensor(dst.tensor((extent,), DataType.UINT8), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(int(case))
            out = tmp_path / f"{case.name}_{capacity}_{counter_pool}"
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
            assert (pools[0]["bytes"], pools[36]["bytes"]) == (capacity, counter_pool)
            for root in layout["intermediates"]:
                assert root["address"] == pools[root["core"]]["base"] + root["offset"]
            counters = {}
            for transfer in calendar["transfers"]:
                if transfer["kind"] != "write_with_notify":
                    assert transfer["counter"] == 0
                    continue
                counter = transfer["counter"]
                assert counter
                counters[counter] = counters.get(counter, 0) + transfer["rows"] * transfer["row_bytes"]
                assert counters[counter] == transfer["target"]
            for counter, target in counters.items():
                transfer = next(t for t in calendar["transfers"] if t["counter"] == counter)
                pool = pools[transfer["dst_core"]]
                offset = counter - (pool["base"] + pool["bytes"] - pool["counter_bytes"])
                assert 0 <= offset < pool["counter_bytes"] and offset % 4 == 0
                assert pool["counter_values"][offset // 4] == target
            return result, calendar, layout["intermediates"]

        for invalid in (
            Case.GAP,
            Case.OVERLAP,
            Case.COUNTER_OVERFLOW,
            Case.BAD_STRIDE,
            Case.PARALLEL,
            Case.UNBOUND,
            Case.OVERRUN,
            Case.CYCLE,
            Case.BAD_METHOD,
            Case.BAD_POOL,
            Case.READ_ONLY_DESTINATION,
            Case.MANUAL_WRITE,
            Case.INTERSECTING,
            Case.OUTSIDE_BOUNDARY,
            Case.PARTIAL_OUTPUT_READ,
            Case.HIDDEN_READER,
            Case.EARLY_PRODUCER,
            Case.BLOCK_HAZARD,
        ):
            execute(invalid, reject=True)

        execute(Case.UNWRITTEN_OUTPUT, capacity=2052, reject=True)
        execute(Case.STALE_ROUND, capacity=2052, reject=True)
        # Core 0 also receives the reverse copy. The extra four bytes hold its counter.
        execute(Case.ROUNDS, reject=True)
        # Two independent pushes require two live counters, even when both source slots fit.
        execute(Case.PARALLEL, capacity=4096, counter_pool=4, reject=True)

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

        result, calendar, roots = execute(Case.ALIAS)
        assert result == source[:2048] + guard[2048:]
        assert len(roots) == 1
        local, alias, remote = calendar["transfers"]
        assert [row["kind"] for row in (local, alias, remote)] == ["local_copy", "alias", "write_with_notify"]
        assert local["dst"] == alias["src"] == alias["dst"] == remote["src"] == roots[0]["address"]
        assert local["counter"] == alias["counter"] == 0
        assert remote["counter"] and remote["dst"] == dst.base
        assert calendar["waits"] == [[], [0], [1]]

        result, calendar, roots = execute(Case.ROUNDS, capacity=2052)
        assert result == source[2048:] + source[:2048]
        first, reader, second, publish = calendar["transfers"]
        assert first["counter"] == second["counter"]
        assert (first["target"], second["target"]) == (2048, 4096)
        assert (first["generation"], second["generation"]) == (0, 1)
        assert reader["task"] in calendar["waits"][second["task"]]
        assert publish["counter"] != first["counter"]

        check_pitched(execute, source, guard)
        memory.free_local((src, dst))


def check_pitched(execute, source, guard):
    result, _, _ = execute(Case.INTERLEAVED)
    expected = source[:2048] + guard[2048:]
    for offset in (0, 256):
        expected[offset + 128 : offset + 256] = source[offset : offset + 128]
    assert result == expected

    result, calendar, roots = execute(Case.PITCHED)
    assert not roots
    (transfer,) = calendar["transfers"]
    assert (transfer["src_core"], transfer["dst_core"], transfer["pe"]) == (0, 36, 2)
    assert (transfer["rows"], transfer["row_bytes"], transfer["src_pitch"], transfer["dst_pitch"]) == (
        4,
        128,
        144,
        160,
    )
    expected = guard.copy()
    for row in range(4):
        expected[row * 160 : row * 160 + 128] = source[row * 144 : row * 144 + 128]
    assert result == expected


def check_transitive_reuse(execute, source):
    # A path through a task on a different Core still proves reuse. Without
    # the final edge the second root cannot fit in the same 2 KiB pool.
    execute(Case.INDEPENDENT_PEER, reject=True)
    result, calendar, roots = execute(Case.THROUGH_PEER)
    assert result == source
    assert calendar["waits"] == [[], [0], [1], [2], [3]]
    assert len(roots) == 2 and roots[0]["address"] == roots[1]["address"]
    assert sorted((r["first_task"], r["last_task"]) for r in roots) == [(0, 1), (3, 4)]
