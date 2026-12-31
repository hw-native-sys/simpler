# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check two ordinary copy kernels sharing one data-driven output threshold."""

import json
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable, capture_config, convert_swimlane

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def test_two_writers_one_storage(tmp_path, st_platform, st_device_ids):
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.IN, D.OUT, D.SCALAR],
        [("copy.cpp", [D.IN, D.OUT])],
        pools=((0, 4096), (36, 4096), (lambda args: args.scalar(0), 4096)),
    )
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        handle = worker.register(program)
        for dest in (72, 108):
            cores = [0, 36, dest]
            io = memory.alloc_local(cores, shape=(3072,), dtype=DataType.UINT8)
            (workspace,) = memory.alloc_local([dest], shape=(1024,), dtype=DataType.UINT8)
            worker.copy_to(workspace, bytearray(b"begin"))
            worker.copy_to(workspace + (workspace.nbytes - 3), bytearray(b"end"))
            args = TaskArgs()
            expected = bytes((i * 31 + dest) % 251 for i in range(3072))
            worker.copy_to(io[0], bytearray(expected[:2048]))
            worker.copy_to(io[1], bytearray(expected[2048:]))
            for i, size in enumerate((2048, 1024, 3072)):
                args.add_tensor(
                    io[i].tensor((size,), DataType.UINT8),
                    TensorArgType.INPUT if i < 2 else TensorArgType.OUTPUT_EXISTING,
                )
            args.add_scalar(dest)
            out = tmp_path / str(dest)
            out.mkdir()
            config = capture_config(out)
            worker.submit(handle, args, config).wait(timeout=60)
            result = bytearray(3072)
            worker.copy_from(result, io[2])
            assert result == expected
            report = json.loads((out / "wse_sram.json").read_text())
            partitions = {r["core"]: r for r in report["hbg_layout"]}
            assert (args.tensor_count(), args.scalar_count(), args.scalar(0)) == (3, 1, dest)
            (scratch,) = (row for row in partitions[dest]["fixed_ranges"] if row["base"] == workspace.base)
            assert (scratch["base"], scratch["bytes"]) == (workspace.base, 1024)
            assert partitions[dest]["counter_bytes"] == 4
            assert len(cores) == len(io)
            for core, fixed in zip(cores, io):
                layout = partitions[core]
                assert layout["fixed_ranges"][0]["base"] == fixed.base
                assert len(layout["fixed_ranges"]) == (2 if core == dest else 1)
                assert layout["pool_base"] == fixed.base + fixed.nbytes + (1024 if core == dest else 0)
                assert layout["pool_bytes"] == 4096
            recycled = memory.alloc_local(cores, shape=(4096,), dtype=DataType.UINT8)
            assert len(recycled) == len(cores)
            for core, block in zip(cores, recycled):
                assert block.base == partitions[core]["pool_base"]
                assert block.identity.buffer_id != partitions[core]["pool_identity"]["buffer_id"]
            memory.free_local(recycled)
            for offset, guard in ((0, b"begin"), (workspace.nbytes - 3, b"end")):
                check = bytearray(len(guard))
                worker.copy_from(check, workspace + offset)
                assert check == guard
            roots = {r["core"]: r for r in report["intermediates"]}
            assert {c: r["bytes"] for c, r in roots.items()} == {0: 2048, 36: 1024, dest: 3072}
            cal = json.loads((out / "calendar.json").read_text())
            assert cal["waits"] == [[], [], [0], [1], []]
            bindings = cal["bindings"]
            assert all(b["kind"] == "compute" for b in bindings)
            assert [b["blocks"][0]["core"] for b in bindings] == [0, 36, 0, 36, dest]
            received = bindings[4]["blocks"][0]["views"][0]
            assert (received["base"], received["offset"], received["span"]) == (roots[dest]["address"], 0, 3072)
            right = bindings[3]["blocks"][0]["views"][1]
            assert (right["base"], right["offset"], right["span"]) == (roots[dest]["address"], 2048, 1024)
            (consumer,) = cal["cores"][dest]
            assert sorted(consumer["thread_pes"]) == [2, 3]
            assert not consumer["sync_waits"]
            assert {w["task"]: w["bytes"] for w in consumer["tensor_waits"]} == {2: 2048, 3: 1024}
            capture = json.loads((out / "chip_swimlane_records.json").read_text())
            submits = [entry for entry in capture["dma_records"] if entry["phase"] == "submit"]
            assert {w["target"] for w in consumer["tensor_waits"]} == {3072}
            assert sorted((r["src_core"], r["notify_bytes"]) for r in submits) == [(0, 1024), (0, 1024), (36, 1024)]
            assert {r["dst_core"] for r in submits} == {dest}
            assert len({r["dst_counter_offset"] for r in submits}) == 1
            trace = convert_swimlane(out)["traceEvents"]
            for name, count in (("DMA submit", len(submits)), ("dependency", 2)):
                starts = [e["id"] for e in trace if e["name"] == name and e["ph"] == "s"]
                ends = [e["id"] for e in trace if e["name"] == name and e["ph"] == "f"]
                assert len(set(starts)) == len(starts) == count
                assert sorted(starts) == sorted(ends)
            assert all(e["src_device_id"] == e["dst_device_id"] == st_device_ids[0] for e in submits)
            memory.free_local([*io, workspace])
