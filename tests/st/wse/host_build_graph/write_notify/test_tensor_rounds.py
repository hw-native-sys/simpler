# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit DATA_DRIVEN rounds reuse one landing slot and cumulative Ready thresholds."""

import json
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, RunPreparationRefused

from tests.st.wse.host_build_graph.scene_helpers import build_callable, byte_args, capture_config, dma_worker

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def _program(platform, counters):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "tensor_rounds.cpp",
        [D.IN, D.OUT, D.SCALAR],
        [("split_writer.cpp", [D.IN, D.OUT, D.SCALAR, D.SCALAR]), ("copy.cpp", [D.IN, D.OUT])],
        pools=((0, 1024 + 4 * counters),),
    )


@pytest.mark.parametrize("counters", [1, 2])
def test_tensor_rounds(tmp_path, st_platform, st_device_ids, counters):
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(_program(st_platform, counters))
        memory = worker.device_memory()
        src = memory.alloc_local([2], shape=(3072,), dtype=DataType.UINT8)[0]
        dst = memory.alloc_local([0], shape=(3584,), dtype=DataType.UINT8)[0]
        for run in range(2):
            data = bytearray((i + run) % 251 for i in range(3072))
            worker.copy_to(src, data)
            path = tmp_path / str(run)
            path.mkdir()
            worker.submit(handle, byte_args([src, dst], counters - 1), capture_config(path)).wait(timeout=30)
            expected = data if counters == 1 else data + data[1024:1536]
            actual = bytearray(len(expected))
            worker.copy_from(actual, dst)
            assert actual == expected
            mem = json.loads((path / "wse_sram.json").read_text())
            (root,) = mem["intermediates"]
            (pool,) = mem["hbg_pools"]
            assert root["landing"] and root["peak"] == 1024
            assert pool["counter_values"] == [3072 // counters] * counters
            cal = json.loads((path / "calendar.json").read_text())
            rows = cal["cores"][0]
            assert all(not cal["waits"][row["task"]] for row in rows)
            whole = [row["tensor_waits"] for row in rows if len(row["tensor_waits"]) == 2]
            assert len(whole) == 3
            for r, waits in enumerate(whole, 1):
                assert {w["counter_id"] for w in waits} == set(range(counters))
                assert {w["target"] for w in waits} == {1024 * r // counters}
            assert sum(row["ready_checks"] for row in rows) == 3 * counters
        memory.free_local([src, dst])


def test_invalid_rounds(st_platform, st_device_ids, capfd):
    failures = {
        2: "unordered overlapping WSE accesses",
        3: "ambiguous WSE storage version",
        4: "round requires the whole root",
        5: "output layout changed between rounds",
        6: "unconsumed WSE Tensor round output",
        7: "expected a DATA_DRIVEN WSE Tensor",
        8: "cumulative notification threshold overflow",
    }
    with dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        handle = worker.register(_program(st_platform, 2))
        memory = worker.device_memory()
        src = memory.alloc_local([2], shape=(3072,), dtype=DataType.UINT8)[0]
        dst = memory.alloc_local([0], shape=(3584,), dtype=DataType.UINT8)[0]
        for mode, reason in failures.items():
            with pytest.raises(RunPreparationRefused):
                worker.submit(handle, byte_args([src, dst], mode)).wait(timeout=30)
            assert reason in capfd.readouterr().err
        memory.free_local([src, dst])
