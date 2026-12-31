# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify synchronous sends, reverse traffic and forwarding across four Cores."""

import json
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph import scene_helpers as scenes

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

# WseEventKind IDs persisted in wse_events.jsonl.
TASK_DONE, THREAD_BEGIN = 6, 16


def build_overlap(platform):
    # Y and U share one slot after the synchronous send. The reverse input stays live.
    return scenes.build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN] * 3 + [D.OUT] * 4,
        [("gemm.cpp", [D.IN, D.OUT]), ("../../kernels/copy.cpp", [D.IN, D.OUT])],
        pools=((6, 1024 + 256), (2, 4096), (36, 4096), (72, 4096)),
    )


def _check_events(output):
    # A = 6→2, B = 2→6, D waits on A and supplies the second half of X via E = 36→2.
    # The two readers of X are the local GEMM and F = 2→72.
    stage, a, b, local, publish, reverse, d, e, f, consume, downstream = range(11)
    calendar = json.loads((output / "calendar.json").read_text())
    assert [row["task"] for row in calendar["cores"][6] if 0 in row["thread_pes"]] == [
        stage,
        a,
        local,
        publish,
        reverse,
    ]
    expected = [[], [stage], [], [], [local], [b], [a], [d], [a, e], [a, e], [f]]
    assert [sorted(waits) for waits in calendar["waits"]] == expected
    report = json.loads((output / "wse_sram.json").read_text())
    slots = {r["first_task"]: r for r in report["intermediates"] if r["core"] == 6}
    assert set(slots) == {stage, local, b}
    assert all(r["reserved"] == 256 and r["peak"] == 1280 for r in slots.values())
    assert slots[stage]["address"] == slots[local]["address"] != slots[b]["address"]
    assert slots[local]["reused_from"] == [slots[stage]["storage_id"]]
    assert slots[b]["landing"] and not slots[b]["reused_from"]

    _, *events = map(json.loads, (output / "wse_events.jsonl").read_text().splitlines())

    begin = {e["task"]: e["seq"] for e in events if e["kind"] == THREAD_BEGIN}
    end = {e["task"]: e["seq"] for e in events if e["kind"] == TASK_DONE}
    for task, deps in enumerate(expected):
        assert all(end[pred] < begin[task] for pred in deps)
    assert end[a] < begin[local] < end[publish] < begin[reverse]
    dma = json.loads((output / "chip_swimlane_records.json").read_text())["dma_records"]
    transfers = [(r["src_core"], r["dst_core"]) for r in dma if r["phase"] == "submit"]
    assert sorted(transfers) == [(2, 6), (2, 72), (6, 2), (36, 2)]


def _run(worker, handle, output):
    memory = worker.device_memory()
    inputs = memory.alloc_local([6, 2, 36], shape=(64,), dtype=DataType.FLOAT32)
    early = memory.alloc_local([6], shape=(128,), dtype=DataType.FLOAT32)
    late = memory.alloc_local([2, 72], shape=(128,), dtype=DataType.FLOAT32)
    values = np.arange(3 * 64, dtype=np.float32).reshape(3, 8, 8) % 7
    args = TaskArgs()
    assert len(inputs) == len(values)
    for src, matrix in zip(inputs, values):
        worker.copy_to(src, matrix)
        args.add_tensor(src.tensor((64,), DataType.FLOAT32), TensorArgType.INPUT)
    for dst in (early[0], early[0] + 256):
        args.add_tensor(dst.tensor((64,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    for dst in late:
        args.add_tensor(dst.tensor((128,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
    config = scenes.capture_config(output)
    worker.submit(handle, args, config).wait(timeout=60)
    squares = values @ values.transpose(0, 2, 1)
    expected = np.stack((squares[0], squares[2] @ squares[2].T))
    references = (squares[:2], expected, expected)
    assert len(early + late) == len(references)
    for dst, reference in zip(early + late, references):
        actual = np.empty_like(reference)
        worker.copy_from(actual, dst)
        np.testing.assert_array_equal(actual, reference)
    _check_events(output)
    memory.free_local(early + late + inputs)


def test_synchronous_forwarding(tmp_path, st_platform, st_device_ids):
    program = build_overlap(st_platform)
    with scenes.dma_worker(st_platform, st_device_ids[0], gated=False) as (worker, _):
        _run(worker, worker.register(program), tmp_path)
