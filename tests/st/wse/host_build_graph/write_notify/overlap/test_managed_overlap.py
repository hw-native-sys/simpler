# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Force a pending managed DMA while its issuing PE computes and then consumes the reverse transfer."""

import json
import sys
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
    pytest.mark.skipif(sys.platform != "linux", reason="The DMA copy gate uses Linux LD_PRELOAD"),
]

# WseEventKind IDs persisted in wse_events.jsonl.
TASK_DONE, THREAD_BEGIN, THREAD_END = 6, 16, 17
COMM_SUBMITTED, COMM_ARRIVED, COMM_RELEASED = 29, 30, 31


def build_overlap(platform):
    # Core 6 holds Y, U and the reverse input at 1 KiB boundaries plus one 32-bit counter.
    return scenes.build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN] * 3 + [D.OUT] * 4 + [D.SCALAR],
        [("gemm.cpp", [D.IN, D.OUT, D.SCALAR])],
        pools=((6, 2 * 1024 + 256 + 4), (2, 4096), (36, 4096), (72, 4096)),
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
    assert all(r["reserved"] == 256 and r["peak"] == 2304 for r in slots.values())
    assert sorted(r["offset"] for r in slots.values()) == [0, 1024, 2048]
    moves = {t["task"]: t for t in calendar["transfers"]}
    assert moves[stage]["kind"] == moves[publish]["kind"] == "local_copy"
    assert moves[stage]["dst"] == slots[stage]["address"] == moves[a]["src"]
    assert moves[publish]["src"] == slots[local]["address"]
    assert abs(moves[a]["src"] - moves[publish]["src"]) >= slots[stage]["reserved"]
    _, *events = map(json.loads, (output / "wse_events.jsonl").read_text().splitlines())

    def single(task, kind):
        (event,) = [e for e in events if (e["task"], e["kind"]) == (task, kind)]
        return event

    for task in (a, b, e, f):
        submitted = single(task, COMM_SUBMITTED)
        assert submitted["seq"] < single(task, COMM_ARRIVED)["seq"]
        assert submitted["seq"] < single(task, COMM_RELEASED)["seq"]
    dma = json.loads((output / "chip_swimlane_records.json").read_text())["dma_records"]
    (begin,) = [r for r in dma if r["phase"] == "begin" and r["core_id"] == 6]
    assert single(a, COMM_SUBMITTED)["seq"] < single(local, THREAD_BEGIN)["seq"]
    assert single(local, THREAD_END)["seq"] < single(reverse, THREAD_BEGIN)["seq"]
    assert single(publish, TASK_DONE)["seq"] < single(reverse, THREAD_BEGIN)["seq"]
    assert single(b, COMM_ARRIVED)["seq"] < single(reverse, THREAD_BEGIN)["seq"]
    # The reverse GEMM opens the gate after writing its output and before it returns.
    assert single(reverse, THREAD_BEGIN)["monotonic_ns"] <= begin["monotonic_ns"]
    assert begin["monotonic_ns"] <= single(a, COMM_ARRIVED)["monotonic_ns"]
    assert single(a, COMM_ARRIVED)["seq"] < single(d, THREAD_BEGIN)["seq"]
    assert single(d, THREAD_END)["seq"] < single(e, COMM_SUBMITTED)["seq"]
    assert single(e, COMM_ARRIVED)["seq"] < single(f, COMM_SUBMITTED)["seq"]
    assert single(e, COMM_ARRIVED)["seq"] < single(consume, THREAD_BEGIN)["seq"]
    assert single(f, COMM_ARRIVED)["seq"] < single(downstream, THREAD_BEGIN)["seq"]


def _run(worker, handle, gate, output):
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
    args.add_scalar(gate)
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


def test_managed_overlap(tmp_path, st_platform, st_device_ids, pytestconfig):
    scenes.run_with_dma_gate(__spec__.name, pytestconfig.rootpath, tmp_path, st_platform, st_device_ids[0])


if __name__ == "__main__":
    platform, device, output = scenes.dma_scene_args()
    program = build_overlap(platform)
    with scenes.dma_worker(platform, device) as (worker, gate):
        _run(worker, worker.register(program), gate, output)
