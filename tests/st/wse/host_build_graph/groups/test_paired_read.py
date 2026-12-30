# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two tasks share one Group and reuse one source after both readers finish."""

import json
from array import array
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable, requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


def build(platform):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration/paired_read.cpp",
        [D.INOUT, D.INOUT, D.OUT, D.SCALAR, D.SCALAR],
        [("incore/publish.cpp", [D.INOUT, D.INOUT, D.SCALAR]), ("incore/paired_read.cpp", [D.INOUT, D.OUT])],
    )


def execute(worker, handle, output, level, fault=None):
    memory = worker.device_memory()
    source = memory.get_base_addr(coreid=2) + 128
    scratch = memory.get_base_addr(coreid=114) + 256
    result = scratch + 256
    args = TaskArgs()
    for address, size, role in (
        (source, 64, TensorArgType.INOUT),
        (scratch, 49, TensorArgType.INOUT),
        (result, 192, TensorArgType.OUTPUT_EXISTING),
    ):
        worker.copy_to(address, array("f", [-1]) * size)
        args.add_tensor(address.tensor(shapes=(size,), dtype=DataType.FLOAT32), role)
    worker.copy_to(scratch + 192, array("I", [0]))
    args.add_scalar(int(fault == "exit"))
    args.add_scalar(int(fault == "dependency"))
    config = CallConfig()
    config.output_prefix = str(output)
    config.enable_chip_swimlane = level
    worker.submit(handle, args, config).wait(timeout=60)

    rows = [[[1000 * r + 100 * rank + i for i in range(16)] for rank in (1, 3)] for r in range(3)]
    first, second = rows[-1]
    for address, expected in (
        (source, first + [-1] * 16 + second + [-1] * 16),
        (scratch, first + [-1] * 8 + second + [-1] * 8),
        (result, [x for a, b in rows for x in (a + b) * 2]),
    ):
        actual = array("f", [0]) * len(expected)
        worker.copy_from(actual, address)
        assert actual.tolist() == expected

    calendar = json.loads((output / "calendar.json").read_text())
    assert calendar["waits"] == [[], []]
    placed = [
        (core, pe, row["task"])
        for core, rows in enumerate(calendar["cores"])
        for row in rows
        for pe in row["thread_pes"]
    ]
    assert placed == [(2, 2, 0), (2, 3, 0), (114, 2, 1), (114, 3, 1)]
    if not level:
        return
    dma = json.loads((output / "chip_swimlane_records.json").read_text())["dma_records"]
    submits = [r for r in dma if r["phase"] == "submit"]
    assert len(submits) == 3
    for r in submits:
        assert (r["core_id"], r["pe_id"], r["src_core"], r["dst_core"]) == (2, 3, 2, 114)
        assert (r["src_offset"], r["dst_offset"], r["src_stride_bytes"], r["dst_stride_bytes"]) == (128, 256, 128, 96)
        assert (r["rows"], r["row_bytes"]) == (2, 64)


@pytest.mark.parametrize("fault", [None, "dependency", "exit"], ids=["regular", "cyclic-dependency", "early-exit"])
def test_paired_read(tmp_path, st_platform, st_device_ids, capfd, fault, request):
    device = st_device_ids[0]
    entry = build(st_platform)
    level = requested_chip_level(request, 2)
    invalid = tmp_path / "invalid"
    if fault == "exit":
        # A failure after launch invalidates the execution lane. Recreate the Worker on the same Device.
        with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
            handle = worker.register(entry)
            worker.init()
            with pytest.raises(RuntimeError):
                execute(worker, handle, invalid, level, fault)
            assert f"group=0 epoch=2 task=0 device={device} core=2 pe=3" in capfd.readouterr().err

    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        handle = worker.register(entry)
        worker.init()
        if fault == "dependency":
            # Rejection precedes launch, so this same Worker and entry must still be usable.
            with pytest.raises(RuntimeError):
                execute(worker, handle, invalid, level, fault)
            assert "cannot wait for a member" in (invalid / "wse_group_error.txt").read_text()
        execute(worker, handle, tmp_path, level)
