# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify each physical QA shard and its independent model record."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, upload
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_qa import golden
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program

# Rank zero has seven Gather children. The ready flag occupies its own cache line.
STAT_NOTIFY_OFFSET = 71680 + 64
GATHER_CHILDREN = 7

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _check_weights(record, data, rank):
    col = slice(64 * rank, 64 * rank + 64)
    assert record[:24576] == data["fn"][:, col].tobytes()
    assert record[24576:24704] == data["gamma"][col].tobytes()
    projection = record[24704:193856]
    assert projection[:12] == data["scales"].tobytes()
    assert projection[64:160] == data["base"].tobytes()
    for pe in range(4):
        for panel in range(10):
            index = 10 * pe + panel
            start = 152768 + 4096 * pe if panel == 9 else 192 + 4096 * (9 * pe + panel)
            assert projection[start : start + 4096] == data["wqa"][index, col].tobytes() + bytes(2048)
            scales = data["wscale"][32 * index : 32 * (index + 1), 2 * rank : 2 * rank + 2]
            start = 147648 + index * 128
            assert projection[start : start + 128] == np.pad(scales, ((0, 0), (0, 2)), constant_values=127).tobytes()


def _observe(worker, locations, inputs):
    encoded = program.encode_inputs(inputs)
    values = {}
    for rank, (frame, model) in enumerate(zip(locations["frame"], locations["weights"], strict=True)):
        assert frame.core == model.core == 30 * (rank % 4) + rank // 4
        record = read(worker, model, "u1", (193920,)).tobytes()
        _check_weights(record, encoded, rank)
        for name, offset, length, dtype, shape in (
            ("y", 4224, 1024, "bf16", (8, 64)),
            ("norm", 5248, 1024, "bf16", (8, 64)),
            ("q", 48256, 512, "u1", (8, 64)),
            ("qscale", 48768, 16, "u1", (8, 2)),
            ("coefficients", 48832, 768, "<f4", (8, 24)),
            ("qa", 49600, 20480, "bf16", (8, 1280)),
            ("cube_a", 70592, 1024, "u1", (1024,)),
            ("cube_as", 71616, 32, "u1", (8, 4)),
        ):
            value = read(worker, frame.slice(offset, length), dtype, shape)
            if name == "cube_a":
                value = np.concatenate((value, np.frombuffer(record[177472:193856], "u1")))
            values.setdefault(name, {})[rank] = value
    return values


@pytest.mark.parametrize("case", ["sharded", "boundary"])
def test_hc_qa(case, tmp_path, st_platform, st_device_ids):
    inputs = golden.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(program.build(build_dir=tmp_path / "build"))
        binding = program.prepare(worker, inputs)
        batch = binding["batch"]
        try:
            config = CallConfig()
            config.enable_dep_gen = True
            config.output_prefix = str(tmp_path / "capture")
            batch.wait(batch.launch(handle, binding["args"], config), timeout=300)
            calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
            assert {job["task"] for row in calendar["cores"] for job in row} == {0, 1}
            assert not calendar["groups"]
            observed = _observe(worker, binding["locations"], inputs)
            for check in (golden.check_precision, golden.check_mx_panels):
                errors, checked = check(case, observed)
                assert checked > 0 and not errors, "\n".join(errors)
            if case == "sharded":
                # Gather stores seven arrivals followed by seven targets on rank zero.
                root = binding["locations"]["frame"][0]
                counters = root.slice(STAT_NOTIFY_OFFSET, 2 * GATHER_CHILDREN * 4)
                first = read(worker, counters, "<u4", (2, GATHER_CHILDREN))
                np.testing.assert_array_equal(first[0], first[1])
                assert first.max() == 41 * 32 * 1024
                snapshot = {name: [row.tobytes() for row in ranks.values()] for name, ranks in observed.items()}
                # Recreate 3196 completed launches without running thousands of iterations.
                upload(worker, counters.address, (first * 3196).tobytes())
                for _ in range(2):
                    batch.wait(batch.launch(handle, binding["args"], CallConfig()), timeout=300)
                    np.testing.assert_array_equal(read(worker, counters, "<u4", (2, GATHER_CHILDREN)), first)
                    replay = _observe(worker, binding["locations"], inputs)
                    for name, ranks in replay.items():
                        assert [row.tobytes() for row in ranks.values()] == snapshot[name], name
        finally:
            batch.close()
            worker.unregister(handle)
