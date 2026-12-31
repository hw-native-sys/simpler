# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Window Cache on one Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.window_cache import golden
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program

# Byte offsets from window_cache/kernels/orchestration/layout.h.
BCAST_NOTIFY_WORD = 17920 // 4
HEADER_WORD = 18048 // 4
IS_REP_WORD = HEADER_WORD + 5

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def check_window_sums(graph, producer, writer, valid_rows):
    """Fixed MLA and Draft consume one byte-addressed row per active writer."""
    sums = [edge for edge in graph["edges"] if str(edge["pred"]) == str(producer) and str(edge["succ"]) == str(writer)]
    expected = {4 * (8 * region + row) for region in range(4) for row in range(valid_rows)}
    assert {edge["arg"] for edge in sums} == expected
    assert len(sums) == len({edge["tensor_id"] for edge in sums}) == 4 * valid_rows
    for edge in sums:
        row = edge["arg"] // 4 % 8
        assert edge["source"] == "tensormap" and edge["consumer_dtype"] == "UINT8"
        assert edge["producer_shape"] == [16384] and edge["consumer_shape"] == [2048]
        assert int(edge["consumer_start_offset"]) == int(edge["producer_start_offset"]) + row * 2048


def check_window_shards(graph, writer, replica, valid_rows):
    """Each live row uses slot 3 of its four regional source Blocks."""
    shards = [edge for edge in graph["edges"] if str(edge["pred"]) == str(writer) and str(edge["succ"]) == str(replica)]
    expected = {4 * (30 * region + 20 + row) + 3 for region in range(4) for row in range(valid_rows)}
    assert {edge["arg"] for edge in shards} == expected
    assert len(shards) == len({edge["tensor_id"] for edge in shards}) == 4 * valid_rows
    for edge in shards:
        assert edge["source"] == "tensormap"
        assert edge["producer_shape"] == edge["consumer_shape"] == [136]
        assert edge["producer_start_offset"] == edge["consumer_start_offset"]


@pytest.mark.parametrize("case", ("fixed_batch", "low_amplitude"))
def test_window_cache(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs)
        handle = worker.register(program.build(st_platform, build_dir=tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        binding["batch"].wait(program.launch(worker, handle, binding, config), timeout=180)
        views = {
            "window": {
                rank: read(worker, endpoint, "u1", (256, 544))
                for rank, endpoint in binding.output_endpoints["window"].items()
            }
        }
        errors, checked = golden.check_precision(case, views)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for row in calendar["cores"] for job in row} == {0, 1}
        assert sum(bool(row) for row in calendar["cores"]) == 120
        graph = json.loads((tmp_path / "capture/deps.json").read_text())
        tasks = {t["kernel_ids"][0]: t["task_id"] for t in graph["tasks"]}
        check_window_shards(graph, tasks[20], tasks[221], 8)
        binding["batch"].close()


def test_prefix_slots(tmp_path, st_platform, st_device_ids):
    """Only the last valid writer wins a duplicate slot, even with a colliding padded tail."""
    rng = np.random.default_rng(859)
    initial = np.full((256, 544), 0xA5, dtype="u1")
    slots = np.array([5, 220, 5, 67, 67, -1, 256, 5])
    kv = rng.standard_normal((8, 512), dtype=np.float32)
    gamma = np.ones(512, dtype=np.float32)
    rotation = np.zeros((8, 32, 2), dtype=np.float32)
    rotation[:, :, 0] = 1
    inputs = dict(kv_sum=kv, slots=slots, rotation=rotation, window=initial, gamma=gamma)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with pytest.raises(ValueError, match="slots"):
            program.prepare(worker, inputs)
        for n in (-1, 9, True):
            with pytest.raises(ValueError, match="valid_rows"):
                program.prepare(worker, inputs, valid_rows=n)
        handle = worker.register(program.build(st_platform, build_dir=tmp_path / "build"))
        for n in (1, 4):
            binding = program.prepare(worker, inputs, valid_rows=n)
            try:
                (args,) = binding["root_args"]
                assert (args.tensor_count(), args.scalar_count(), args.scalar(2)) == (448, 18, n)
                expected = golden.window_cache(kv, gamma, *rotation.transpose(2, 0, 1), initial, slots[:n])
                endpoints = binding.output_endpoints
                for run in (1, 2):
                    config = CallConfig()
                    config.enable_dep_gen = True
                    config.output_prefix = str(tmp_path / f"capture-{n}-{run}")
                    binding["batch"].wait(program.launch(worker, handle, binding, config), timeout=180)
                    graph = json.loads((tmp_path / f"capture-{n}-{run}/deps.json").read_text())
                    tasks = {t["kernel_ids"][0]: t["task_id"] for t in graph["tasks"]}
                    check_window_shards(graph, tasks[20], tasks[221], n)
                    for endpoint in endpoints["window"].values():
                        np.testing.assert_array_equal(read(worker, endpoint, "u1", (256, 544)), expected)
                        # Framework broadcast counters track remote bytes only, accumulating on replay.
                        words = read(worker, binding["workspace"][endpoint.core], "<u4", (-1,))
                        is_root = bool(words[IS_REP_WORD])
                        incoming = 0 if is_root else 4352 * run
                        counters = words[BCAST_NOTIFY_WORD : BCAST_NOTIFY_WORD + 2]
                        np.testing.assert_array_equal(counters, (incoming, incoming))
            finally:
                binding["batch"].close()
