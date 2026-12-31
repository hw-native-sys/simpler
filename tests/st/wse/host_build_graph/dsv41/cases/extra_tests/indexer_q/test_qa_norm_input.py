# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Consume the original prequantized QA Norm shards and preserve their guard bytes."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.indexer_q import qa_norm_input
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q import program
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import make_q_inputs as make_inputs
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import q_core_count as core_count

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _check_fixture_delivery(dep, clustered):
    fixture, qr = dep["tasks"][:2]
    assert 120 in fixture["kernel_ids"] and 1 in qr["kernel_ids"]
    edges = [e for e in dep["edges"] if e["pred"] == fixture["task_id"] and e["succ"] == qr["task_id"]]
    # On Core 0 the QR header, plan and two landing fields leave 17 source slots.
    assert len(edges) == (17 if clustered else 160)
    for edge in edges:
        assert edge["source"] == "tensormap"
        assert edge["overlap"] == "covered" and edge["consumer_dtype"] == "UINT8"
        assert edge["producer_start_offset"] == edge["consumer_start_offset"]
        assert edge["producer_strides"] == edge["consumer_strides"] == [1]
        assert edge["producer_shape"] == edge["consumer_shape"]
    assert len({e["tensor_id"] for e in edges}) == len(edges)
    assert {tuple(e["consumer_shape"]) for e in edges} == {(128,), (4,)}


@pytest.mark.parametrize(
    "outside,clustered,prefix_only",
    [(False, False, False), (True, False, False), (False, True, False), (False, True, True)],
    ids=["False", "True", "clustered", "prefix"],
)
def test_gather_reads_only_quantized_shards_and_preserves_padding(
    tmp_path, st_device_ids, st_platform, outside, clustered, prefix_only
):
    inputs = make_inputs("q_small", qa_norm_input.input_spec())
    count = max(8, core_count(inputs))
    fixture = samples.make_deployment_inputs(dict(inputs, resident_cores=count), count)
    inputs = fixture
    if prefix_only:
        prefix = make_inputs("q_small", qa_norm_input.input_spec(rows=4))
        inputs = samples.make_deployment_inputs(dict(prefix, resident_cores=count), count)
        np.testing.assert_array_equal(inputs["qr"], fixture["qr"][:4])
    expected = golden.golden(inputs, count)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        # The fixture owns its fixed guard regions before the Q batch allocates its private fields.
        memory = worker.device_memory()
        guard_cores = tuple(30 * (i % 4) + i // 4 for i in range(80))
        if outside:
            guard_cores = (*guard_cores[:-1], 119)
        reservations = memory.alloc_local(guard_cores, shape=(0x45000 if clustered else 0x41100,), dtype=DataType.UINT8)
        binding = None
        try:
            source, producer, guards, _ = qa_norm_input.producer_config(
                worker,
                fixture,
                (worker.device_memory(),),
                device_ids=st_device_ids,
                outside=outside,
                clustered=clustered,
            )
            if prefix_only:
                # Twenty fields per row exceed the remaining slots even after one row.
                producer = producer[80:] + producer[:80]
            binding = program.prepare(worker, dict(inputs, qr_source=source), producer=producer)
            calendar = run_indexer_binding(worker, program, binding, tmp_path)
            dep = json.loads((tmp_path / "capture/deps.json").read_text())
            _check_fixture_delivery(dep, clustered)
            if outside:
                assert calendar["cores"][119]
            plan = inputs["plan"]
            for (owner, name), value in expected.items():
                if name in ("qb_input_payload", "qb_input_scale"):
                    offset = 64 if name.endswith("payload") else 64 + 64 * plan.qr_width
                    endpoint = binding.fields[owner, "destination"].slice(offset, len(value))
                else:
                    endpoint = binding.fields[owner, name]
                np.testing.assert_array_equal(
                    read(worker, endpoint, "u1", (len(value),)), np.frombuffer(value, np.uint8)
                )
            assert all(np.all(read(worker, guard, "u1", (guard.nbytes,)) == 0xA5) for guard in guards)
        finally:
            if getattr(worker, "_dsv41_pending", None) is None:
                if binding is not None:
                    binding.batch.close()
                memory.free_local(reservations)
