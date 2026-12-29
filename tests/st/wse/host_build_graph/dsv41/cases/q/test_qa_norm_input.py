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

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.operators.q import program
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import core_count, make_inputs

from . import golden, qa_norm_input

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("outside", [False, True])
def test_gather_reads_only_quantized_shards_and_preserves_padding(tmp_path, st_device_ids, st_platform, outside):
    inputs = make_inputs("q_small", qa_norm_input.input_spec())
    count = max(8, core_count(inputs))
    inputs = golden.make_deployment_inputs(dict(inputs, resident_cores=count), count)
    expected = golden.golden(inputs, count)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        source, producer, guards, _ = qa_norm_input.producer_config(
            worker, inputs, (worker.device_memory(),), device_ids=st_device_ids, outside=outside
        )
        binding = program.prepare(worker, dict(inputs, qr_source=source), producer=producer)
        try:
            calendar = run_indexer_binding(worker, program, binding, tmp_path)
            shard = next(item for item in source["shards"] if item["owner"] == 79)
            expected_core = 119 if outside else 109
            assert shard["payload"].core == shard["scale"].core == expected_core
            graph = json.loads((tmp_path / "capture/deps.json").read_text())
            (producer_task,) = (int(task["task_id"]) for task in graph["tasks"] if 120 in task["kernel_ids"])
            assert any(job["task"] == producer_task for job in calendar["cores"][119]) == outside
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
            binding.batch.close()
