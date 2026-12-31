# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer Q projection and postprocessing on one Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q import golden as q_reference
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q import inputs as application
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q import program as q
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import make_q_inputs as make_inputs
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import q_core_count as core_count

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case,remap", [*((case, False) for case in application.cases), ("q_small", True), ("fragmented", False)]
)
def test_q(case, remap, tmp_path, st_platform, st_device_ids):
    if case == "fragmented":
        # Unequal channel runs repeat across eight tokens. Their union exceeds
        # both signatures even with one pitched view per regular run.
        plan = q.default_plan(
            qr_width=128,
            heads=8,
            qb_cores=(0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1),
            li_receivers=((0, 1),) * 8,
        )
        inputs = make_inputs("q_small", {"plan": plan.to_dict()})
    else:
        inputs = make_inputs(case)
    count = max(8, core_count(inputs))
    inputs = application.make_deployment_inputs(dict(inputs, resident_cores=count), count)
    expected = q_reference.golden(inputs, count)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        placement = (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0) if remap else None
        binding = q.prepare(worker, inputs, placement=placement)
        try:
            calendar = run_indexer_binding(worker, q, binding, tmp_path)
            for (owner, field), value in expected.items():
                if field in ("qb_input_payload", "qb_input_scale"):
                    continue
                np.testing.assert_array_equal(
                    read(worker, binding.fields[owner, field], "u1", (len(value),)),
                    np.frombuffer(value, np.uint8),
                    err_msg=f"owner {owner}, field {field}",
                )
            expected_cores = {core for _, core, _ in binding.placement}
            assert {core for core, row in enumerate(calendar["cores"]) if row} <= expected_cores
            if case == "fragmented":
                dep = json.loads((tmp_path / "capture/deps.json").read_text())
                qb, rope = dep["tasks"][:2]
                assert 0 in qb["kernel_ids"] and 1 in rope["kernel_ids"]
                edges = [e for e in dep["edges"] if e["pred"] == qb["task_id"] and e["succ"] == rope["task_id"]]
                assert edges and all(e["source"] == "tensormap" for e in edges)
                assert all(e["producer_start_offset"] == e["consumer_start_offset"] for e in edges)
            if remap:
                assert calendar["cores"][119]
        finally:
            if getattr(worker, "_dsv41_pending", None) is None:
                binding.batch.close()
