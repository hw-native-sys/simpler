# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer Q projection and postprocessing on one Device."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.cases.operators.q import golden as q_reference
from tests.st.wse.host_build_graph.dsv41.cases.operators.q import inputs as application
from tests.st.wse.host_build_graph.dsv41.operators.q import program as q
from tests.st.wse.host_build_graph.dsv41.operators.q.program import make_q_inputs as make_inputs
from tests.st.wse.host_build_graph.dsv41.operators.q.program import q_core_count as core_count

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case,remap", [*((case, False) for case in application.cases), ("q_small", True)])
def test_q(case, remap, tmp_path, st_platform, st_device_ids):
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
            if remap:
                assert calendar["cores"][119]
        finally:
            if getattr(worker, "_dsv41_pending", None) is None:
                binding.batch.close()
