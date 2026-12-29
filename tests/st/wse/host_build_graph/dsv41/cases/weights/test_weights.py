# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer weights on one Device."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.cases.weights import application
from tests.st.wse.host_build_graph.dsv41.cases.weights import golden as weight_reference
from tests.st.wse.host_build_graph.dsv41.cases.weights.resident import check_resident
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.weights import program as weights

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case,remapped",
    [
        *(pytest.param(case, False, id=case) for case in application.cases),
        pytest.param("projection_pipeline", True, id="remapped"),
    ],
)
def test_whole_operator(tmp_path, st_platform, st_device_ids, case, remapped):
    fixtures = weight_reference.projection_inputs() if case == "projection_pipeline" else weight_reference.inputs()
    inputs = dict(mode=case, fixtures=fixtures)
    expected = weight_reference.golden(inputs["mode"], inputs["fixtures"])
    cores = [physical_core_id(owner) for owner in range(CORES)]
    if remapped:
        cores[90], cores[-1] = cores[-1], cores[90]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = weights.prepare(worker, inputs, placement=cores)
        calendar = run_indexer_binding(worker, weights, binding, tmp_path)
        actual = read(worker, binding.weight, "bf16", (8, 32))[None]
        np.testing.assert_array_equal(actual, expected)
        assert {job["task"] for row in calendar["cores"] for job in row} == {0}
        active = {core for core, row in enumerate(calendar["cores"]) if row}
        assert (119 in active) == remapped and len(active) == 80
        binding.batch.close()


@pytest.mark.parametrize("remapped", [False, True], ids=["default", "remapped"])
def test_resident_hc_norm_live_completion(tmp_path, st_platform, st_device_ids, remapped):
    check_resident(tmp_path, platform=st_platform, device=st_device_ids[0], remapped=remapped)
