# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.operators.dspark_projection import golden, inputs
from tests.st.wse.host_build_graph.dsv41.operators.dspark_projection import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_projection(tmp_path, st_platform, st_device_ids):
    f, w, gamma = inputs.sample()
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        chip = program.build(tmp_path)
        for n in (1, 4, 8):
            masked = f.copy()
            masked[n:] = np.nan
            result = program.project(worker, masked, n, w, gamma, chip=chip)
            expected = golden.project(f, n, w, gamma)
            np.testing.assert_array_equal(result[0], 1.0)
            np.testing.assert_array_equal(expected[0], 1.0)
            np.testing.assert_array_equal(result[n:], 0)
            error = np.linalg.norm(result[:n] - expected[:n], axis=1) / np.linalg.norm(expected[:n], axis=1)
            assert np.all(error <= 0.008), error
        assert not worker._fixed_allocations
