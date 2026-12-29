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

from tests.st.wse.host_build_graph.dsv41.cases.dspark_target_hidden import golden
from tests.st.wse.host_build_graph.dsv41.operators.dspark_target_hidden import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_four_stream_mean(tmp_path, st_platform, st_device_ids):
    x = np.random.default_rng(363738).normal(size=(8, 4, 5120)).astype(np.float32)
    x[:4] = np.eye(4, dtype=np.float32)[:, :, None]
    x[4] = 10
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        chip = program.build(tmp_path)
        actual = program.extract(worker, x, chip=chip)
        np.testing.assert_array_equal(actual, golden.extract(x))
        assert not worker._fixed_allocations
