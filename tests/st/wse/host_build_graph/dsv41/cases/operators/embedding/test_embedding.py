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

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import DEFAULT_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.cases.operators.embedding import golden, inputs
from tests.st.wse.host_build_graph.dsv41.operators.embedding import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_embedding(tmp_path, st_platform, st_device_ids):
    ids, table = inputs.sample()
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        chip = program.build(tmp_path)
        for n, placement in ((8, None), (7, (119, *DEFAULT_CORE_IDS[1:-1], 0))):
            if n == 7:
                ids[-1] = -1
            actual = program.embed(worker, ids, table, valid_rows=n, chip=chip, placement=placement)
            for result, expected in zip(actual, golden.embedding(ids, table, n), strict=True):
                np.testing.assert_array_equal(result, expected)
            swapped = ids.copy()
            swapped[1:3] = ids[2:0:-1]
            wrong, _ = golden.embedding(swapped, table, n)
            assert not np.array_equal(actual[0][1:3], wrong[1:3])
        for invalid in (-1, 129280):
            ids[-1] = invalid
            with pytest.raises(ValueError, match="outside vocabulary"):
                program.embed(worker, ids, table, valid_rows=8, chip=chip)
        assert not worker._fixed_allocations
