# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check each compressor's actual K writeback and the subsequent cache readers."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_cache_writeback import application as c1
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_cache_writeback.runner import _collect, compare
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback import application as c2
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback.verification import check_dispatch

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", c1.cases)
def test_c1_cache_writeback(case, tmp_path, st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
                outputs, plan = c1.deploy_cache_chain(worker, inputs, work=tmp_path, device_ids=st_device_ids)
            try:
                submit.assert_called_once()
                check_dispatch(tmp_path / "capture", plan)
                return {name: _collect(worker, field) for name, field in outputs.items()}
            finally:
                plan.batch.close()

        c1.example(case, run, compare)


@pytest.mark.parametrize("ratio", [1, 2])
def test_unwritten_history(ratio):
    """Corrupt one unmodified byte on the last replica without touching any published record."""

    module = c1 if ratio == 1 else c2
    case = "cross_page_two_batches"
    inputs = module.golden.make_inputs(case)
    expected = module.golden.reference(inputs)
    for field, page in (
        ("compressed_pool", "main"),
        ("split_k", "split"),
        ("split_s", "split"),
        ("combined_k", "combined"),
    ):
        actual = expected[field].copy()
        # Logical row zero precedes the first updated row for both cross-page fixtures.
        assert inputs["batches"][0]["start"] // ratio > 0
        index = int(inputs[page][0]) * (16 if field == "combined_k" else 128)
        actual[-1, index, 0] ^= np.uint8(1)
        with pytest.raises(AssertionError):
            module.example(case, lambda _: dict(expected, **{field: actual}), compare)
