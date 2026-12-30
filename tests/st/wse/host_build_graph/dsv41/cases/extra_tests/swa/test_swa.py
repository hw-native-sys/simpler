# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the original SWA window variants on the single Device."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.swa import application
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_single_key_rounding():
    """A single visible key places exp(-sink) at a BF16 rounding boundary."""
    query = np.zeros((1, 512), dtype=np.float32)
    sink = np.array([3.511698007583618], dtype=np.float32)
    output = recipes_attention_rows(query, [np.ones_like(query)], sink)
    np.testing.assert_array_equal(output, np.full_like(query, 0.0289306640625))


@pytest.mark.parametrize("case", application.cases)
def test_swa(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            prepared = program.prepare(worker, inputs)
            batch = prepared["batch"]
            handle = None
            try:
                handle = worker.register(program.build_device(prepared, tmp_path / "build"))
                batch.wait(program.launch(worker, handle, prepared, CallConfig()), timeout=300)
                rows = np.stack([read(worker, endpoint, "bf16", (32, 512)) for endpoint in prepared.output_endpoints])
                return {"attention": rows.reshape(8, 64, 512)}
            finally:
                batch.close()
                if handle is not None:
                    worker.unregister(handle)

        def compare(actual, expected, *, atol=0, rtol=0, max_nrms=None):
            actual, expected = np.asarray(actual), np.asarray(expected)
            actual = actual.reshape(expected.shape)
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            if max_nrms is not None:
                for a, e in zip(actual, expected, strict=True):
                    assert np.linalg.norm(a.astype("f8") - e) <= max_nrms * np.linalg.norm(e.astype("f8"))

        application.example(case, run, compare)
