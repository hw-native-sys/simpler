# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check C1 compressed-cache attention with resident selections and page readers."""

import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_reuse_fa import application, golden
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.sparse_attn.reuse_audit import (
    check_precision,
    check_rebind,
    measure_initialization,
    run_reuse,
)
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program as attention

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", application.cases)
def test_c1_reuse_fa(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    placement = None
    expected = golden.reference(inputs)["attention"]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with measure_initialization(tmp_path / "preparation", pool=True):
            binding = attention.prepare(worker, inputs, placement=placement)
        handle = worker.register(attention.build_device(binding, tmp_path / "build"))
        try:
            first = run_reuse(worker, binding, handle, inputs, placement)
            check_precision(first, expected)
            replay = run_reuse(worker, binding, handle, inputs, placement)
            assert first.tobytes() == replay.tobytes()
        finally:
            binding["batch"].close()
            worker.unregister(handle)
        assert not worker._fixed_allocations


def test_c1_reuse_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    check_rebind(golden.make_inputs("fixed_batch"), golden.reference, st_platform, st_device_ids[0], tmp_path)
