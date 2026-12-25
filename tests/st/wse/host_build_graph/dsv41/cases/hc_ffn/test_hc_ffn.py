# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the single-Device residual and expert stages against their original goldens."""

import pytest
from simpler import Worker

from tests.st.wse.host_build_graph.dsv41.cases.hc_ffn import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.hc_ffn import runner as hc_runner
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def worker(st_platform, st_device_ids):
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as runtime:
        runtime.init()
        yield runtime


def test_whole_operator(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "fixed_batch"
    inputs = hc_golden.make_inputs(case)
    compiled = hc_ffn.build(build_dir=tmp_path)
    binding = hc_ffn.prepare(worker, inputs)
    handle = hc_ffn.register_device(compiled, binding, build_dir=tmp_path)
    batch = binding["batch"]
    try:
        batch.wait(hc_ffn.launch_device(worker, handle, binding), timeout=300)
        errors, count = hc_golden.check_precision(case, inputs, hc_runner._outputs(worker, binding))
        assert count > 0 and not errors, "\n".join(errors)
    finally:
        batch.close()
        worker.unregister(handle)
