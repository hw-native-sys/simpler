# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the single-Device residual and expert stages against their original goldens."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_ffn import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_ffn import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(worker, deployment):
    result = {}
    for name, views in hc_ffn.output_bindings(worker, deployment).items():
        values = []
        for endpoint in views:
            raw = _read(worker, endpoint.address, endpoint.nbytes)
            if name == "ffn_coeff":
                value = np.frombuffer(raw, "<f4").reshape(8, 24)
            else:
                value = (
                    (np.frombuffer(raw, "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(32 if name == "post_z" else 8, 64)
                )
            values.append(value)
        result[name] = np.stack(values)
    return result


pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as runtime:
        runtime.init()
        yield runtime


def test_whole_operator(worker, tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = "fixed_batch"
    inputs = samples.make_inputs(case)
    compiled = hc_ffn.build_fields(build_dir=tmp_path)
    binding = hc_ffn.prepare_fields(worker, inputs)
    handle = hc_ffn.register_device(compiled, binding)
    batch = binding["batch"]
    try:
        batch.wait(hc_ffn.launch_device(worker, handle, binding), timeout=300)
        errors, count = hc_golden.check_precision(case, inputs, _outputs(worker, binding))
        assert count > 0 and not errors, "\n".join(errors)
    finally:
        batch.close()
        worker.unregister(handle)
