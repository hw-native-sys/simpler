# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native resident ownership and reuse checks."""

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.common.topology import COLUMNS, RETICLES, ROWS
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.deploy import (
    bind_window,
)
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.program import build_program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_single_key_rounding():
    """A single visible key places exp(-sink) at a BF16 rounding boundary."""
    query = np.zeros((1, 512), dtype=np.float32)
    sink = np.array([3.511698007583618], dtype=np.float32)
    output = recipes_attention_rows(query, [np.ones_like(query)], sink)
    np.testing.assert_array_equal(output, np.full_like(query, 0.0289306640625))


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, address, shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    host = worker.create_buffer(count)
    try:
        worker.copy_from(host, address)
        return np.frombuffer(host.host_view(), dtype=dtype).copy().reshape(shape)
    finally:
        worker.release_buffer(host)


@pytest.mark.parametrize("case", application.cases)
def test_swa(request, case, tmp_path, st_platform, st_device_ids, native_profile):
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    program = build_program(tmp_path / "build")
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            if case == "spread_window":
                per_device = ROWS * COLUMNS
                owners = tuple(
                    child * per_device + core for child in range(RETICLES) for core in reversed(range(per_device))
                )
                inputs = dict(inputs, scope_owners=owners)
            values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
            values["visible"] = values.pop("slots")
            deployment = bind_window(worker, values, device_ids=devices, chained=True)
            if case == "spread_window":
                root = worker.device_memory(worker_id=0).get_base_addr(coreid=per_device - 1)
                assert deployment.workspaces[0, 0, 0] == root
            handles = worker.register(program)
            previous = None
            for generation in range(2):
                config = CallConfig()
                config.enable_chip_swimlane = requested_chip_level(request)
                config.output_prefix = str(tmp_path / f"run_{generation}")

                def launch(orch, _args, _config):
                    deployment.launch(orch, handles, config)

                worker.submit(launch).wait(timeout=1800)
                bits = np.stack(
                    [read(worker, endpoint.address, (32, 512), "<u2") for endpoint in deployment.output_endpoints]
                )
                actual = (bits.astype("<u4") << 16).view("<f4")
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual.copy()
            return dict(attention=actual)

        def compare(actual, expected, *, atol=0, rtol=0, max_nrms=None):
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            if max_nrms is not None:
                for a, b in zip(actual, expected):
                    delta = np.linalg.norm(a.astype("f8") - b)
                    norm = np.linalg.norm(b.astype("f8"))
                    assert delta <= max_nrms * norm

        application.example(case, run, compare)
    finally:
        worker.close()
