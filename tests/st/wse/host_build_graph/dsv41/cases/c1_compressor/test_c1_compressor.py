# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native output collection and replica checks."""

import json

import numpy as np
import pytest
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.environment import PROJECT_ROOT
from tests.st.wse.host_build_graph.dsv41.cases.c1_compressor import application
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]


def _collect(worker, deployment):
    actual = {}
    for name, views in deployment.output_views.items():
        rows = []
        for address, nbytes, dtype, shape in views:
            buffer = worker.create_buffer(nbytes)
            try:
                worker.copy_from(buffer, address)
                value = np.frombuffer(bytes(buffer.shm.buf), dtype=dtype).reshape(shape)
                if dtype == "<u2":
                    value = (value.astype("<u4") << 16).view("<f4")
                rows.append(value)
            finally:
                worker.release_buffer(buffer)
        actual[name] = np.asarray(rows)
    return actual


def _compare(actual, expected, *, atol=None, rtol=None, max_nrms=None):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    for value, reference in zip(actual, expected):
        if max_nrms is None:
            assert np.array_equal(value, reference)
        else:
            delta = value.astype("f8") - reference
            assert np.isfinite(delta).all()
            assert np.all(np.abs(delta) <= atol + rtol * np.abs(reference))
            assert np.linalg.norm(delta) <= max_nrms * np.linalg.norm(reference.astype("f8"))


@pytest.mark.parametrize("case", application.cases)
def test_c1_compressor(case, tmp_path, compressor_profile, request, st_platform, st_device_ids):
    pto_root = PROJECT_ROOT.parents[1] / "deps/pto-isa" / (PROJECT_ROOT / "pto_isa.pin").read_text().strip()
    callable_ = program.build(platform=st_platform, build_dir=tmp_path / "build", pto_isa_root=str(pto_root))
    config = CallConfig()
    level = request.config.getoption("--enable-chip-swimlane")
    if level is not None:
        config.enable_chip_swimlane = level
    config.output_prefix = str(tmp_path / "capture")
    with Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    ) as worker:
        handle = worker.register(callable_)
        worker.init()
        manifests = []

        def run(inputs):
            if case == "permuted_two_batches":
                inputs = dict(inputs, physical_members=inputs["members"])
            deployment = program.launch(worker, handle, inputs, config=config, device_ids=tuple(st_device_ids))
            counts = [sum(owner // 30 == d for owner in deployment.members) for d in range(4)]
            assert counts == ([21, 20, 19, 20] if case == "permuted_two_batches" else [20] * 4)
            actual = _collect(worker, deployment)
            for name, values in actual.items():
                if name.startswith(("q_gather", "latent_out")):
                    assert np.array_equal(values, np.broadcast_to(values[:1], values.shape))
            assert deployment.invocations == len(inputs["batches"]) * 80 * 4 * 4
            manifests.append(
                {
                    "case": case,
                    "members": deployment.members,
                    "device_ids": list(st_device_ids),
                    "counts": counts,
                    "invocations": deployment.invocations,
                    "profile": compressor_profile,
                }
            )
            return actual

        application.example(case, run, _compare)
    (tmp_path / "acceptance.json").write_text(json.dumps(manifests, indent=2) + "\n")
