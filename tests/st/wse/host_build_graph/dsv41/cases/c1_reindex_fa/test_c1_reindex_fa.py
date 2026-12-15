# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native resident ownership and reuse checks."""

import json

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.c1_reindex_fa.kernels.orchestration.deploy import deploy
from tests.st.wse.host_build_graph.dsv41.operators.c1_reindex_fa.program import build_program

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, address, shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    host = worker.create_buffer(count)
    try:
        worker.copy_from(host, address)
        return np.frombuffer(host.shm.buf, dtype=dtype).copy().reshape(shape)
    finally:
        worker.release_buffer(host)


@pytest.mark.parametrize("case", application.cases)
def test_c1_reindex_fa(case, tmp_path, st_platform, st_device_ids, native_profile):
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    program = build_program(tmp_path / "build", pto_isa_root=None)
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    views = {}
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            deployment = deploy(worker, inputs, device_ids=devices)
            handles = program.register(worker, deployment)
            evidence = []
            previous = None
            for generation in range(2):
                config = CallConfig()
                config.output_prefix = str(tmp_path / f"run_{generation}")

                def launch(orch, _args, _config):
                    deployment.launch(orch, handles, config)

                worker.submit(launch).wait(timeout=1800)
                if hasattr(deployment, "verify"):
                    evidence.append(deployment.verify(worker))
                attention = {}
                for i, group in enumerate(FA_GROUPS):
                    token, half = divmod(i, 2)
                    bits = read(worker, deployment.output_addresses[token, half], (32, 512), "<u2")
                    attention[group[0]] = (bits.astype("<u4") << 16).view("<f4")
                views["attention"] = attention
                if hasattr(deployment, "selected"):
                    views["selected_positions"] = {
                        owner: read(worker, endpoint.address, (1, 513), "<i4")
                        for owner, endpoint in deployment.selected.items()
                    }
                    if inputs.get("observe_scores"):
                        views["scan_scores"] = {
                            owner: read(worker, endpoint.address, (endpoint.nbytes // 4,), "<f4")
                            for owner, endpoint in deployment.scan_scores.items()
                        }
                actual = np.stack([attention[group[0]] for group in FA_GROUPS])
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual.copy()
            (tmp_path / "evidence.json").write_text(
                json.dumps(dict(case=case, generations=2, evidence=evidence), indent=2) + "\n"
            )
            return dict(attention=actual, selected_positions=views.get("selected_positions"))

        def compare(actual, expected=None, *, atol=0, rtol=0, max_nrms=None, final_check=None):
            if final_check is not None:
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)
                return
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            if max_nrms is not None:
                for a, b in zip(actual, expected, strict=True):
                    delta = np.linalg.norm(a.astype("f8") - b)
                    norm = np.linalg.norm(b.astype("f8"))
                    assert delta <= max_nrms * norm

        application.example(case, run, compare)
    finally:
        worker.close()
