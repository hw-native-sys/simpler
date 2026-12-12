# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The original C1 fixed_batch/full_640 cases and operator_precision final check."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile
from tests.st.wse.host_build_graph.dsv41.operators.c1_reuse_fa.kernels.orchestration.deploy import prepare_standalone
from tests.st.wse.host_build_graph.dsv41.operators.c1_reuse_fa.program import build_program

from .application import cases, example, final_checks

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture(scope="module")
def c1_profile(tmp_path_factory):
    profile = build_profile(L25_CONFIG, tmp_path_factory.mktemp("c1_runtime30"))
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    try:
        yield profile
    finally:
        RuntimeBuilder._LIB_DIR = previous


@pytest.mark.parametrize("case", cases)
def test_c1_reuse_fa(case, tmp_path, st_platform, st_device_ids, c1_profile, monkeypatch):
    assert st_platform == "wsesim"
    assert c1_profile["hardware"]["core_count"] == 30
    assert c1_profile["hardware"]["pe_per_core"] == 4
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    device_ids = tuple(st_device_ids)
    program = build_program(tmp_path / "build")
    worker = Worker(level=3, platform=st_platform, runtime="host_build_graph", device_ids=device_ids, num_sub_workers=0)
    observed, evidence = {}, {}
    try:
        handles = program.register(worker)
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            deployment = prepare_standalone(worker, inputs, device_ids=device_ids)
            config = CallConfig()
            config.output_prefix = str(tmp_path / "run")

            def launch(orch, _args, _config):
                deployment.launch(orch, handles, config)

            worker.submit(launch).wait(timeout=600)
            views = {}
            for token in range(8):
                for half in range(2):
                    owner = 30 * (token // 2) + 3 * (token % 2) + half
                    staging = worker.create_buffer(32 * 512 * 2)
                    try:
                        worker.copy_from(staging, deployment.output_addresses[token, half])
                        bits = np.frombuffer(staging.shm.buf, dtype="<u2").copy()
                        views[owner] = (bits.astype("<u4") << 16).view("<f4").reshape(32, 512)
                    finally:
                        worker.release_buffer(staging)
            observed["attention"] = views
            evidence.update(deployment.ledger)
            actual = np.stack([views[owner] for owner in sorted(views)])
            evidence["output_owners"] = sorted(views)
            evidence["output_sha256"] = hashlib.sha256(actual.tobytes()).hexdigest()
            np.save(tmp_path / "attention.npy", actual, allow_pickle=False)
            return dict(attention=actual)

        def compare(actual, expected=None, *, atol=0, rtol=0, max_nrms=None, final_check=None):
            if final_check is not None:
                errors, elements = final_checks[final_check](case, observed)
                evidence[final_check] = dict(errors=errors, elements=elements)
                assert not errors, "\n".join(errors)
                return
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            per_owner = []
            for value, reference in zip(actual, expected, strict=True):
                error = np.linalg.norm(value.astype("f8") - reference.astype("f8"))
                norm = np.linalg.norm(reference.astype("f8"))
                nrms = error / norm if norm else (float("inf") if error else 0.0)
                if max_nrms is not None:
                    assert nrms <= max_nrms
                per_owner.append(float(nrms))
            evidence["per_owner_nrms"] = per_owner

        example(case, run, compare)
        (tmp_path / "result.json").write_text(json.dumps(dict(case=case, passed=True, **evidence), indent=2) + "\n")
    finally:
        worker.close()
