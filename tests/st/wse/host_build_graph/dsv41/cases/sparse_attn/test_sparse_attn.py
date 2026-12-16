# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The three original sparse-attention cases on the native four-Device topology."""

import json

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.deploy import prepare_standalone
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.program import build_program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from .application import cases, example, final_checks

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def sparse_attn_profile(dsv41_profile):
    return dsv41_profile


@pytest.mark.parametrize("case", cases)
def test_sparse_attn(request, case, tmp_path, st_platform, st_device_ids, sparse_attn_profile):
    assert st_platform == "wsesim"
    assert sparse_attn_profile["hardware"]["core_count"] == 30
    assert sparse_attn_profile["hardware"]["pe_per_core"] == 4
    device_ids = tuple(st_device_ids)
    program = build_program(tmp_path / "build", chained=False)
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handle = worker.register(program)
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            deployment = prepare_standalone(worker, inputs, device_ids=device_ids)
            config = CallConfig()
            config.enable_chip_swimlane = requested_chip_level(request)
            config.output_prefix = str(tmp_path / "run")

            def launch(orch, _args, _config):
                deployment.launch(orch, handle, config)

            worker.submit(launch).wait(timeout=600)
            output = []
            for token in range(8):
                for half in range(2):
                    staging = worker.create_buffer(32 * 512 * 2)
                    try:
                        worker.copy_from(staging, deployment.output_addresses[token, half])
                        bits = np.frombuffer(staging.shm.buf, dtype="<u2").copy()
                        output.append((bits.astype("<u4") << 16).view("<f4").reshape(32, 512))
                    finally:
                        worker.release_buffer(staging)
            actual = np.stack(output)
            (tmp_path / "result.json").write_text(
                json.dumps(dict(case=case, shape=list(actual.shape), active_cores_per_device=20))
            )
            return {"attention": actual}

        def compare(actual, *, final_check):
            views = {"attention": {group[0]: value for group, value in zip(FA_GROUPS, actual, strict=True)}}
            errors, count = final_checks[final_check](case, views)
            (tmp_path / "checks.json").write_text(
                json.dumps(dict(output="attention", check=final_check, elements=count, errors=errors), indent=2) + "\n"
            )
            assert not errors, "\n".join(errors)

        example(case, run, compare)
    finally:
        worker.close()
