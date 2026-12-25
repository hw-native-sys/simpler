# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Sparse attention on four Devices, including a remapped run with bounded SRAM."""

import json
import os
import uuid
from contextlib import ExitStack

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import invoke, measure_initialization
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.layout import QUERY
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import golden
from .application import cases, example, final_checks
from .audit import check

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.fixture
def sparse_attn_profile(dsv41_profile):
    return dsv41_profile


@pytest.mark.parametrize(
    "case, remap",
    [pytest.param(name, False, id=name) for name in cases] + [pytest.param("hybrid640", True, id="remapped")],
)
def test_sparse_attn(request, case, remap, tmp_path, st_platform, st_device_ids, sparse_attn_profile, monkeypatch):
    assert st_platform == "wsesim"
    if remap:
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
            monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
            monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    assert sparse_attn_profile["hardware"]["core_count"] == 30
    assert sparse_attn_profile["hardware"]["pe_per_core"] == 4
    device_ids = tuple(st_device_ids)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    with ExitStack() as cleanup:
        cleanup.callback(worker.close)
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)
            if remap:
                # Leave only the final 326 KiB for the attention frame and its static inputs.
                prefix = memory.get_base_addr(coreid=0).nbytes - 326 * 1024
                reserved = memory.alloc_local(range(30), shape=(prefix,), dtype=DataType.UINT8)
                cleanup.callback(memory.free_local, reserved)

        handle = worker.register(program.build_program(tmp_path / "build"))

        invocations = iter(("original", "changed"))

        def run(inputs):
            if remap:
                owners = tuple(30 * c + (29 - 7 * b + c) % 30 for c in range(4) for b in range(30))
                inputs = dict(inputs, scope_owners=owners)
            version = next(invocations)
            with measure_initialization(tmp_path / f"prepare-{version}", pool=False):
                deployment = program.prepare(worker, inputs, device_ids=device_ids)
            if remap:
                for endpoint, group in zip(deployment.output_endpoints, FA_GROUPS, strict=True):
                    assert (endpoint.child, endpoint.core) == divmod(owners[group[0]], 30)
            config = CallConfig()
            config.enable_chip_swimlane = requested_chip_level(request)
            config.output_prefix = str(tmp_path / version)

            # The last block consumes the final 32 heads, including the end of the complete Host tensor.
            query = deployment["allocations"][-1][-1] + QUERY
            submitted = invoke(
                worker,
                lambda: program.launch(worker, handle, deployment, config),
                config,
                device_ids,
                (134,),
                timeout=600,
            )
            check(deployment, submitted)
            staging = worker.create_buffer(65536)
            try:
                worker.copy_from(staging, query)
                packed = np.frombuffer(staging.host_view(), dtype="<u2").copy().reshape(4, 16, 512)
                expected = inputs["q"].data[-1, 32:].reshape(4, 8, 512)
                np.testing.assert_array_equal((packed[:, :8].astype("<u4") << 16).view("<f4"), expected)
                assert not packed[:, 8:].any()
            finally:
                worker.release_buffer(staging)
            output = []
            assert len(deployment.output_endpoints) == len(FA_GROUPS)
            for endpoint in deployment.output_endpoints:
                assert endpoint.nbytes == 32 * 512 * 2
                staging = worker.create_buffer(endpoint.nbytes)
                try:
                    worker.copy_from(staging, endpoint.address)
                    bits = np.frombuffer(staging.host_view(), dtype="<u2").copy()
                    output.append((bits.astype("<u4") << 16).view("<f4").reshape(32, 512))
                finally:
                    worker.release_buffer(staging)
            actual = np.stack(output)
            (tmp_path / "result.json").write_text(
                json.dumps(dict(case=case, shape=list(actual.shape), active_cores_per_device=20))
            )
            deployment["batch"].close()
            return {"attention": actual}

        def compare(actual, *, final_check):
            views = {"attention": {group[0]: value for group, value in zip(FA_GROUPS, actual, strict=True)}}
            errors, count = final_checks[final_check](case, views)
            (tmp_path / "checks.json").write_text(
                json.dumps(dict(output="attention", check=final_check, elements=count, errors=errors), indent=2) + "\n"
            )
            assert not errors, "\n".join(errors)

        example(case, run, compare)
        changed = golden.make_inputs(case)
        changed["q"].data *= -1
        changed["window_slots"].data[:, ::3] = -1
        if case == "hybrid640":
            # Empty interior shards still contribute to every panel alongside live neighbors.
            changed["window_slots"].data[0, 32:64] = -1
            changed["cache_ids"].data[1, 64:96] = -1
        reference = golden.reference(changed)["attention"]
        actual = run(changed)["attention"]
        tolerance = None if case == "rounding_sink" else golden.SPARSE_ATTN
        verdict = golden.measure(actual, reference, tolerance)
        assert verdict["passed"], verdict
        worker.unregister(handle)
