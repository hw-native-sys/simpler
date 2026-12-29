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

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.engram import application as engram_case
from tests.st.wse.host_build_graph.dsv41.cases.engram.runner import check_directories
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, interleaved_owner, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.engram import program as engram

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


@pytest.mark.parametrize("case", engram_case.cases)
def test_whole_operator(worker, case, tmp_path, st_platform):
    def run(inputs):
        owners = (*range(1, CORES), 0) if case == "remapped" else None
        placement = None
        if owners is not None:
            placement = [physical_core_id(i) for i in range(CORES)]
            placement[30], placement[-1] = placement[-1], placement[30]
        binding = engram_case.deploy(worker, inputs, case=case, owners=owners, placement=placement)
        if binding.batch is not None:
            handle = worker.register(engram.build(st_platform, build_dir=tmp_path))
            binding.batch.wait(binding.launch(handle), timeout=300)
        try:
            check_directories(binding)
            observed = {
                name: np.stack(
                    [
                        read(
                            worker,
                            endpoint,
                            "bf16" if name in ("kv", "y", "low_amplitude_y") else "u1",
                            (1 if name.startswith("masked_y_") or name == "low_amplitude_y" else 8, -1),
                        )
                        for endpoint in endpoints
                    ]
                )
                for name, endpoints in binding.outputs.items()
            }
            if case == "remapped":
                cores = tuple(placement[interleaved_owner(owner)] for owner in owners[:80])
                assert tuple(y.core for y in binding.outputs["y"]) == cores and 119 in cores
            if binding.batch is not None:
                quiet = engram.deploy(
                    worker, inputs, owners=owners, placement=placement, arena_offset=8 << 20, lookup_outputs=False
                )
                try:
                    quiet.batch.wait(quiet.launch(handle), timeout=300)
                    check_directories(quiet)
                    assert tuple(quiet.outputs) == ("y",)
                    quiet_y = np.stack([read(worker, endpoint, "bf16", (8, -1)) for endpoint in quiet.outputs["y"]])
                    np.testing.assert_array_equal(quiet_y.view("<u4"), observed["y"].view("<u4"))
                finally:
                    quiet.batch.close()
            return observed
        finally:
            if binding.batch is not None:
                binding.batch.close()
                worker.unregister(handle)

    def compare(actual, expected, *, exact=False, atol=0, rtol=0, max_nrms=None):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if exact and actual.dtype == np.float32:
            np.testing.assert_array_equal(actual.view("<u4"), expected.view("<u4"))
            return
        if exact or max_nrms is None:
            np.testing.assert_array_equal(actual, expected)
            return
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
        for observed, reference in zip(actual, expected, strict=True):
            assert np.linalg.norm(observed - reference) <= max_nrms * np.linalg.norm(reference)

    engram_case.example(case, run, compare)
