#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware coverage of retained Host-source A5 domains and Device-domain coexistence."""

import pytest

from examples.a5.tensormap_and_ringbuffer.host_comm_domain.host_comm_callable import GATHER, RUNTIME
from simpler_setup import SceneTestCase, SceneTestLevel, scene_level, scene_test


@pytest.mark.requires_capability("host_urma_read")
@scene_test(level=3, runtime=RUNTIME)
class TestHostCommDomain(SceneTestCase):
    CALLABLE = {"callables": [GATHER]}
    CASES = [{"name": "host_comm_domain", "platforms": ["a5"], "manual": ["a5"], "config": {"device_count": 2}}]

    @pytest.mark.device_count(2)
    @pytest.mark.parametrize(
        "staged,borrow", [(False, False), (True, False), (False, True)], ids=["serial", "staged", "borrowed"]
    )
    @pytest.mark.parametrize("aiv_blocks", [1, 4], ids=["single_aiv", "multi_aiv"])
    def test_run(self, st_platform, st_device_ids, staged, borrow, aiv_blocks, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("Host communication domain case was not selected")
        devices = tuple(map(int, st_device_ids))
        assert len(devices) == len(set(devices)) == 2, f"expected two distinct devices, got {devices}"
        from .run import run_gathers  # noqa: PLC0415 -- only the transfer path needs the worker

        compiled = self._compile_l3_callables(st_platform)["gather"]
        run_gathers(
            devices, compiled=compiled, staged=staged, aiv_blocks=aiv_blocks, runtime=self._st_runtime, borrow=borrow
        )


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a5"])
@pytest.mark.runtime(RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.manual(["a5"])
@pytest.mark.direct_mpi
@pytest.mark.requires_capability("host_urma_read")
@pytest.mark.parametrize("borrow", [False, True], ids=["allocated", "borrowed"])
def test_mpi_host_urma(st_platform, st_device_ids, require_mpi, borrow):
    require_mpi(native=True, default_mpich=True)
    run_mpi_host_urma(TestHostCommDomain, st_platform, st_device_ids, borrow=borrow)


def run_mpi_host_urma(scene, st_platform, st_device_ids, *, borrow=False):
    from .run import run_gathers  # noqa: PLC0415

    devices = tuple(map(int, st_device_ids))
    compiled = scene._compile_l3_callables(st_platform)["gather"]
    run_gathers(
        devices,
        compiled=compiled,
        staged=False,
        aiv_blocks=1,
        runtime=scene._st_runtime,
        transport="mpi",
        borrow=borrow,
    )
