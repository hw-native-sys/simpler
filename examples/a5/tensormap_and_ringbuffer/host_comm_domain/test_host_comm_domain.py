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

import subprocess
import sys
from pathlib import Path

import pytest
from simpler.task_interface import AddressSpace
from simpler.worker import Worker

from examples.a5.tensormap_and_ringbuffer.host_comm_domain.host_comm_callable import GATHER, RUNTIME
from simpler_setup import SceneTestCase, scene_test

# UB and HCCS both run the transfer checks. Only UB has been verified on hardware.
_PCIE_SKIP = "Cross-rank URMA reads of Host memory hit an ACK timeout with a PCIe Host-Device link"


@pytest.mark.platforms(["a5"])
@pytest.mark.runtime(RUNTIME)
@pytest.mark.device_count(2)
def test_host_urma_registration(st_platform, st_device_ids):
    from .run import _allocate  # noqa: PLC0415

    def register(orch, _args, _config):
        domain = _allocate(orch, "host")
        assert domain.memory_source == AddressSpace.HOST
        for rank in (0, 1):
            context = domain.local_context(rank)
            assert (context.domain_rank, context.domain_size) == (rank, 2)
            assert context.local_window_base
            assert domain.device_context(rank, workspace_engines=("urma",))

    devices = list(map(int, st_device_ids))
    assert len(devices) == len(set(devices)) == 2
    with Worker(level=3, platform=st_platform, runtime=RUNTIME, device_ids=devices, num_sub_workers=0) as worker:
        worker.init()
        worker.run(register)
        domain = worker.live_domains["engram_host"]
        domain.release()
        assert domain.freed and not worker.live_domains


@pytest.mark.coverage_skip(platforms=["a5"], reason=_PCIE_SKIP)
@scene_test(level=3, runtime=RUNTIME)
class TestHostCommDomain(SceneTestCase):
    CALLABLE = {"callables": [GATHER]}
    CASES = [{"name": "host_comm_domain", "platforms": ["a5"], "manual": True, "config": {"device_count": 2}}]

    @pytest.mark.device_count(2)
    @pytest.mark.parametrize("staged", [False, True], ids=["serial", "staged"])
    @pytest.mark.parametrize("aiv_blocks", [1, 4], ids=["single_aiv", "multi_aiv"])
    def test_run(self, st_platform, st_device_ids, staged, aiv_blocks, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("Host communication domain case was not selected")
        devices = tuple(map(int, st_device_ids))
        assert len(devices) == len(set(devices)) == 2, f"expected two distinct devices, got {devices}"
        # The L3 worker forks its children, so the pytest parent must stay free of ACL state.
        probe = subprocess.run(
            [sys.executable, Path(__file__).with_name("probe_host_link.py"), *map(str, devices)],
            timeout=30,
            check=False,
        )
        if probe.returncode == 77:
            pytest.skip(_PCIE_SKIP)
        probe.check_returncode()
        from .run import run  # noqa: PLC0415

        compiled = self._compile_l3_callables(st_platform)["gather"]
        run(devices, compiled=compiled, staged=staged, aiv_blocks=aiv_blocks)
