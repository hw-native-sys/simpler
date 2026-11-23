#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Onboard default automatic admission through public Worker.submit."""

from simpler_setup import SceneTestCase, scene_test
from tests.st.automatic_admission_support import (
    AutomaticAdmissionScene,
    AutomaticDeviceDemandScene,
    AutomaticOutstandingCloseScene,
    AutomaticTwoEndpointScene,
    callable_spec,
)


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestAutomaticAdmission(AutomaticAdmissionScene):
    CALLABLE = callable_spec("a5", "tensormap_and_ringbuffer")
    CASES = [
        {
            "name": "automatic_admission",
            "platforms": ["a5"],
            "manual": ["a5"],
            "config": {"device_count": 1, "num_sub_workers": 1},
            "params": {},
        }
    ]

    def test_terminal_close_after_direct_l2(self, request, st_platform, device_pool, _l2_worker_pool, _l2_poisoned):
        with _l2_worker_pool.isolated(st_platform, self._st_runtime, device_pool, _l2_poisoned) as l2_worker:
            l2_dev = l2_worker._st_device_id
        # isolated() appends l2_dev to the tail of device_pool; hold any preceding
        # IDs until st_worker allocates so L3 exercises the same card as direct L2.
        held = []
        try:
            while True:
                got = device_pool.allocate(1)
                if not got:
                    raise AssertionError(f"device {l2_dev} missing from device_pool after isolated() exit")
                if got[0] == l2_dev:
                    device_pool.release(got)
                    break
                held.extend(got)
            # Construct L3 only after the direct L2 context has closed.
            worker = request.getfixturevalue("st_worker")
        finally:
            if held:
                device_pool.release(held)
        assert worker._st_device_id == l2_dev
        assert worker._exec_chip
        self.test_run(st_platform, worker)


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestAutomaticDeviceDemand(AutomaticDeviceDemandScene):
    CALLABLE = callable_spec("a5", "tensormap_and_ringbuffer")
    CASES = [
        {
            "name": "automatic_devicedemand",
            "platforms": ["a5"],
            "manual": ["a5"],
            "config": {"device_count": 1, "num_sub_workers": 1},
            "params": {},
        }
    ]


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestAutomaticOutstandingClose(AutomaticOutstandingCloseScene):
    CALLABLE = callable_spec("a5", "tensormap_and_ringbuffer")
    CASES = [
        {
            "name": "automatic_outstandingclose",
            "platforms": ["a5"],
            "manual": ["a5"],
            "config": {"device_count": 1, "num_sub_workers": 1},
            "params": {},
        }
    ]


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestAutomaticTwoEndpointFold(AutomaticTwoEndpointScene):
    CALLABLE = callable_spec("a5", "tensormap_and_ringbuffer")
    CASES = [
        {
            "name": "automatic_twoendpointfold",
            "platforms": ["a5"],
            "manual": True,
            "config": {"device_count": 2, "num_sub_workers": 1},
            "params": {},
        }
    ]


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
