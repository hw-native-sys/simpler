#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check deferred completion of an AICPU-scheduled task with a pending counter."""

from copy import deepcopy

from simpler_setup import SceneTestCase, scene_test
from tests.st.a5.host_build_graph.defer_wait_progress.test_defer_wait_progress import (
    TestDeferWaitProgress as _Progress,
)


@scene_test(level=2, runtime="host_build_graph_aicpu")
class TestAicpuDeferWait(SceneTestCase):
    CALLABLE = deepcopy(_Progress.CALLABLE)
    CASES = [
        {
            "name": "negative_signal",
            "platforms": ["a5sim", "a5"],
            "manual": ["a5"],
            "params": {"delta": 1, "initial": -1},
        }
    ]
    RTOL = ATOL = 0
    generate_args = _Progress.generate_args
    compute_golden = _Progress.compute_golden
