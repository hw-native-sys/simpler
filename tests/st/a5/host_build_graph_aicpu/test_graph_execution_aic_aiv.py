#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run recorded AIC/AIV Graphs with the optimized A5 AICPU scheduler."""

from copy import deepcopy

from simpler_setup import scene_test
from tests.st.a5.host_build_graph.graph_execution.test_graph_execution_aic_aiv import (
    TestGraphExecutionAicAivHostBuildGraphA5 as _GraphExecution,
)


@scene_test(level=2, runtime="host_build_graph_aicpu")
class TestGraphExecutionAicpu(_GraphExecution):
    CALLABLE = deepcopy(_GraphExecution.CALLABLE)
    CASES = [{"name": "record_then_replay_aic_aiv", "platforms": ["a5sim", "a5"], "manual": ["a5"], "params": {}}]

    def test_run(self, st_platform, st_worker, request):
        before = st_worker.scheduler_mode_publish_count
        super().test_run(st_platform, st_worker, request)
        assert st_worker.scheduler_mode_publish_count > before
        assert st_worker.scheduler_runtime_mode == 3  # AICPU, recorded Graph
