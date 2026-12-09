#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the same four-task vector DAG with the optimized A5 AICPU scheduler."""

from copy import deepcopy

from simpler_setup import scene_test
from tests.st.a5.host_build_graph.vector_example.test_vector_example import (
    TestVectorExampleHostBuildGraphA5 as _VectorExample,
)


@scene_test(level=2, runtime="host_build_graph_aicpu")
class TestVectorExampleAicpu(_VectorExample):
    SCHEDULER_MODE = 4  # AICPU, ordinary graph
    CALLABLE = deepcopy(_VectorExample.CALLABLE)
    CASES = [{"name": "default", "platforms": ["a5sim", "a5"], "manual": ["a5"], "params": {}}]
