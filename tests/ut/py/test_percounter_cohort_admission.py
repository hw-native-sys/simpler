#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A pure cohort may use explicit sync-start while retaining ordinary admission checks."""

import pytest

from tools.benchmarks.percounter_admission import analyze_rank, ordinary_submissions


@pytest.mark.parametrize(("role", "slots"), [("aic", [3, -1, -1]), ("aiv", [-1, 3, -1])])
def test_pure_cohort_submit(role, slots):
    source = f"CoreTaskArgs args; args.launch_spec.set_require_sync_start(true); rt_submit_{role}_task(3, args);"
    assert ordinary_submissions(source)[3] == [(role, None)]
    assert ordinary_submissions(source.replace("true", "unknown"))[3][0][1]
    task = {"task_id": 0, "args": [], "kernel_ids": slots, "sync_start": True}
    graph = {"tasks": [task], "edges": [], "tensors": []}

    def reason(evidence=None):
        return analyze_rank(graph, {3: ("op", role)}, {3: evidence})[0][0]

    assert reason() is None
    assert reason("unknown-call") == "unknown-call"
    task["may_defer"] = True
    assert reason() == "special-launch"
