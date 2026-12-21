#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Admission depends on every active role of this particular MIX shape."""

import pytest

from tools.benchmarks.percounter_admission import analyze, ordinary_submissions


@pytest.mark.parametrize("shape", [(1, 2, 2), (1, 2, -1), (1, -1, 2), (-1, 2, 2)])
def test_mix_checks_every_active_role(shape):
    source = "CoreTaskArgs args; MixedKernels mix = {" + ",".join(map(str, shape)) + "}; rt_submit_task(mix, args);"
    graph = {"tasks": [{"task_id": 0, "kernel_ids": shape, "args": []}], "edges": [], "tensors": []}
    catalog = {1: ("cube", "aic"), 2: ("vector", "aiv")}
    ir = {f"ptoas/{name}.pto": f"func.func @{name}(%n: i32) {{\nreturn\n}}" for name, _ in catalog.values()}
    wrappers = {
        (role, name): f"void kernel_entry(__gm__ int64_t* args) {{\nint32_t n = get_block_idx(args);\n{name}(n);\n}}"
        for name, role in catalog.values()
    }

    wrappers["aiv", "vector"] = wrappers["aiv", "vector"].replace("get_block_idx", "get_sub_block_id")

    def reason(src=source):
        return analyze([graph], catalog, ordinary_submissions(src), ir, wrappers)[0][0]["reason"]

    ir["ptoas/group.pto"] = ir.pop("ptoas/vector.pto")
    assert reason() is None
    assert (
        reason(source.replace("rt_submit_task", "args.launch_spec.set_require_sync_start(true); rt_submit_task"))
        is None
    )
    assert reason(source.replace("rt_submit_task", "args.launch_spec.set_require_sync_start(unknown); rt_submit_task"))
    graph["tasks"][0]["sync_start"] = True
    assert reason() is None
    graph["tasks"][0]["sync_start"] = False
    del ir["ptoas/group.pto"]
    assert reason() == "missing-implementation-ir"
