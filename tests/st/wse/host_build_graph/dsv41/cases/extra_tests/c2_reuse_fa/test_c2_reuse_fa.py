# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check C2 compressed-cache attention with resident selections and page readers."""

import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    FA_GROUPS,
    LI_GROUPS,
    physical_core_id,
    region_owner,
)
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_reuse_fa import application, golden
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.sparse_attn.reuse_audit import (
    check_precision,
    check_rebind,
    measure_initialization,
    run_reuse,
)
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program as attention

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    "case,remap",
    [
        *(pytest.param(case, False, id=case) for case in application.cases),
        pytest.param("fixed_batch", True, id="remapped"),
    ],
)
def test_c2_reuse_fa(case, remap, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    placement = None
    if remap or case == "full_640":
        placement = tuple(
            physical_core_id(region_owner(panel, (29 - 7 * local + panel) % 30))
            for panel in range(4)
            for local in range(30)
        )
    if case == "full_640":
        inputs = dict(inputs, roots=tuple(group[-1] for group in LI_GROUPS[2:] + LI_GROUPS[:2]))
    expected = golden.reference(inputs)["attention"]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with measure_initialization(tmp_path / "preparation", pool=True):
            binding = attention.prepare(worker, inputs, placement=placement, c2_reuse_mla=True)
        handle = worker.register(attention.build_device(binding, tmp_path / "build"))
        try:
            first = run_reuse(worker, binding, handle, inputs, placement)
            check_precision(first, expected)
            replay = run_reuse(worker, binding, handle, inputs, placement)
            assert first.tobytes() == replay.tobytes()
        finally:
            binding["batch"].close()
            worker.unregister(handle)
        assert not worker._fixed_allocations


def test_c2_reuse_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    check_rebind(
        golden.make_inputs("fixed_batch"),
        golden.reference,
        st_platform,
        st_device_ids[0],
        tmp_path,
        c2_reuse_mla=True,
    )


@pytest.mark.parametrize("extra_head", (False, True), ids=("eight-cross-groups", "nine-cross-groups"))
def test_c2_group_budget(extra_head, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs("full_640")
    placement = [physical_core_id(owner) for owner in range(CORES)]
    # Rotating lane 1 across regions for 4 tokens creates 4 crossing cache-pair Groups
    # and 4 crossing five-Core head Groups (8 cross-region slots total).
    owners = [FA_GROUPS[2 * token + 1][1] for token in range(4)]
    cores = [placement[owner] for owner in owners]
    for owner, core in zip(owners, cores[2:] + cores[:2], strict=True):
        placement[owner] = core
    if extra_head:
        # Moving lane 0 of token 4 half 1 to region 0 adds a 5th crossing head Group without
        # touching its cache-pair Group (9 cross-region slots total). The 120-Core die has no
        # spare Core, so trade places with an owner outside every FA Group.
        spare = next(owner for owner in range(30) if all(owner not in group for group in FA_GROUPS))
        placement[FA_GROUPS[9][0]], placement[spare] = placement[spare], placement[FA_GROUPS[9][0]]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        if extra_head:

            def reject(*args, **kwargs):
                pytest.fail("K134 uploaded or submitted before checking its Groups")

            monkeypatch.setattr(worker, "copy_to", reject)
            monkeypatch.setattr(worker, "_submit_locked", reject)
            with pytest.raises(ValueError, match="K134 needs 9 cross-region Group slots, capacity 8"):
                attention.prepare(worker, inputs, placement=placement, c2_reuse_mla=True)
            assert not worker._fixed_allocations
            return
        binding = attention.prepare(worker, inputs, placement=placement, c2_reuse_mla=True)
        handle = worker.register(attention.build_device(binding, tmp_path / "build"))
        try:
            result = run_reuse(worker, binding, handle, inputs, placement)
            check_precision(result, golden.reference(inputs)["attention"])
        finally:
            binding["batch"].close()
            worker.unregister(handle)
