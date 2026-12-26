# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify L2 placement requests and the physical partition of its static transfers."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import Segment, match_uploads, reconcile
from tests.st.wse.host_build_graph.dsv41.common.topology import FA_GROUPS, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.kernels.orchestration.deploy import plan_layout
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.program import deploy
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.single_device import deploy_device

OPTIONS = {"index_ratio": 2, "index_start": 1}
DEFAULT = tuple(physical_core_id(i) for i in range(120))
Q = (143, *DEFAULT[1:])
ATTENTION = tuple(DEFAULT[(7 * i + 13) % 120] for i in range(120))


@pytest.mark.parametrize(
    "request_layout, scan, attention",
    [
        ({}, None, None),
        ({"wo_input": Q}, None, None),
        ({"q": Q}, Q, None),
        ({"scan": Q}, Q, None),
        ({"attention": ATTENTION}, None, ATTENTION),
        ({"q": Q, "scan": Q, "attention": ATTENTION}, Q, ATTENTION),
    ],
)
def test_only_requested_roles_constrain_the_physical_domain(request_layout, scan, attention):
    plan = plan_layout(OPTIONS, request_layout)
    expected_slots = tuple(tuple((0, (scan or DEFAULT)[owner]) for owner in group) for group in LI_GROUPS)
    expected_receivers = tuple(
        tuple((attention or DEFAULT)[owner] for group in FA_GROUPS[4 * panel : 4 * panel + 4] for owner in group)
        for panel in range(4)
    )
    assert plan.q_placement == scan
    assert plan.receiver_core_ids == attention
    assert plan.slots == expected_slots
    assert plan.receivers == expected_receivers
    assert plan.fixed_receivers == (attention is not None)
    assert all(set(sites) == set(slots) for sites, slots in zip(plan.sites, plan.slots, strict=True))
    if scan is not None:
        assert plan.sites == plan.slots


def test_conflicting_requests_do_not_create_exclusions():
    with pytest.raises(ValueError, match="explicit Scan placement differs"):
        plan_layout(OPTIONS, {"q": Q, "scan": ATTENTION})
    for stage in ("q", "scan", "attention"):
        with pytest.raises(ValueError, match=f"{stage} requires explicit placement rows"):
            plan_layout(OPTIONS, {stage: None})
    with pytest.raises(ValueError, match="120 distinct physical Core IDs"):
        plan_layout(OPTIONS, {"q": (1, *DEFAULT[1:])})


@pytest.fixture
def cross_region_scan_placement():
    owners = list(DEFAULT)
    for token, group in enumerate(LI_GROUPS):
        peer = LI_GROUPS[(token + 2) % len(LI_GROUPS)]
        owners[group[0]] = DEFAULT[peer[0]]
    return owners


def test_scan_rejects_ninth_cross_region_group_before_touching_worker(cross_region_scan_placement):
    inputs = {"options": OPTIONS, "index": {"history": ((), ())}}
    with pytest.raises(ValueError, match="K138 needs 9 cross-region Group slots, capacity 8"):
        deploy(object(), inputs, built=None, build_dir=None, stage_placements={"scan": cross_region_scan_placement})


def test_full_scan_checks_all_four_pe_groups_before_allocating(cross_region_scan_placement):
    class WorkerWithoutMemory:
        level = 2

    with pytest.raises(ValueError, match="K138 needs 32 cross-region Group slots, capacity 8"):
        deploy_device(
            WorkerWithoutMemory(), {}, mode=RetrievalMode.C1, device_id=0, core_ids=cross_region_scan_placement
        )


def _transfer(offset, data, owner="fa"):
    return Segment(data, op="h2d", core="6/6", memory="sram", offset=offset, nbytes=len(data), owner=owner, worker=1)


@pytest.mark.parametrize(
    "parts, calls",
    [
        ([(128, b"abcd"), (132, b"1234")], {"input": 1, "metadata": 1}),
        ([(128, b"ab"), (130, b"cd"), (132, b"1234")], {"input": 2, "metadata": 1}),
        ([(128, b"abcd1234")], {"packed": 1}),
        ([(128, b"ab"), (130, b"cd12"), (134, b"34")], {"input": 1, "metadata": 1, "packed": 1}),
    ],
)
def test_logical_initializers_and_physical_transfers_share_exact_bytes(parts, calls):
    stable = [_transfer(128, b"abcd"), _transfer(132, b"1234")]
    ordinary = _transfer(64, b"X", "front")
    actual = [_transfer(*part) for part in parts]
    match_uploads([ordinary, *actual], [ordinary, *stable], edge_owners={"fa"})
    regions = {"6/6": [(128, 4, "input"), (132, 4, "metadata")]}
    result = reconcile(actual, regions, stable, [], expected_writes=[])
    assert result == {"calls": calls, "nbytes": {"input": 4, "metadata": 4}}


@pytest.mark.parametrize(
    "parts, error",
    [
        ([(128, b"abc"), (132, b"1234")], "coverage"),
        ([(128, b"abcd"), (128, b"abcd")], "coverage"),
        ([(128, b"abcd123")], "coverage"),
        ([(128, b"abcd1234X")], "unexpected upload"),
        ([(128, b"abcd1234"), (136, b"")], "empty"),
        ([(132, b"1234"), (128, b"abcd")], "coverage"),
        ([(129, b"abcd1234")], "coverage"),
        ([(128, b"ab"), (130, b"cd1234", "old")], "allocation generation"),
        ([(128, b"ab"), (130, b"cD1234")], "static bytes changed"),
        ([(128, b"abcd123X")], "static bytes changed"),
    ],
)
def test_ordered_initialization_rejects_a_faulty_partition(parts, error):
    planned = [_transfer(128, b"abcd"), _transfer(132, b"1234")]
    match_uploads(planned, planned, edge_owners={"fa"})
    with pytest.raises(ValueError, match=error):
        match_uploads([_transfer(*p) for p in parts], planned, edge_owners={"fa"})


def test_only_edge_allocations_can_change_transfer_boundaries():
    planned = [_transfer(128, b"abcd"), _transfer(132, b"1234", "front")]
    match_uploads(planned, planned, edge_owners={"fa"})
    with pytest.raises(ValueError, match="allocation generation"):
        match_uploads([_transfer(128, b"abcd1234")], planned, edge_owners={"fa"})
    with pytest.raises(ValueError, match="ordinary SRAM initializer"):
        split = [planned[0], _transfer(132, b"12", "front"), _transfer(134, b"34", "front")]
        match_uploads(split, planned, edge_owners={"fa"})
    with pytest.raises(ValueError, match="unavailable bytes"):
        match_uploads([_transfer(128, b"ab"), _transfer(130, b"cd")], [dict(planned[0])], edge_owners={"fa"})


@pytest.mark.parametrize("field, value, error", [("worker", 2, "allocation generation"), ("core", "6/7", "coverage")])
def test_equal_split_bytes_must_reach_the_original_worker_and_core(field, value, error):
    planned = [_transfer(8256, bytes(8192))]
    split = [_transfer(8256, bytes(4096)), _transfer(12352, bytes(4096))]
    match_uploads(split, planned, edge_owners={"fa"})
    split[1][field] = value
    with pytest.raises(ValueError, match=error):
        match_uploads(split, planned, edge_owners={"fa"})
