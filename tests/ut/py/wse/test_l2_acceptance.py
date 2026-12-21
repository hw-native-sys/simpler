# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify L2 placement requests and the physical partition of its static transfers."""

from types import SimpleNamespace

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.edge_placement import Domain
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import Segment, match_uploads, reconcile
from tests.st.wse.host_build_graph.dsv41.cases.common.scan_attention import _placement_cost
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.kernels.orchestration.deploy import plan_layout
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.paged import _assign

DEVICES = (6, 4, 7, 5)
Q = tuple(tuple((11 * i + 2 + c) % 30 for i in range(30)) for c in range(4))
STRIPES = (0, 6, 12, 18, 24, 1, 7, 13, 19, 25, 2, 8, 14, 20, 26)
SCAN = tuple(tuple(row[i + start] for start in (0, 3) for i in STRIPES) for row in Q)
ATTENTION = tuple(tuple((7 * i + 13 + 3 * c) % 30 for i in range(20)) for c in range(4))


def _domain(request):
    plan = plan_layout({"index_ratio": 2, "index_start": 1}, request or {})

    def endpoint(child, core):
        return SimpleNamespace(device_id=DEVICES[child], child=child, core=core)

    sources = {i: endpoint(*divmod(i, 30)) for i in range(120) if i % 6 not in (2, 5)}
    front = SimpleNamespace(outputs=dict(query=sources, window=sources))
    split = dict(endpoints={i: endpoint(0, i) for i in range(8)})
    records, outputs = {}, []
    binding = SimpleNamespace(
        device_ids=DEVICES,
        capture_prefix="",
        outputs=dict(index_cache=dict(split_k=split, split_s=split)),
        scan_producer=SimpleNamespace(index=SimpleNamespace(scan_inputs=dict(scan_q=records, scan_weights=records))),
        stages=dict(front=front, attention=SimpleNamespace(output_endpoints=outputs)),
    )
    domain = Domain(binding, {"attention": {"visible": [range(128)] * 8}}, request)
    for t, sites in enumerate(plan.sites):
        child, index = divmod(t, 2)
        n = (2 + t) // 2
        scan = dict(
            count=n,
            root=endpoint(*plan.slots[t][0]),
            merge=endpoint(*plan.merges[t]),
            parts=[(0, 0, 0, 0)] * 14 + [(0, 1, n, n)],
        )
        records[t, 14] = endpoint(*sites[14])
        receivers = plan.receivers[child][10 * index : 10 * (index + 1)]
        cores, roots, primary = _assign(
            t, {plan.slots[t][0], plan.merges[t]}, n, {(0, i) for i in range(4)}, receivers, fixed=plan.fixed_receivers
        )
        outputs.extend(endpoint(child, cores[5 * h + root]) for h, root in enumerate(roots))
        readers = {lane: cores[5 * half + lane] for lane, half in primary.items()}
        stripes = [core for _, core in sites]
        domain.add(t, scan, stripes, cores, readers)
        _placement_cost(scan, stripes, cores, domain.attention_request, readers, pinned=domain.scan_request is not None)
    return domain


@pytest.mark.parametrize(
    "placement, scan, attention",
    [
        (None, None, None),
        ({}, None, None),
        ({"wo_input": Q}, None, None),
        ({"q": Q}, SCAN, None),
        ({"scan": Q}, Q, None),
        ({"attention": ATTENTION}, None, ATTENTION),
        ({"q": Q, "scan": SCAN, "attention": ATTENTION}, SCAN, ATTENTION),
    ],
)
def test_only_requested_roles_constrain_the_physical_domain(placement, scan, attention):
    domain = _domain(placement)
    assert domain.scan_request == scan and domain.attention_request == attention
    result = domain.finish()
    for name, rows, fixed in (("score", domain.scan, scan), ("partial", domain.partial, attention)):
        assert result[name]["columns"] == 120 and result[name]["excess_bytes"] == 0
        for row in rows:
            assert sum(type(cost) is int for cost in row["cost"].values()) == (120 if fixed is None else 1)
    if scan is None and attention is None:
        assert result["score"]["full_min"] == 1224 and result["partial"]["full_min"] == 0


def test_q_pinning_cannot_follow_a_wrong_scan_or_a_false_exclusion():
    domain = _domain({"q": Q})
    domain.finish()
    row, other = domain.scan[:2]
    site = other["chosen"]
    reason = row["cost"][site]
    assert "explicit q placement" in reason
    row["cost"][site] = "explicit scan_placement row in this invocation"
    with pytest.raises(AssertionError, match="requested exclusion"):
        domain.finish()
    row["cost"][site] = reason
    row["chosen"], other["chosen"] = other["chosen"], row["chosen"]
    with pytest.raises(AssertionError, match="requested placement"):
        domain.finish()


def test_conflicting_requests_do_not_create_exclusions():
    inputs = {"attention": {"visible": [range(128)] * 8}}
    binding = SimpleNamespace(device_ids=DEVICES)
    with pytest.raises(AssertionError, match="conflicting Scan and Q"):
        Domain(binding, inputs, {"q": Q, "scan": Q})
    for stage in ("q", "scan", "attention"):
        with pytest.raises(ValueError, match=f"{stage} requires explicit placement rows"):
            Domain(binding, inputs, {stage: None})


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
