# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent geometric and byte-order checks for the Scan and attention layouts."""

from itertools import combinations

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.common.topology import region_owner
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration import layout
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.deploy import compact_rows


def _sites():
    return {(t, s): (t // 2, 3 * (t % 2) + 6 * (s % 5) + s // 5) for t in range(8) for s in range(15)}


@pytest.mark.parametrize("visible", [1, 9, 16, 513, 16401, 131072])
def test_full_scan_sites_keep_one_joint_assignment(visible):
    fragments = layout.partition(visible)
    slots = tuple(_sites()[0, s] for s in range(15))
    replicas = {(0, k) for k in (0, 1, 2, 6, 7, 8, 13, 24)}
    actual = layout.full_sites(slots, fragments, replicas)
    assert set(slots) == set(actual)
    blocks = (visible + 7) // 8
    spans = [range(s * blocks // 15, (s + 1) * blocks // 15) for s in range(15)]
    rows = [sum(min(8, visible - 8 * j) for j in span) for span in spans]
    packets = [6 * (min(512, n) + len(span)) for n, span in zip(rows, spans, strict=True)]
    cost = sum(
        68 * n * (x not in replicas) + (x != slots[0]) * p for x, n, p in zip(actual, rows, packets, strict=True)
    )
    # A root slot can also save a replica read. Other replicas may serve any remaining score stripe.
    candidates = []
    for root in range(15):
        others = set(range(15)) - {root}
        for local in combinations(others, len(replicas) - 1):
            candidates.append(68 * sum(rows[i] for i in others.difference(local)) + sum(packets) - packets[root])
    assert cost == min(candidates)


@pytest.mark.parametrize("start,ratio", [(8, 1), (1, 2), (16401, 1), (513, 2), (131064, 1), (131064, 2)])
def test_host_replicas_match_eight_largest_joint_consumers(start, ratio):
    mapping = _sites()
    assigned = layout.host_cache_sites(dict(start=start, ratio=ratio), mapping, headers={})
    assert len(set(assigned)) == 8
    rows = []
    local = []
    for t in range(8):
        n = (start + t + 1) // ratio
        fragments = layout.partition(n)
        slots = tuple(mapping[t, s] for s in range(15))
        if ratio == 1:
            selected = layout.full_sites(slots, fragments, set(assigned))
        else:
            selected, _ = layout.choose_sites(slots, fragments, set(assigned), pinned=False)
        for site, f in zip(selected, fragments, strict=True):
            rows.append(f.rows)
            if site in assigned:
                local.append(f.rows)
    assert sorted(local) == sorted(rows)[-8:]


@pytest.mark.parametrize("visible", [1, 7, 8, 9, 16, 17, 111, 112, 113, 120, 121, 512, 513, 16401, 131072])
def test_rescan_all_candidate_counts_fit_their_own_packets(visible):
    limit = min(2048, (visible + 7) // 8)
    maxima = [0] * 15
    for n in range(limit + 1):
        for s in range(15):
            first, end = n * s // 15, n * (s + 1) // 15
            maxima[s] = max(maxima[s], min(visible, 8 * (end - first)))
    parts = layout.partition(visible, rescan=True)
    assert [f.rows for f in parts] == maxima
    if 9 <= visible <= 16:
        assert [s for s, f in enumerate(parts) if f.rows] == [7, 14]
        assert parts[0].take == 0 and parts[14].take == 8


@pytest.mark.parametrize("start", [8, 513, 16401, 131064])
def test_host_rescan_replicas_follow_live_order_including_partial_block(start):
    mapping = _sites()
    rows = {}
    headers = {}
    for token in range(8):
        visible = start + token + 1
        n = 0 if token == 0 else min((visible + 7) // 8, 2048)
        tail = (visible - 1) // 8
        ids = list(range(tail, tail - n, -1))
        order = ids[token:] + ids[:token]
        root = region_owner(token // 2, 3 * (token % 2))
        headers[root] = np.asarray([[n, *order]], "<i4")
        for s in range(15):
            stripe = order[n * s // 15 : n * (s + 1) // 15]
            expected = sum(min(8, visible - 8 * block) for block in stripe)
            assert layout._candidate_rows(visible, s, headers[root][0]) == expected
            rows[mapping[token, s]] = expected
    inputs = dict(start=start, ratio=1, cand_pool=headers)
    assigned = layout.host_cache_sites(inputs, mapping, headers=headers)
    assert len(set(assigned)) == 8
    assert sorted(rows[x] for x in assigned) == sorted(rows.values())[-8:]
    assert not set(assigned).intersection(mapping[0, s] for s in range(15))


def test_compact_window_keeps_holes_and_repeated_slots():
    slots = np.asarray([255, -1, 16, 255, 23, 16], "<i4")
    positions, rows = compact_rows(slots)
    np.testing.assert_array_equal(positions, [0, -1, 1, 0, 2, 1])
    np.testing.assert_array_equal(rows, [255, 16, 23])
    restored = positions.copy()
    restored[positions >= 0] = rows[positions[positions >= 0]]
    np.testing.assert_array_equal(restored, slots)
    holes, empty = compact_rows([-1] * 128)
    assert empty.size == 0 and np.all(holes == -1)
