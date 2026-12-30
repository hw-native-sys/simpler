# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the cost of a physical assignment including unused slots."""

_SCAN = "explicit scan_placement row in this invocation"
_Q = "explicit q placement row in LI_GROUPS stripe order in this invocation"
_ATTENTION = "explicit attention placement row in this invocation"


def validate(plan, *, requested=None, exclusion=None):
    """Find a dual certificate on all physical slots, including unused alternatives."""
    slots, rows = plan["slots"], plan["rows"]
    chosen = {r["chosen"] for r in rows}
    assert len(set(slots)) == len(slots)
    assert len(chosen) == len(rows) == len({r["shard"] for r in rows})
    assert chosen == set(plan["selected"]) <= set(slots)
    if requested is not None:
        assert len(requested) == len(rows) and tuple(requested) == tuple(r["chosen"] for r in rows), (
            "requested placement"
        )
        assert exclusion in (_SCAN, _Q, _ATTENTION)
    moves = []
    for row in rows:
        cost, current = row["cost"], row["chosen"]
        assert set(cost) == set(slots) and type(cost[current]) is int
        for other, size in cost.items():
            if requested is not None and other != current:
                assert size == exclusion, "missing or wrong requested exclusion"
                continue
            assert not isinstance(size, str), "exclusion without a corresponding placement request"
            assert type(size) is int and size >= 0
            moves.append((current, other, size - cost[current]))
    price = dict.fromkeys(slots, 0)
    for _ in slots:
        changed = False
        for src, dst, difference in moves:
            alternative = price[src] + difference
            if price[dst] > alternative:
                price[dst] = alternative
                changed = True
        if not changed:
            break
    else:
        raise AssertionError("a physical slot exchange lowers the selected cost")
    assert all(price[k] == 0 for k in set(slots) - chosen), "cheaper unused physical slot"
    achieved, bound = 0, sum(price.values())
    for row in rows:
        cost, site = row["cost"], row["chosen"]
        value = cost[site] - price[site]
        assert all(value + price[k] <= c for k, c in cost.items() if type(c) is int)
        bound += value
        achieved += cost[site]
    assert achieved == bound
    return dict(
        chosen_bytes=achieved, full_min=bound, selected_min=bound, excess_bytes=0, columns=len(slots), rows=len(rows)
    )
