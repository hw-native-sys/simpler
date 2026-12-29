# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host checks for physical placement and Scan workspace capacity."""

from ...common.topology import DEVICE_CORES

CAPACITY = {128: 31232, 1024: 40448, 8192: 112128, 16384: 194048}


def unpack(words, count):
    assert len(words) == (count + 7) // 8
    result = []
    for i, word in enumerate(words):
        live = min(8, max(0, count - 8 * i))
        assert int(word) >> (8 * live) == 0
        result.extend((int(word) >> (8 * j)) & 0xFF for j in range(live))
    assert len(result) == len(set(result)) == count and max(result) < DEVICE_CORES
    return tuple(result)


def _placement_cost(scan, sites, *, pinned):
    """Enumerate each merger and its local stripe. The largest remaining stripes get the free K/S slots."""
    local = set(range(8)) if scan["root"].child == 0 else set()
    root = scan["root"].core
    rows = [p[2] for p in scan["parts"]]
    takes = [p[3] for p in scan["parts"]]

    def fixed(m, s):
        return 6 * (sum(takes) - takes[s]) + 4 * (scan["count"] + 1) * (m != root)

    best = []
    for m in sites:
        room = len(local.intersection(sites) - {m})
        for s, n in enumerate(rows):
            if pinned:
                if sites[s] == m:
                    charged = sum(n for x, n in zip(sites, rows, strict=True) if x not in local)
                    best.append(fixed(m, s) + 68 * charged)
                continue
            other = sorted(rows[:s] + rows[s + 1 :], reverse=True)
            remote = n * (m not in local) + sum(other[room:])
            best.append(fixed(m, s) + 68 * remote)
    m = scan["merge"].core
    moved = sum(n for x, n in zip(sites, rows, strict=True) if x not in local)
    cost = fixed(m, sites.index(m)) + 68 * moved
    assert cost == min(best)
    return cost
