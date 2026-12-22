# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check a unit-capacity role assignment against the full physical slot set."""

import json
import sys
from pathlib import Path


def _unique(values, label):
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f"{label} needs nonempty string IDs")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {label}")
    return set(values)


def _minimum(rows, columns):
    # Rectangular shortest augmenting path assignment with integer costs.
    n, m = len(rows), len(columns)
    if n > m:
        raise ValueError("insufficient slots")
    u, v = [0] * (n + 1), [0] * (m + 1)
    owner = [0] * (m + 1)
    for i in range(1, n + 1):
        owner[0] = i
        start = 0
        distance = [None] * (m + 1)
        parent = [0] * (m + 1)
        seen = set()
        while owner[start]:
            seen.add(start)
            r = owner[start]
            best = None
            for j, slot in enumerate(columns, 1):
                if j in seen:
                    continue
                cost = rows[r - 1][slot]
                if cost is not None:
                    candidate = cost - u[r] - v[j]
                    if distance[j] is None or candidate < distance[j]:
                        distance[j], parent[j] = candidate, start
                if distance[j] is not None and (best is None or distance[j] < best[0]):
                    best = distance[j], j
            if best is None:
                raise ValueError("no feasible assignment")
            delta, start = best
            for j in seen:
                u[owner[j]] += delta
                v[j] -= delta
            for j in range(1, m + 1):
                if j not in seen and distance[j] is not None:
                    distance[j] -= delta
        while start:
            owner[start] = owner[parent[start]]
            start = parent[start]
    return -v[0], {r - 1: columns[j - 1] for j, r in enumerate(owner) if j and r}


def check(plan):
    slots = _unique(plan["slots"], "slots")
    selected = _unique(plan["selected"], "selected")
    rows = plan["rows"]
    _unique([r["shard"] for r in rows], "shards")
    chosen = _unique([r["chosen"] for r in rows], "chosen")
    if not chosen <= selected <= slots:
        raise ValueError("assignment outside selected slots or physical universe")
    costs = []
    total = 0
    for row in rows:
        entries = row["cost"]
        if set(entries) != slots:
            raise ValueError("missing or extra physical slot")
        values = {}
        for slot, value in entries.items():
            if isinstance(value, str) and value.strip():
                values[slot] = None
            elif type(value) is int and value >= 0:
                values[slot] = value
            else:
                raise ValueError("use nonnegative bytes or an exclusion citation")
        cost = values[row["chosen"]]
        if cost is None:
            raise ValueError("chosen slot is excluded")
        total += cost
        costs.append(values)
    fixed, _ = _minimum(costs, plan["selected"])
    full, mapping = _minimum(costs, plan["slots"])
    return dict(
        chosen_bytes=total,
        selected_min=fixed,
        full_min=full,
        excess_bytes=total - full,
        witness={r["shard"]: mapping[i] for i, r in enumerate(rows)},
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(2)
    try:
        result = check(json.loads(Path(sys.argv[1]).read_text()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Invalid plan: {error}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(result, sort_keys=True))
    sys.exit(int(result["excess_bytes"] > 0))
