# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole source cases only; imports and collection never initialize a Worker."""

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.operators.gate import program


def collect(worker, binding):
    fields = program.output_bindings(worker, binding, observe_dispatch=True)
    cap = binding["capacity"]
    views = {
        "selected": {rank: read(worker, endpoint, "u1", (1, 24)) for rank, endpoint in enumerate(fields["selected"])},
        "weights": {rank: read(worker, endpoint, "<f4", (1, 6)) for rank, endpoint in enumerate(fields["weights"])},
    }
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        views[prefix + "slot_count"] = {
            rank: read(worker, endpoint, "u1", (1, 8))
            for rank, endpoint in zip(members, fields[prefix + "count"], strict=True)
        }
        for suffix, width in (("q", 5120), ("s", 160)):
            views[prefix + "expert_input_" + suffix] = {
                rank: read(worker, endpoint, "u1", (cap, width))
                for rank, endpoint in zip(members, fields[prefix + "expert_input_" + suffix], strict=True)
            }
        if slot < 3:
            rank = members[0]
            views[prefix + "map"] = {rank: read(worker, fields[prefix + "map"][0], "u1", (cap, 8))}
            for row in range(cap):
                views[prefix + f"index_{row}"] = {rank: read(worker, fields[prefix + f"index_{row}"][0], "u1", (1, 4))}
                views[prefix + f"weight_{row}"] = {
                    rank: read(worker, fields[prefix + f"weight_{row}"][0], "<f4", (1, 1))
                }
    return views
