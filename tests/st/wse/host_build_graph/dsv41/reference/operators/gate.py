# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.contracts import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.reference.experts import activations, route_capacity
from tests.st.wse.host_build_graph.dsv41.reference.gate import gate_reference
from tests.st.wse.host_build_graph.dsv41.reference.mhc import ffn_inputs
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize


def make_inputs(case):
    local, _, _, weights, bias = ffn_inputs(41080, True)
    routes = [[(1, 0), (0, 3)], [(1, 1), (1, 2)], [(0, 2)], [(0, (3 * i + 3) % 8) for i in range(8)]]
    external = activations(41112)
    return dict(
        local=local,
        external=external,
        external_mx=quantize(external, "ocp_e4m3"),
        weights=weights,
        bias=bias,
        options=dict(layer=0, slot_rows=routes, gate_cube=True, compact_expert_weights=True, step_budget=1000000000),
    )


def reference(inputs):
    local = inputs["local"]
    routes = inputs["options"]["slot_rows"]
    selected, weights = gate_reference(local, inputs["weights"], inputs["bias"])
    out = dict(selected=selected.view("u1")[:, None, :], weights=weights[:, None, :])
    cap = route_capacity(routes)
    for slot, route in enumerate(routes):
        rows = list(route) if slot == 3 else [(r, t) for r, t in route if r or slot in selected[t]]
        if slot < 3:
            rows.extend((0, t) for t in range(8) if (0, t) not in route and slot in selected[t])
        members = len(EXPERT_UP[slot])
        count = np.array([len(rows)], "<u8").view("u1")
        out[f"slot{slot}_slot_count"] = np.broadcast_to(count, (members, 1, 8))
        active = np.array([inputs["external"][r, t] if r else local[t] for r, t in rows], dtype="f4")
        encoded = quantize(active, "ocp_e4m3") if rows else (None, None)
        for key, width, data in zip(("q", "s"), (5120, 160), encoded):
            table = np.zeros((cap, width), "u1")
            if rows:
                table[: len(rows)] = data
            out[f"slot{slot}_expert_input_{key}"] = np.broadcast_to(table, (members, cap, width))
        if slot == 3:
            continue
        tags = np.zeros((1, cap, 2), "<u4")
        if rows:
            tags[0, : len(rows)] = rows
        out[f"slot{slot}_map"] = tags.view("u1")
        for j in range(cap):
            idx, weight = 0, 0.0
            if j < len(rows):
                rank, t = rows[j]
                idx = -1 if rank else int(np.flatnonzero(selected[t] == slot)[0])
                weight = weights[t, idx] if idx >= 0 else 0.0
            out[f"slot{slot}_index_{j}"] = np.array([[[idx]]], "<i4").view("u1")
            out[f"slot{slot}_weight_{j}"] = np.array([[[weight]]], "<f4")
    return out
