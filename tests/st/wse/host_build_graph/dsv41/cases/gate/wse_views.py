# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Adapt logical Gate results to the WSE outputs and compare device replicas."""

import json

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import route_capacity
from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP

from . import golden


def report(case, observations):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: golden.measure(*values) for name, values in observations.items()}
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def device_reference(inputs, dispatch):
    out = dict(selected=dispatch.selected.view("u1")[:, None, :], weights=dispatch.weights[:, None, :])
    capacity = route_capacity(inputs["options"]["slot_rows"])
    for slot, result in enumerate(dispatch.slots):
        prefix = f"slot{slot}_"
        members = len(EXPERT_UP[slot])
        rows = len(result.rows)
        count = np.array([rows], "<u8").view("u1")
        out[prefix + "slot_count"] = np.broadcast_to(count, (members, 1, 8))
        for key, data in (("q", result.codes), ("s", result.scales)):
            table = np.zeros((capacity, data.shape[1]), "u1")
            table[:rows] = data
            out[prefix + f"expert_input_{key}"] = np.broadcast_to(table, (members, *table.shape))
        if slot == 3:
            continue
        tags = np.zeros((1, capacity, 2), "<u4")
        tags[0, :rows] = result.rows
        out[prefix + "map"] = tags.view("u1")
        for row in range(capacity):
            index = result.indices[row] if row < rows else 0
            weight = result.weights[row] if row < rows else 0.0
            out[prefix + f"index_{row}"] = np.array([[[index]]], "<i4").view("u1")
            out[prefix + f"weight_{row}"] = np.array([[[weight]]], "<f4")
    return out


def row_order(actual, expected, count):
    """Align valid rows by their unique (source rank, token) keys."""
    keys = list(map(tuple, actual[:count]))
    order = {key: row for row, key in enumerate(keys)}
    wanted = list(map(tuple, expected[:count]))
    if len(set(wanted)) != count or len(order) != count or set(wanted) != set(keys):
        return None
    return [order[key] for key in wanted] + list(range(count, len(actual)))


def device_observations(views, reference_fields):
    actual_fields = {name: gather(views[name]) for name in reference_fields if name in views}
    missing = set(reference_fields) - actual_fields.keys()
    if missing:
        raise ValueError(f"missing Gate outputs: {sorted(missing)}")
    orders = {}
    for slot in range(3):
        prefix = f"slot{slot}_"
        count = reference_fields[prefix + "slot_count"][0].view("<u8").item()
        tags = actual_fields[prefix + "map"].view("<u4").reshape(-1, 2)
        wanted = reference_fields[prefix + "map"].view("<u4").reshape(-1, 2)
        order = row_order(tags, wanted, count) if len(tags) == len(wanted) else None
        if order is None:
            continue
        orders[slot] = order
        actual_fields[prefix + "map"] = actual_fields[prefix + "map"][:, order]
        for suffix in ("expert_input_q", "expert_input_s"):
            actual_fields[prefix + suffix] = actual_fields[prefix + suffix][:, order]
        for field in ("index", "weight"):
            rows = [actual_fields[prefix + f"{field}_{row}"] for row in order]
            for row, value in enumerate(rows):
                actual_fields[prefix + f"{field}_{row}"] = value

    selected = reference_fields["selected"].view("<i4").reshape(-1, 6)
    expected_weight = reference_fields["weights"].reshape(selected.shape)
    actual_ids = actual_fields["selected"].view("<i4").reshape(selected.shape)
    actual_weight = actual_fields["weights"].reshape(expected_weight.shape)
    ids, weights = golden.sorted_routes(actual_ids, actual_weight)
    reference_ids, reference_weights = golden.sorted_routes(selected, expected_weight)
    observations = {"selected": (ids, reference_ids), "weights": (weights, reference_weights, golden.GATE_WEIGHT)}
    for name, value in reference_fields.items():
        if name not in observations:
            rule = golden.GATE_WEIGHT if "_weight_" in name else None
            observations[name] = actual_fields[name], value, rule
    for slot in orders:
        count = reference_fields[f"slot{slot}_slot_count"][0].view("<u8").item()
        tags = reference_fields[f"slot{slot}_map"].view("<u4").reshape(-1, 2)
        for row, (rank, token) in enumerate(tags[:count]):
            if rank:
                continue
            raw_index, _, _ = observations.pop(f"slot{slot}_index_{row}")
            index = raw_index.view("<i4").item()
            valid = 0 <= index < actual_ids.shape[1]
            expert = actual_ids[token, index] if valid else -1
            observations[f"slot{slot}_local_expert_{row}"] = (
                np.array([expert], dtype="<i4"),
                np.array([slot], dtype="<i4"),
            )
            if valid:
                raw_weight = observations[f"slot{slot}_weight_{row}"][0]
                observations[f"slot{slot}_selection_weight_{row}"] = (
                    raw_weight,
                    np.full_like(raw_weight, actual_weight[token, index]),
                )
    return observations, orders


def check_precision(case, views):
    inputs = golden.make_inputs(case)
    expected = device_reference(inputs, golden.reference(inputs))
    observations, _ = device_observations(views, expected)
    return report(case, observations)
