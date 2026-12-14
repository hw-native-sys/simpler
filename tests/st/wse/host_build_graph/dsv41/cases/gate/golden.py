# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for gate."""

from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import activations
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.gate import select_from_logits
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import ffn_inputs
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import mx_quantize as quantize_round_up
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


GATE_WEIGHT = Tolerance(1e-3, 1e-2, 0.0, "test_npu_moe_gating_top_k.py:routing weights")


def measure(actual, expected, tolerance=None):
    """Compare one logical tensor and return JSON-serializable evidence."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    if tolerance is None:
        mask = actual != expected
        errors = int(np.count_nonzero(mask))
        first = list(map(int, np.argwhere(mask)[0])) if errors else None
        return dict(passed=errors == 0, elements=size, bad=errors, allowed=0, first=first)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(passed=False, elements=size, reason="non-finite values", source=tolerance.source)
    value = actual.astype("f4", copy=False)
    reference = expected.astype("f4", copy=False)
    error = np.abs(value - reference)
    metrics = tolerance._asdict()
    mask = error > tolerance.atol + tolerance.rtol * np.abs(reference)
    allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    reference_norm = float(np.linalg.norm(reference.astype("f8").ravel()))
    error_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = error_norm / reference_norm if reference_norm else (None if error_norm else 0.0)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_abs=float(error.max(initial=0)),
        nrms=nrms,
        first=first,
        **metrics,
    )


def sorted_routes(expert_ids, weights):
    order = np.argsort(expert_ids, axis=-1, kind="stable")
    return (np.take_along_axis(expert_ids, order, axis=-1), np.take_along_axis(weights, order, axis=-1))


def gate(hidden, weight, bias):
    return select_from_logits(hidden @ weight.T, bias, upstream=True)


def dispatch_rows(routes, selected):
    mapped = []
    for slot, route in enumerate(routes):
        if slot == 3:
            mapped.append(list(map(tuple, route)))
            continue
        rows = [(r, t) for r, t in route if r or slot in selected[t]]
        rows.extend((0, t) for t in range(len(selected)) if (0, t) not in rows and slot in selected[t])
        mapped.append(rows)
    return mapped


def dispatch_quantized(local, external_mx, rows, slot):
    """Local routed rows use the production round-up MX rule. Requests carry precomputed MX bytes."""
    if not rows:
        return np.empty((0, 5120), "u1"), np.empty((0, 160), "u1")
    if slot == 3:
        return quantize(bf16(local[[token for _, token in rows]]), "ocp_e4m3")
    q = np.empty((len(rows), 5120), "u1")
    s = np.empty((len(rows), 160), "u1")
    local_rows = [(row, token) for row, (rank, token) in enumerate(rows) if rank == 0]
    if local_rows:
        positions, tokens = zip(*local_rows)
        q[list(positions)], s[list(positions)] = quantize_round_up(local[list(tokens)])
    for row, (rank, token) in enumerate(rows):
        if rank:
            q[row], s[row] = external_mx[0][rank, token], external_mx[1][rank, token]
    return q, s


def make_inputs(case):
    local, _, _, weights, bias = ffn_inputs(41080, True)
    routes = [[(1, 0), (0, 3)], [(1, 1), (1, 2)], [(0, 2)], [(0, (3 * i + 3) % 8) for i in range(8)]]
    external = activations(41112)
    return dict(
        local=local,
        external=external,
        external_mx=quantize_round_up(external),
        weights=weights,
        bias=bias,
        options=dict(layer=0, slot_rows=routes, gate_cube=True, compact_expert_weights=True, step_budget=1000000000),
    )


def logical_inputs(inputs):
    return dict(hidden=bf16(inputs["local"]), weight=bf16(inputs["weights"]), bias=inputs["bias"])


def reference(inputs):
    return reference_dispatch(inputs, *gate(**logical_inputs(inputs)))


class Slot(NamedTuple):
    rows: np.ndarray
    codes: np.ndarray
    scales: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


class Dispatch(NamedTuple):
    selected: np.ndarray
    weights: np.ndarray
    slots: tuple[Slot, ...]


def reference_dispatch(inputs, selected, weights):
    """Compute logical rows and quantized inputs without device capacity or placement."""
    slots = []
    for slot, rows in enumerate(dispatch_rows(inputs["options"]["slot_rows"], selected)):
        codes, scales = dispatch_quantized(inputs["local"], inputs["external_mx"], rows, slot)
        indices = np.full(len(rows) if slot < 3 else 0, -1, "<i4")
        route_weights = np.zeros(indices.shape, "<f4")
        if slot < 3:
            for row, (rank, token) in enumerate(rows):
                if rank == 0:
                    index = int(np.flatnonzero(selected[token] == slot)[0])
                    indices[row] = index
                    route_weights[row] = weights[token, index]
        slots.append(Slot(np.asarray(rows, dtype="<i4").reshape(-1, 2), codes, scales, indices, route_weights))
    return Dispatch(selected, weights, tuple(slots))
