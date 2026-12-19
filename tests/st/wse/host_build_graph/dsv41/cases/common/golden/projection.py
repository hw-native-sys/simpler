# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU arithmetic diagnostic for the deployed FP32 Cube and online FA schedules."""

import numpy as np

from .numerics import bf16, mx_decode
from .quant import quantize


def qa_projection(codes, scales, weight, weight_scale):
    activation = mx_decode(codes, scales)
    weight = mx_decode(weight, weight_scale)
    result = np.zeros((len(activation), len(weight)), dtype="<f4")
    for start in range(0, activation.shape[1], 64):
        panel = slice(start, start + 64)
        result += activation[:, panel] @ weight[:, panel].T
    return bf16(result)


def recipes_mx_dot(activation, weight):
    """Project decoded MX operands; weight is [N,K].

    Shared by the WO-A, WO-B and hc_qa references. The dot product is
    accumulated in double precision and rounded to FP32 once, as ``hc_pre``
    does for its projection, so the result does not depend on the reduction
    order of the host BLAS. No product alignment, truncation or accumulation
    order of a device is modelled.
    """
    activation = np.asarray(activation)
    weight = np.asarray(weight)
    if activation.ndim != 2 or weight.ndim != 2 or activation.shape[1] != weight.shape[1]:
        raise ValueError("incompatible projection operands")
    product = activation.astype(np.float64) @ weight.astype(np.float64).T
    return product.astype(np.float32)


def project_kv(activation, codes, scales):
    weight = mx_decode(codes, scales)
    result = np.zeros((len(activation), len(weight)), dtype="<f4")
    for start in range(0, activation.shape[1], 128):
        k = slice(start, start + 128)
        result += panel_dot(activation[:, k], weight[:, k])
    return result


def panel_dot(left, weight):
    """Local MX Cube. Operands are already decoded; weights are [N,K]."""
    if left.ndim != 2 or weight.ndim != 2 or left.shape[1] != weight.shape[1]:
        raise ValueError("incompatible projection operands")
    right = np.ascontiguousarray(weight.T, dtype=np.float32)
    total = np.zeros((len(left), len(weight)), dtype=np.float32)
    for start in range(0, left.shape[1], 128):
        panel = np.zeros_like(total)
        for k in range(start, min(start + 128, left.shape[1])):
            panel += left[:, k, None] * right[k]
        total += panel
    return total


def sharded_dot(left, weight):
    """FP32 SUM follows increasing rank, each owning one contiguous K160."""
    if left.shape[1] != 5120:
        raise ValueError("D83 expects 32 K160 shards")
    total = np.zeros((len(left), len(weight)), dtype=np.float32)
    for start in range(0, 5120, 160):
        total += panel_dot(left[:, start : start + 160], weight[:, start : start + 160])
    return total


def online_attention(q, kv, sinks):
    """Same ordered logical records as FA, independently decoded by its reference."""
    nheads, width = q.shape
    peak = sinks.copy()
    den = np.ones(nheads, dtype=np.float32)
    acc = np.zeros_like(q)
    for key in kv:
        terms = (q * key).reshape(nheads, width // 32, 32)
        tiles = np.add.accumulate(terms, axis=2)[:, :, -1]
        value = np.add.accumulate(tiles, axis=1)[:, -1] * np.float32(width**-0.5)
        new_peak = np.maximum(value, peak)
        old = np.exp((peak - new_peak).astype(np.float64)).astype(np.float32)
        weight = np.exp((value - new_peak).astype(np.float64)).astype(np.float32)
        acc = acc * old[:, None] + key * weight[:, None]
        den = old * den + weight
        peak = new_peak
    return acc * (np.float32(1) / den)[:, None]


def tiled_online_attention(q, pools, sinks):
    """K32 dot products and K128 tiles with BF16 probabilities for PV."""

    split_sparse = len(pools) == 2
    peak = sinks.copy()
    denominator = np.ones_like(sinks)
    accumulator = np.zeros_like(q)
    for pool_index, pool in enumerate(pools):
        for start in range(0, len(pool), 128):
            values = pool[start : start + 128]
            scores = np.empty((len(q), len(values)), dtype=np.float32)
            for j, key in enumerate(values):
                terms = (q * key).reshape(len(q), -1, 32)
                groups = np.add.accumulate(terms, axis=2)[:, :, -1]
                scores[:, j] = np.add.accumulate(groups, axis=1)[:, -1] * np.float32(q.shape[1] ** -0.5)
            next_peak = np.maximum(peak, scores.max(axis=1))
            correction = np.exp((peak - next_peak).astype("f8")).astype("f4")
            probability = np.exp((scores - next_peak[:, None]).astype("f8")).astype("f4")
            partial = np.zeros_like(q)
            for mass, key in zip(bf16(probability).T, values):
                partial += mass[:, None] * key

            if split_sparse:
                # In split_attention the window rank adds the sink before its
                # first visible record. Other ranks start from a zero mass.
                first_window = pool_index == 0 and start == 0
                tile_mass = correction.copy() if first_window else np.zeros_like(sinks)
                for mass in probability.T:
                    tile_mass += mass
                # The scalar merger uses one FP32 rounding for multiply-add.
                denominator = (
                    tile_mass if first_window else (denominator.astype("f8") * correction + tile_mass).astype("f4")
                )
                accumulator = (accumulator.astype("f8") * correction[:, None] + partial).astype("f4")
            else:
                denominator = denominator * correction + np.add.accumulate(probability, axis=1)[:, -1]
                accumulator = accumulator * correction[:, None] + partial
            peak = next_peak
    if split_sparse:
        return accumulator / denominator[:, None]
    return accumulator * (np.float32(1) / denominator)[:, None]


def grouped_wo_logical(x, wa, sa, wb, sb, *, widths=None):
    """WO-A K128 panels, contiguous MX32 groups and ordered WO-B partial sums."""
    widths = (128,) * 8 if widths is None else widths
    if sum(widths) != 1024 or min(widths) <= 0:
        raise ValueError("WO shards must cover one full 1024-column group")
    total = np.zeros((len(x), 5120), dtype=np.float32)
    mids = []
    for group in range(8):
        weight = mx_decode(wa[group], sa[group])
        mid = bf16(panel_dot(x[:, group], weight))
        mids.append(mid)
        hidden = mx_decode(*quantize(mid, "ocp_e4m3"))
        k = slice(1024 * group, 1024 * (group + 1))
        scale_rows = slice(32 * group, 32 * (group + 1))
        weight = mx_decode(wb[:, k], sb[:, scale_rows])
        first = 0
        for width in widths:
            end = first + width
            total += panel_dot(hidden[:, first:end], weight[:, first:end])
            first = end
    return bf16(total), np.stack(mids)


def recipes_wo(x, wa, sa, wb, sb):
    """Concatenate Wo-A's quantized group outputs before the Recipes Wo-B projection.

    Both projections call ``recipes_mx_dot`` on decoded MX operands. Wo-A is rounded to BF16
    and quantized to MX32 before the eight groups are concatenated.
    """
    groups = []
    for group in range(8):
        mid = bf16(recipes_mx_dot(x[:, group], mx_decode(wa[group], sa[group])))
        groups.append(mx_decode(*quantize(mid, "ocp_e4m3")))
    activation = np.concatenate(groups, axis=1)
    return bf16(recipes_mx_dot(activation, mx_decode(wb, sb)))
