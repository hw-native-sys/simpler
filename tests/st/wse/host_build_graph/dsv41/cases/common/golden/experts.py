# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic experts operands shared by deployment and the independent reference."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import F4, bf16, pack_fp4, quantize


def activations(seed):
    return bf16(np.random.default_rng([seed, 111]).normal(0, 0.5, (2, 8, 5120)))


def rows(slot):
    # (originating EP rank, position). Routed slots have eight local and eight
    # remote request rows. Slot order is independent of the physical TP rank.
    return [(chip, (3 * t + slot) % 8) for chip in (range(1) if slot == 3 else range(2)) for t in range(8)]


def weights(seed, slot, rank, part, n, k, *, routed=None):
    rng = np.random.default_rng([seed, slot, rank, part, 116])
    if routed is None:
        routed = slot < 3
    if routed:
        codes = rng.integers(0, 16, (n, k), dtype="u1")
    else:
        codes = rng.integers(20, 104, (n, k), dtype="u1")
        codes |= rng.integers(0, 2, codes.shape, dtype="u1") << 7
    scales = rng.integers(119, 123, (n, k // 32), dtype="u1")
    if not routed and slot == 3:
        # Shared W8 uses 32x32 scale blocks, including the 16-column end tile.
        scales = np.repeat(scales[::32], 32, axis=0)[:n]
    return codes, scales


def route_capacity(routes):
    """Local Top-6 can add at most eight tokens to each routed slot; shared always has eight."""
    valid_bound = max([8] + [len(route) + 8 for route in routes[:3]])
    return ((valid_bound + 7) // 8) * 8


CASES = {
    "skew_empty": {
        "revised_experts": True,
        "down_receivers_only": True,
        "slot_rows": [
            [],
            [[0, 1]],
            [
                [0, 2],
                [0, 5],
                [0, 0],
                [0, 3],
                [0, 6],
                [0, 1],
                [0, 4],
                [0, 7],
                [1, 2],
                [1, 5],
                [1, 0],
                [1, 3],
                [1, 6],
                [1, 1],
                [1, 4],
            ],
            [[0, 3], [0, 6], [0, 1], [0, 4], [0, 7], [0, 2], [0, 5], [0, 0]],
        ],
        "compact_expert_weights": True,
        "step_budget": 5000000000,
    }
}


def skew_operands(case):
    options = dict(CASES[case])
    x = activations(options.get("seed", 41112))
    return options, x, weights, quantize(x, "ocp_e4m3")


def skew_sample(up):
    options, external, weights, _ = skew_operands("skew_empty")
    rng = np.random.default_rng(41115)
    shards = []
    for route in options["slot_rows"]:
        if up:
            a = np.array([external[r, t] for r, t in route], dtype="f4").reshape(len(route), 5120)
        else:
            a = bf16(rng.normal(size=(len(route), 2304)))
        shards.append(
            quantize(a, "ocp_e4m3") if len(route) else (np.empty(a.shape, "u1"), np.empty((0, a.shape[1] // 32), "u1"))
        )
    return dict(options=options, expert_weights=weights, shards=shards)


SWIGLU_LIMIT = 10.0


def unpack_fp4(packed):
    packed = np.asarray(packed).view(np.uint8)
    codes = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    codes[..., 0::2] = packed & 0x0F
    codes[..., 1::2] = (packed >> 4) & 0x0F
    return codes


def dequant_fp4(packed, scales):
    """[N, K/2] nibbles + [N, K/32] E8M0 -> exact FP32 [N, K]."""
    codes = unpack_fp4(packed)
    power = np.exp2(np.asarray(scales, dtype=np.int32) - 127).astype(np.float32)
    grouped = F4[codes].reshape(*codes.shape[:-1], -1, 32) * power[..., None]
    return grouped.reshape(codes.shape).astype(np.float32)


def _fma_f32(a, b, accumulator):
    return (np.float64(a) * np.float64(b) + accumulator).astype(np.float32)


def _silu(gate):
    # kt-kernel operators/amx/la/amx.hpp, exp_avx512.
    exponent = np.minimum(-gate, np.float32(88)) * np.float32(1.44269504089)
    integral = np.rint(exponent)
    fraction = exponent - integral
    coefficients = np.array(
        [1, 0.6931471805, 0.2402265069, 0.0555041087, 0.0096181291, 0.0013333558],
        dtype=np.float32,
    )
    polynomial = np.full_like(fraction, coefficients[-1])
    for coefficient in coefficients[-2::-1]:
        polynomial = _fma_f32(polynomial, fraction, coefficient)
    return gate / (np.float32(1) + np.ldexp(polynomial, integral.astype(np.int32)))


def _gemv(x, weight):
    # kt-kernel operators/amx/fp4-moe.hpp, fp4_mat_vec_kgroup.
    # Each lane accumulates one pair from every MX32 group, then reduces
    # across lanes in the order of _mm512_reduce_add_ps.
    accumulators = np.zeros((len(x), len(weight), 16), dtype=np.float32)
    for start in range(0, x.shape[-1], 32):
        group = slice(start, start + 32)
        products = x[:, None, group] * weight[None, :, group]
        accumulators += products[..., ::2] + products[..., 1::2]

    while accumulators.shape[-1] > 1:
        half = accumulators.shape[-1] // 2
        accumulators = accumulators[..., :half] + accumulators[..., half:]
    return accumulators[..., 0]


def expert_rows(x, w1, s1, w3, s3, w2, s2, limit=SWIGLU_LIMIT):
    """Rows of one expert for BF16-valued activations x [R, K] held in an FP32 container."""
    gate = bf16(_gemv(x, dequant_fp4(w1, s1)))
    up = bf16(_gemv(x, dequant_fp4(w3, s3)))

    gate, up = np.minimum(gate, limit), np.clip(up, -limit, limit)
    hidden = bf16(_silu(gate) * up)
    return bf16(_gemv(hidden, dequant_fp4(w2, s2)))


def checkpoint_weights(seed, expert, *, weights=weights):
    """FP4 weights in the existing fixture layout, keyed by remote expert ID."""
    down_widths = np.diff(16 * (320 * np.arange(37) // 36))
    projections = {}
    for part, name in enumerate(("w1", "w3", "w2")):
        widths = down_widths if part == 2 else [64] * 36
        k = 2304 if part == 2 else 5120

        # Slot 3 in the WSE fixture denotes shared FP8. Use the routed FP4
        # generator and place the remote expert ID in the seed instead.
        blocks = [weights(seed + expert, 0, rank, part, int(width), k) for rank, width in enumerate(widths)]
        codes = np.concatenate([q for q, _ in blocks])
        scales = np.concatenate([s for _, s in blocks])
        packed = np.frombuffer(pack_fp4(codes), "u1").reshape(len(codes), k // 2)
        projections[name] = packed, scales
    return projections


def expert_outputs(x, expert_ids, seed, *, weights=weights):
    """Unweighted rows of the remote experts, [token, expert - 3, hidden].

    A token that is not routed to an expert keeps a zero row. The WSE
    simulation injects the same rows into the combine stage.
    """
    rows = np.zeros((len(expert_ids), 3, x.shape[-1]), dtype=np.float32)
    for expert in np.unique(expert_ids[expert_ids >= 3]):
        tokens = np.flatnonzero((expert_ids == expert).any(axis=1))
        projections = checkpoint_weights(seed, int(expert), weights=weights)
        rows[tokens, expert - 3] = expert_rows(
            x[tokens],
            *projections["w1"],
            *projections["w3"],
            *projections["w2"],
        )
    return rows


def reference_experts(inputs, dispatch):
    """Evaluate the four slots through the last device output with the FFN operator Golden.

    The projection functions are the defaults of the FFN operator Golden, so a
    layer and the FFN operator compare their device output with one reference.
    """
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import expert_inputs  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden as ffn_golden  # noqa: PLC0415

    expert = expert_inputs(inputs)
    outputs = {}
    for slot, result in enumerate(dispatch.slots):
        hq, hs, value = ffn_golden.expert_rows(expert, slot, result.codes, result.scales)
        outputs.update(
            {
                f"slot{slot}_rows": result.rows,
                f"slot{slot}_codes": result.codes,
                f"slot{slot}_scales": result.scales,
                f"slot{slot}_hidden_codes": hq,
                f"slot{slot}_hidden_scales": hs,
                f"slot{slot}_output": value,
            }
        )
    return outputs


def moe_outputs(inputs, front):
    """Dispatch and expert rows of a layer whose front ended at the gate.

    ``front`` supplies the dispatch input, choices and weights handed to
    the routing operator.
    """
    # The rows other ranks request are inputs of the fixture. The input
    # factory quantizes them once with the round-up rule of production routing.
    from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import golden as gate_golden  # noqa: PLC0415

    dispatch = gate_golden.reference_dispatch(
        dict(local=front["dispatch_input"], external_mx=inputs.ep_mx, options=inputs.options),
        front["choices"],
        front["weights"],
    )
    experts = reference_experts(inputs, dispatch)
    return dict(
        experts,
        expert=[experts[f"slot{slot}_output"] for slot in range(4)],
        mapping=[list(map(tuple, result.rows)) for result in dispatch.slots],
    )
