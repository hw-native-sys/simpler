# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deterministic L20 model-input adapter for the chained LI candidate.

The candidate deliberately uses adjacent RoPE and normalized Hadamard, unlike
the original L20 indexer. Canonical Sylvester is the candidate default, not a
claim that the captured model supplied this matrix. Callers can supply explicit
BF16 matrix bits in options['li_hadamard_transpose'].
All zero X/QR buffers are chained-only placeholders overwritten by producers.
"""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.frontend_plan import FrontendPlan, default_plan
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import GUARD


def _bf16(value):
    u = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")


def _array(value, shape, dtype, name):
    a = np.asarray(value)
    if a.shape != shape:
        raise ValueError(f"{name} requires shape {shape}, got {a.shape}")
    if np.dtype(dtype) == np.dtype("u1") and a.dtype != np.dtype("u1"):
        raise ValueError(f"{name} requires raw uint8 bytes")
    return np.ascontiguousarray(a, dtype=dtype)


def make_inputs(config, inputs):
    """Adapt original logical parameters; deploy only with chained=True."""
    count = len(config["cores"])
    if count != 120 or config.get("blocks") != 120 or config.get("owners", list(range(count))) != list(range(count)):
        raise ValueError("L20 LI replacement requires 120 identity-owned resident cores")
    opts, index = inputs.options, inputs.index
    if opts["index_ratio"] != 1:
        raise ValueError("L20 LI replacement supports index_ratio=1 only")
    start = opts["index_start"]
    if type(start) is not int or not 0 <= start <= 131072 - 8:
        raise ValueError("index_start must fit an eight-token batch in the 128K context")
    groups = config.get("li_groups", LI_GROUPS)
    if len(groups) != 8 or any(not 2 <= len(g) <= 16 for g in groups):
        raise ValueError("L20 requires eight LI groups of 2..16 cores")
    if any(type(c) is not int or not 0 <= c < count for g in groups for c in g):
        raise ValueError("LI group core outside the 120-core deployment")
    if any(g[0] != expected[0] for g, expected in zip(groups, LI_GROUPS)):
        raise ValueError("L20 predecessor readers require the original group-first writer roots")
    config["li_groups"] = [list(g) for g in groups]
    plan = (
        FrontendPlan.from_dict(config["li_frontend_plan"])
        if "li_frontend_plan" in config
        else default_plan(
            query_count=8,
            qr_width=1280,
            heads=32,
            qr_cores=tuple(range(80)),
            qb_cores=tuple(range(64)),
            li_receivers=groups,
        )
    )
    if (plan.query_count, plan.qr_width, plan.heads) != (8, 1280, 32):
        raise ValueError("L20 Q plan requires Q8/K1280/H32")
    roles = [t.core for ts in (plan.qr_tasks, plan.qb_tasks, plan.wk_tasks, plan.weights_tasks) for t in ts]
    roles += list(plan.k_token_owners) + [plan.weights_owner]
    roles += [c for g in plan.li_receivers for c in g]
    if any(c >= count for c in roles):
        raise ValueError("L20 Q plan references a nonresident core")

    _, _, ww, _, _, _, _, qcs = index["operands"]
    ww = _array(ww, (32, 5120), "<f4", "ww")
    qcs = _array(qcs, (8, 32, 2), "<f4", "Q RoPE")
    history = index["history"]
    _, _, wk, gamma, kcs, _, _ = history
    wk = _array(wk, (128, 512), "<f4", "index wk")
    gamma = _array(gamma, (128,), "<f4", "index gamma")
    kcs = _array(kcs, (8, 32, 2), "<f4", "K RoPE")
    if len(index["qweights"]) != 32:
        raise ValueError("L20 requires 32 Q weight heads")
    wp = np.concatenate([_array(p, (128, 1280), "u1", "Q weight") for p, _ in index["qweights"]])
    ws = np.concatenate([_array(s, (128, 40), "u1", "Q scale") for _, s in index["qweights"]])
    explicit = "li_hadamard_transpose" in opts
    if explicit:
        ht = np.asarray(opts["li_hadamard_transpose"])
        if ht.shape != (128, 128) or ht.dtype != np.dtype("uint16"):
            raise ValueError("li_hadamard_transpose requires BF16 uint16 [128,128]")
        ht = np.ascontiguousarray(ht, dtype="<u2")
    else:
        h = np.ones((1, 1), np.float32)
        while len(h) < 128:
            h = np.block([[h, h], [h, -h]])
        ht = _bf16(h.T)
    exchanges = plan.exchanges()
    max_bytes = max(max(e.source_bytes, e.destination_bytes) for e in exchanges)
    stride = ((max(max_bytes, 64 * 1280 + 64 * 40, 8 * 64 * 128 * 2) + 128 + 511) // 512) * 512
    sine = np.zeros((64, 64), "<f4")
    cosine = np.zeros_like(sine)
    sine[:8] = np.repeat(qcs[:, :, 1], 2, axis=1)
    cosine[:8] = np.repeat(qcs[:, :, 0], 2, axis=1)
    sine[8, 0] = np.float32(1 / np.sqrt(128))
    q = dict(
        plan=plan,
        mode=1,
        quant_mode=0,
        phase_stride=stride,
        members=tuple(range(count)),
        sources=np.full((count, 4 * stride), GUARD, np.uint8),
        qr=np.zeros((8, 1280), "<u2"),
        weight_payload=wp,
        weight_scales=ws,
        sine=sine,
        cosine=cosine,
        hadamard_transpose=ht,
    )
    return dict(
        q_inputs=q,
        weight_inputs=[dict(x=np.zeros((8, 64), "<u2"), w=_bf16(ww[:, 64 * c : 64 * (c + 1)].T)) for c in range(80)],
        k_inputs=dict(
            x=np.zeros((8, 512), "<u2"),
            wk=_bf16(wk),
            gamma=_bf16(gamma),
            sine=np.repeat(kcs[:, :, 1], 2, axis=1),
            cosine=np.repeat(kcs[:, :, 0], 2, axis=1),
            ht=ht.copy(),
            quant_mode=0,
        ),
        hadamard_contract="explicit_bf16" if explicit else "candidate_canonical_sylvester",
    )
