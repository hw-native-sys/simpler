# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the original C1 projection and optional logical LI plan before allocation."""

import numpy as np

from ...common.deployment import LI_GROUPS
from ...common.frontend_plan import FrontendPlan, default_plan


def _array(value, shape, dtype, name):
    a = np.asarray(value)
    if a.shape != shape:
        raise ValueError(f"{name} requires shape {shape}, got {a.shape}")
    if np.dtype(dtype) == np.dtype("u1") and a.dtype != np.dtype("u1"):
        raise ValueError(f"{name} requires raw uint8 bytes")


def validate_inputs(config):
    count = 120
    index = config["index"]
    groups = config.get("li_groups", LI_GROUPS)
    if len(groups) != 8 or any(not 2 <= len(g) <= 16 for g in groups):
        raise ValueError("L20 requires eight LI groups of 2..16 cores")
    if any(type(c) is not int or not 0 <= c < count for g in groups for c in g):
        raise ValueError("LI group core outside the 120-core deployment")
    if any(g[0] != expected[0] for g, expected in zip(groups, LI_GROUPS)):
        raise ValueError("L20 predecessor readers require the original group-first writer roots")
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
    _array(ww, (32, 5120), "<f4", "ww")
    _array(qcs, (8, 32, 2), "<f4", "Q RoPE")
    history = index["history"]
    _, _, wk, gamma, kcs, _, _ = history
    _array(wk, (128, 512), "<f4", "index wk")
    _array(gamma, (128,), "<f4", "index gamma")
    _array(kcs, (8, 32, 2), "<f4", "K RoPE")
    if len(index["qweights"]) != 32:
        raise ValueError("L20 requires 32 Q weight heads")
    for codes, scales in index["qweights"]:
        _array(codes, (128, 1280), "u1", "Q weight")
        _array(scales, (128, 40), "u1", "Q scale")
