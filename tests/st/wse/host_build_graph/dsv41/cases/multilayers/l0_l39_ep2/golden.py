# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""EP2 logical inputs and CPU-only evaluation of the other rank's three routed experts."""

from dataclasses import replace
from functools import partial

import numpy as np

from ...common.golden.numerics import bf16, mx_quantize
from ...ffn.golden import expert_rows
from ...layers.c1_inputs import expert_inputs
from ..l0_l39.golden import make_inputs as backbone_inputs


def make_inputs(step, root, devices):
    """Share dense weights, but give each rank its own tokens and expert weights."""
    base = backbone_inputs(step, root)
    operands, qr_gamma = base.front
    weight, bias = base.gate
    # Bias only ranks the experts; the original unbiased scores determine combine weights.
    bias = np.full_like(bias, -10)
    bias[:6] = (60, 50, 40, 30, 20, 10)
    pair = []
    for rank in range(2):
        rows = [[(origin, token) for origin in range(2) for token in range(8)] for _ in range(3)]
        rows.append(base.options["slot_rows"][3])
        options = dict(
            base.options,
            layer=step.layer,
            ep2_peer=devices[1 - rank],
            expert_seed=base.options["expert_seed"] + rank * 1000,
            slot_rows=rows,
            delivery_rows=(16, 16, 16, 8),
        )
        x = operands[0]
        if rank:
            rng = np.random.default_rng([options["seed"], rank])
            x = bf16(rng.standard_normal(x.shape, dtype=np.float32))
        pair.append(
            replace(
                base,
                options=options,
                front=((x, *operands[1:]), qr_gamma),
                gate=(weight, bias),
                tensors={},
                ep_mx=None,
                remote_expert_outputs=None,
            )
        )
    return tuple(pair)


def _peer_rows(peer, result):
    choices, weights = result["choices"], result["weights"]
    np.testing.assert_array_equal(choices, np.broadcast_to(np.arange(6), (8, 6)))
    assert np.isfinite(weights).all() and (weights > 0).all()
    # Relative gate IDs 3..5 address physical slots 0..2 on the peer, not
    # synthetic experts 3..5 from the single-device fixture.
    codes, scales = mx_quantize(result["dispatch_input"])
    expert = expert_inputs(peer)
    return np.stack([expert_rows(expert, slot, codes, scales)[2] for slot in range(3)], axis=1)


def reference_inputs(pair, rank):
    """Evaluate just this origin's tokens; incoming peer requests belong to the other recurrence."""
    inp, peer = pair[rank], pair[1 - rank]
    routes = inp.options["slot_rows"]
    local = [[row for row in route if row[0] == 0] for route in routes[:3]]
    options = dict(inp.options, slot_rows=[*local, routes[3]], delivery_rows=(8, 8, 8, 8))
    return replace(inp, options=options), partial(_peer_rows, peer)
