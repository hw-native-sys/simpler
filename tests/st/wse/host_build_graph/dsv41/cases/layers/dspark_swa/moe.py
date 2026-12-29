# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent Draft expert inputs and logical Top3 residual update."""

from functools import partial

import numpy as np

from ...common.golden.cann_hc import hc_post
from ...common.golden.gate import gate_reference
from ...common.golden.numerics import bf16, mx_quantize
from ...common.golden.quant import quantize
from ...ffn import golden as ffn_golden


def dspark_weights(seed, slot, rank, part, width, k, *, shared_seed):
    """The synthetic checkpoint has smaller MX scales for the FP8 shared expert."""
    from ...common.golden.experts import weights  # noqa: PLC0415

    codes, scales = weights(shared_seed if slot == 3 else seed, slot, rank, part, width, k)
    return codes, scales - np.uint8(6 if slot == 3 else 4)


def draft_moe(post_z, xffn, ffn_coeff, *, seed, local_expert=0, request=True, gate_params=None):
    """Generate EP128 inputs and the logical Draft result independently of WSE rank order."""
    rng = np.random.default_rng([seed, 128])
    if gate_params is None:
        gate_weight = bf16(rng.normal(0, 0.003, (128, 5120)))
        bias = np.zeros(128, "f4")
        bias[[127, 0, 73]] = [6, 4, 2]
    else:
        gate_weight, bias = gate_params
    choices = np.full((8, 3), -1, "<i4")
    weights = np.zeros((8, 3), "<f4")
    choices[:7], weights[:7] = gate_reference(xffn[:7], gate_weight, bias)
    external = (
        mx_quantize(rng.normal(0, 0.5, (1, 5120))) if request else (np.empty((0, 5120), "u1"), np.empty((0, 160), "u1"))
    )
    # Underfilled E4M3 groups expose accidental decode/requantize of the EP payload.
    external[0][:, :32] = 8
    inputs = dict(
        options=dict(seed=seed + local_expert),
        expert_weights=partial(dspark_weights, shared_seed=seed),
        gate_weight=gate_weight,
        bias=bias,
        local_expert=local_expert,
        external=external,
    )
    expected = dict(choices=choices, weights=weights)
    remote = np.zeros((8, 3, 5120), "f4")
    remote_ids = np.full((8, 3), -1, "<i4")
    sums = np.zeros((8, 5120), "f4")
    routed = {}
    # Remote EP rows are indexed by the expert ID and token, independent of Top3 position.
    for expert in np.unique(choices[:7]):
        tokens = np.flatnonzero((choices == expert).any(axis=1))
        encoded = mx_quantize(xffn[tokens])
        if expert == local_expert:
            encoded = tuple(np.concatenate((ext, local)) for ext, local in zip(external, encoded, strict=True))
        hidden_q, hidden_s, rows = ffn_golden.expert_rows(
            dict(inputs, options=dict(seed=seed + int(expert))), 0, *encoded
        )
        if expert == local_expert:
            expected.update(local=rows, local_tokens=tokens, local_input=encoded, local_hidden=(hidden_q, hidden_s))
            rows = rows[len(external[0]) :]
        else:
            for token, row in zip(tokens, rows, strict=True):
                index = np.count_nonzero(remote_ids[token] >= 0)
                remote[token, index] = row
                remote_ids[token, index] = expert
        routed.update({(t, expert): row for t, row in zip(tokens, rows, strict=True)})
    if "local" not in expected:
        hidden_q, hidden_s, rows = ffn_golden.expert_rows(inputs, 0, *external)
        expected.update(
            local=rows, local_tokens=np.array([], dtype=int), local_input=external, local_hidden=(hidden_q, hidden_s)
        )
    inputs.update(remote=remote, remote_ids=remote_ids)
    for token in range(7):
        for expert, weight in zip(choices[token], weights[token], strict=True):
            sums[token] += weight * routed[token, expert]
    shared_input = quantize(xffn[:7], "ocp_e4m3")
    hidden_q, hidden_s, shared = ffn_golden.expert_rows(inputs, 3, *shared_input)
    combined = bf16(bf16(sums[:7]) + shared)
    x = np.zeros((8, 4, 5120), "f4")
    x[:7] = hc_post(combined, bf16(post_z[:7]), ffn_coeff[:7])
    pre_mix = np.zeros((8, 4), "f4")
    pre_mix[:7] = ffn_coeff[:7, :4]
    expected.update(x=x, pre_mix=pre_mix, shared=shared, shared_input=shared_input, shared_hidden=(hidden_q, hidden_s))
    return inputs, expected
