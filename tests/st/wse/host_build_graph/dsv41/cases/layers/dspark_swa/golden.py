# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Noncausal attention and the EP128 residual reference."""

from functools import partial

import numpy as np

from ...common.golden.attention import (
    attend,
    logical_wo_weights,
    project_kv,
    qa_projection,
    recipes_wo,
    rotate,
    window_qkv,
    window_records,
)
from ...common.golden.cann_hc import RMS_NORM_EPS, hc_post, hc_pre_rms
from ...common.golden.layer_math import attention_coefficients
from ...common.golden.numerics import bf16, mx_decode, mx_quantize, quantize, rms_norm
from ...operators.ffn import golden as ffn_golden
from ...operators.gate.golden import gate_reference
from .inputs import dspark_weights


def _mx(x):
    return mx_decode(*quantize(x, "ocp_e4m3"))


def reference(x, pre_mix, c, n, params):
    slots = params["slots"]
    rotation = params["rotation"]
    qkv = params["qkv"]
    wkv = qkv["wkv"].transpose(0, 2, 1).reshape(512, 5120)
    projected = project_kv(_mx(c[:n]), wkv, qkv["skv"])
    increment = window_records(
        np.pad(projected, ((0, 8 - n), (0, 0))),
        params["kv_gamma"],
        rotation[8:16, :, 0],
        rotation[8:16, :, 1],
        norm_eps=RMS_NORM_EPS,
    )
    history = params["initial"].copy()
    history[slots[8 : 8 + n]] = increment[:n]
    fn, gamma, scale, bias, weight, weight_scale = params["hc"]
    front = hc_pre_rms(x, pre_mix, fn, gamma, scale, bias, norm_eps=RMS_NORM_EPS)
    qa = qa_projection(*quantize(front["norm"], "ocp_e4m3"), weight, weight_scale)
    qr = rms_norm(qa, params["qa_gamma"], eps=RMS_NORM_EPS)
    angles = rotation[[*range(8 + n, 15 + n), 0]]
    cos, sin = angles[..., 0], angles[..., 1]
    current = window_qkv(
        qr,
        front["norm"],
        qkv["wq"].transpose(0, 2, 1).reshape(32768, 1280),
        qkv["sq"].transpose(1, 0, 2).reshape(32768, 40),
        wkv,
        qkv["skv"],
        cos,
        sin,
    )
    records = window_records(current["kv_sum"], params["kv_gamma"], cos, sin, norm_eps=RMS_NORM_EPS)
    window = history.copy()
    window[slots[16:]] = records[:7]
    visible = np.full((8, 128), -1, dtype="<i4")
    visible[:7, : 8 + n] = slots[: 8 + n]
    visible[:7, 8 + n : 15 + n] = slots[16:]
    swa = attend(current["query"], window, visible, params["sink"])
    packed = _mx(rotate(swa, cos, -sin).reshape(8, 8, 4096))
    wo = recipes_wo(packed, **logical_wo_weights(params["wo"]))
    # K201 reduces 80 K64 owners after splitting each HF32 coefficient
    # into a high BF16 and a BF16 residual. A single full dot can change
    # a downstream E4M3 code even when the first post_z is almost identical.
    coeff = attention_coefficients(x, fn, scale, bias, cube=True)
    post_z = hc_post(wo, x, coeff)
    mixed = hc_pre_rms(post_z, coeff[:, :4], **params["ffn"], norm_eps=RMS_NORM_EPS)
    return dict(
        history=history,
        window=window,
        swa=swa,
        wo=wo,
        attention_coeff=coeff,
        post_z=post_z,
        xffn=mixed["norm"],
        ffn_coeff=mixed["coefficients"],
    )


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
