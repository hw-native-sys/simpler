# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ruff: noqa: PLC0415 -- vendor packages load only for the standalone NPU replay.
"""Apply the Recipes attention postprocessing to window or compressed attention."""

from types import MethodType, SimpleNamespace


def _wo_a(engine, weights):
    from module.quantization.utils.quant_utils import reshape_mx_scale

    return SimpleNamespace(
        weight=engine.tensor(weights["wa"].transpose(0, 2, 1)).view(engine.torch.float8_e4m3fn),
        weight_scale=reshape_mx_scale(engine.tensor(weights["sa"])).transpose(1, 2).contiguous(),
    )


def attn_post(engine, fa, weights, *, attention_type, metadata):
    """Apply the model's inverse RoPE and both WO projections to an attention tensor."""
    context = SimpleNamespace(
        attention_type=attention_type,
        partial_slice=[448, 512],
        num_groups_per_rank=8,
        mm_quant_mode="w8a8mxfloat8",
        oproj_tp_size=1,
        attn_tp_size=1,
        low_latency_tp=False,
        wo_a=_wo_a(engine, weights),
        wo_b=lambda hidden: engine.linear(hidden, weights["wb"], weights["sb"]),
    )
    context.apply_rope = MethodType(engine.model.Attention.apply_rope, context)
    return engine.model.Attention.attn_post(context, fa, metadata)
