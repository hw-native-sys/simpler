# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared A5 mixed-quant sparse MLA invocation for reuse and indexed replay."""

import numpy as np


def run_mixed_quant_sparse_mla(
    engine,
    inputs,
    *,
    ori_indices,
    cmp_indices,
    seqused_ori_kv,
    seqused_cmp_kv,
    pass_seqused_to_metadata=False,
):
    """Run mixed_quant_sparse_flash_mla with caller-supplied bounds, tables and selection."""
    torch = engine.torch
    tokens, heads, dim = inputs["q"].shape
    window = engine.tensor(inputs["window"].reshape(-1, 128, 1, 544))
    pool = engine.tensor(inputs["pool"].reshape(-1, 128, 1, 320))
    ori = ori_indices.reshape(tokens, 1, -1)
    cmp_t = (
        cmp_indices.reshape(tokens, 1, -1).to(torch.int32)
        if hasattr(cmp_indices, "to")
        else engine.tensor(cmp_indices.reshape(tokens, 1, -1), torch.int32)
    )
    ori_lengths = engine.tensor((ori >= 0).sum(-1), torch.int32)
    cmp_lengths = (cmp_t >= 0).sum(-1).to(torch.int32)
    cu = engine.tensor(np.arange(tokens + 1), torch.int32)
    tables = torch.ops.cann_ops_transformer.ds41
    metadata_kwargs = dict(
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths,
        cu_seqlens_q=cu,
        num_heads_q=heads,
        num_heads_kv=1,
        head_dim=dim,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    )
    if pass_seqused_to_metadata:
        metadata_kwargs.update(seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv)
    metadata = tables.mixed_quant_sparse_flash_mla_metadata(**metadata_kwargs).to(window.device)
    cmp_table = inputs["table"]
    value, _ = tables.mixed_quant_sparse_flash_mla(
        q=engine.tensor(inputs["q"], torch.bfloat16),
        ori_kv=window,
        cmp_kv=pool,
        ori_sparse_indices=engine.tensor(ori, torch.int32),
        cmp_sparse_indices=cmp_t,
        ori_block_table=engine.tensor(np.broadcast_to(np.arange(len(window)), (tokens, len(window))), torch.int32),
        cmp_block_table=engine.tensor(np.broadcast_to(cmp_table, (tokens, len(cmp_table))), torch.int32),
        cu_seqlens_q=cu,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths,
        sinks=engine.tensor(inputs["sink"]),
        quant_mode=1,
        softmax_scale=dim**-0.5,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
        metadata=metadata,
    )
    return engine.host(value)


def execute(engine, inputs):
    torch = engine.torch
    tokens = len(inputs["q"])
    ori = inputs["visible"].reshape(tokens, 1, -1)
    cmp_ids = inputs["ids"].reshape(tokens, 1, -1)
    # The fixture indexes the whole logical pool. Give the kernel its bounds,
    # including valid locations that do not appear in this token's Top-K.
    ori_span = engine.tensor(np.maximum(ori.max(axis=(1, 2)) + 1, 1), torch.int32)
    cmp_span = engine.tensor(np.maximum(cmp_ids.max(axis=(1, 2)) + 1, 1), torch.int32)
    attention = run_mixed_quant_sparse_mla(
        engine,
        inputs,
        ori_indices=ori,
        cmp_indices=cmp_ids,
        seqused_ori_kv=ori_span,
        seqused_cmp_kv=cmp_span,
    )
    return {"attention": attention}, {}
