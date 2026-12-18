# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np


def execute(engine, inputs):
    torch = engine.torch
    tokens, heads, dim = inputs["q"].shape
    window = engine.tensor(inputs["window"].reshape(-1, 128, 1, 544))
    pool = engine.tensor(inputs["pool"].reshape(-1, 128, 1, 320))
    ori = inputs["visible"].reshape(tokens, 1, -1)
    cmp = inputs["ids"].reshape(tokens, 1, -1)
    ori_lengths = engine.tensor((ori >= 0).sum(-1), torch.int32)
    cmp_lengths = engine.tensor((cmp >= 0).sum(-1), torch.int32)
    cu = engine.tensor(np.arange(tokens + 1), torch.int32)
    tables = torch.ops.cann_ops_transformer.ds41
    metadata = tables.mixed_quant_sparse_flash_mla_metadata(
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
    ).to(window.device)
    # The fixture indexes the whole logical pool. Give the kernel its bounds,
    # including valid locations that do not appear in this token's Top-K.
    ori_span = np.maximum(ori.max(axis=(1, 2)) + 1, 1)
    cmp_span = np.maximum(cmp.max(axis=(1, 2)) + 1, 1)
    value, _ = tables.mixed_quant_sparse_flash_mla(
        q=engine.tensor(inputs["q"], torch.bfloat16),
        ori_kv=window,
        cmp_kv=pool,
        ori_sparse_indices=engine.tensor(ori, torch.int32),
        cmp_sparse_indices=engine.tensor(cmp, torch.int32),
        ori_block_table=engine.tensor(np.broadcast_to(np.arange(len(window)), (tokens, len(window))), torch.int32),
        cmp_block_table=engine.tensor(np.broadcast_to(inputs["table"], (tokens, len(inputs["table"]))), torch.int32),
        cu_seqlens_q=cu,
        seqused_ori_kv=engine.tensor(ori_span, torch.int32),
        seqused_cmp_kv=engine.tensor(cmp_span, torch.int32),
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
    return {"attention": engine.host(value)}, {}
