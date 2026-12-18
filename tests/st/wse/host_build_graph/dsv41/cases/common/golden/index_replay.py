# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared A5 QLI and sparse MLA replay."""

import numpy as np

from .index_search import measure_topk


def replay_layer_index(engine, inputs):
    """Run the pinned source-layer QLI and mixed-quant MLA on the layer's packed split cache."""
    from cann_ops_transformer.ops.ds41 import quant_lightning_indexer  # noqa: PLC0415

    torch = engine.torch
    tokens, heads, dim = inputs["q"].shape
    split_pages = inputs["split_pages"]
    blocks = len(split_pages)
    k_cache = engine.tensor(inputs["split_k"].reshape(blocks, 128, 1, 64))
    s_cache = engine.tensor(inputs["split_s"].reshape(blocks, 128, 1, 4))
    q_pkt = inputs["query_codes"].reshape(tokens, 32, 68)
    q_u8 = engine.tensor(q_pkt[..., :64])
    q_descale = engine.tensor(q_pkt[..., 64:].reshape(tokens, 32, 2, 2))
    k_descale = s_cache.view(blocks, 128, 1, 2, 2)
    cu = engine.tensor(np.arange(tokens + 1), torch.int32)
    ratio = inputs["ratio"]
    visible_k = np.arange(inputs["start"] + 1, inputs["start"] + tokens + 1)
    seqused_k = engine.tensor(visible_k // ratio, torch.int32)
    residual_k = engine.tensor(visible_k % ratio, torch.int32) if ratio != 1 else None
    candidate_options = (
        dict(candidate_topk_blocks=2048, candidate_block_size=8)
        if ratio == 1
        else dict(candidate_topk_blocks=-1, candidate_block_size=-1)
    )
    bt_k = engine.tensor(np.broadcast_to(split_pages, (tokens, len(split_pages))), torch.int32)
    tables = torch.ops.cann_ops_transformer.ds41
    qli_meta = tables.quant_lightning_indexer_metadata(
        cu_seqlens_q=cu,
        seqused_k=seqused_k,
        cmp_residual_k=residual_k,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=512,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
        **candidate_options,
    ).to(k_cache.device)
    cmp_ids, _, candidates, lengths = quant_lightning_indexer(
        q=q_u8,
        k=k_cache,
        w=engine.tensor(inputs["scan_weights"], torch.float32),
        descale_q=q_descale,
        descale_k=k_descale,
        cu_seqlens_q=cu,
        seqused_q=None,
        seqused_k=seqused_k,
        cmp_residual_k=residual_k,
        block_table=bt_k,
        topk=512,
        quant_mode=1,
        max_seqlen_q=-1,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
        return_value=False,
        metadata=qli_meta,
        **candidate_options,
    )

    window = engine.tensor(inputs["window"].reshape(-1, 128, 1, 544))
    pool = engine.tensor(inputs["pool"].reshape(-1, 128, 1, 320))
    ori = inputs["visible"].reshape(tokens, 1, -1)
    # Standalone retrieval validates QLI separately and feeds the CPU selection
    # to MLA so a legal tie substitution cannot change its reference.
    selected = engine.tensor(inputs["fixed_ids"], torch.int32) if "fixed_ids" in inputs else cmp_ids
    cmp = selected.reshape(tokens, 1, -1).to(torch.int32)
    ori_lengths = engine.tensor((ori >= 0).sum(-1), torch.int32)
    cmp_lengths = (cmp >= 0).sum(-1).to(torch.int32)
    ori_span = engine.tensor(np.maximum(ori.max(axis=(1, 2)) + 1, 1), torch.int32)
    metadata = tables.mixed_quant_sparse_flash_mla_metadata(
        ori_topk_length=ori_lengths,
        cmp_topk_length=cmp_lengths,
        cu_seqlens_q=cu,
        seqused_ori_kv=ori_span,
        seqused_cmp_kv=seqused_k,
        num_heads_q=heads,
        num_heads_kv=1,
        head_dim=dim,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    ).to(window.device)
    value, _ = tables.mixed_quant_sparse_flash_mla(
        q=engine.tensor(inputs["q"], torch.bfloat16),
        ori_kv=window,
        cmp_kv=pool,
        ori_sparse_indices=engine.tensor(ori, torch.int32),
        cmp_sparse_indices=cmp,
        ori_block_table=engine.tensor(np.broadcast_to(np.arange(len(window)), (tokens, len(window))), torch.int32),
        cmp_block_table=engine.tensor(np.broadcast_to(inputs["table"], (tokens, len(inputs["table"]))), torch.int32),
        cu_seqlens_q=cu,
        seqused_ori_kv=ori_span,
        seqused_cmp_kv=seqused_k,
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
    result = dict(attention=engine.host(value), selected_ids=cmp_ids.to(torch.int32).cpu().numpy())
    if ratio == 1:
        result.update(
            candidate_blocks=candidates.to(torch.int32).cpu().numpy(),
            candidate_lengths=lengths.to(torch.int32).cpu().numpy(),
        )
    return result


def measure_candidate_blocks(rows, lengths, scored):
    capacity = 2048
    block_size = 8
    tokens = len(scored)
    if rows.shape not in ((tokens, capacity), (tokens, 1, capacity)) or lengths.size != tokens:
        return dict(passed=False, reason="unexpected candidate output shape")
    rows = rows.reshape(tokens, capacity)
    lengths = lengths.reshape(tokens)
    candidate_scores = []
    padded = np.full_like(rows, -1)
    for token, (scores, _) in enumerate(scored):
        maxima = np.maximum.reduceat(scores, np.arange(0, len(scores), block_size))
        if len(scores) % block_size:
            maxima[-1] = np.inf
        count = min(capacity, len(maxima))
        if lengths[token] != count:
            return dict(passed=False, reason="wrong candidate count", first=token)
        padded[token, :count] = rows[token, :count]
        candidate_scores.append((maxima, np.arange(len(maxima))))
    return measure_topk(padded, candidate_scores, cap=capacity, source="CANN BF16 candidate block maxima")
