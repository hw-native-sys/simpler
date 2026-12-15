# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay C1 candidate reindex and sparse attention with CANN package operators."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import c1_reuse_attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import (
    attention_positions,
    dequant,
    measure_topk,
    position_scores,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay

from . import golden


def execute(engine, inputs):
    """Run the QSLI and mixed-quant MLA ABI used by the pinned layer Recipes."""
    torch = engine.torch
    from cann_ops_transformer.ops.ds41 import quant_sparse_lightning_indexer  # noqa: PLC0415

    tokens, heads, dim = inputs["q"].shape
    cu = engine.tensor(np.arange(tokens + 1), torch.int32)
    q_pkt = inputs["query"].reshape(tokens, 32, 68)
    q_u8 = engine.tensor(q_pkt[..., :64])
    q_descale = engine.tensor(q_pkt[..., 64:].reshape(tokens, 32, 2, 2))
    comb_pages = inputs["combined_pages"]
    qsli_cache = engine.tensor(inputs["combined"].reshape(len(comb_pages), 16, 544))
    cand_arr = np.full((tokens, 1, 2048), -1, dtype="<i4")
    len_arr = np.zeros((tokens, 1), dtype="<i4")
    for t, blks in enumerate(inputs["blocks"]):
        n = int(np.asarray(blks).size)
        len_arr[t, 0] = n
        if n:
            cand_arr[t, 0, :n] = blks
    cand_blocks = engine.tensor(cand_arr, torch.int32)
    cand_lens = engine.tensor(len_arr, torch.int32)
    seqused_k = engine.tensor([(inputs["start"] + t + 1) // inputs["ratio"] for t in range(tokens)], torch.int32)
    bt_comb = engine.tensor(np.broadcast_to(comb_pages, (tokens, len(comb_pages))), torch.int32)
    tables = torch.ops.cann_ops_transformer.ds41
    qsli_meta = tables.quant_sparse_lightning_indexer_metadata(
        cu_seqlens_q=cu,
        seqused_k=seqused_k,
        candidate_block_length=cand_lens,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=512,
        candidate_block_size=8,
        quant_mode=1,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
    ).to(qsli_cache.device)
    cmp_ids, _ = quant_sparse_lightning_indexer(
        q=q_u8,
        k=qsli_cache,
        w=engine.tensor(inputs["weight"], torch.float32),
        descale_q=q_descale,
        candidate_block_indices=cand_blocks,
        candidate_block_length=cand_lens,
        cu_seqlens_q=cu,
        seqused_q=None,
        seqused_k=seqused_k,
        cmp_residual_k=None,
        block_table=bt_comb,
        output_idx_offset=None,
        metadata=qsli_meta,
        topk=512,
        candidate_block_size=8,
        quant_mode=1,
        max_seqlen_q=-1,
        mask_mode=3,
        cmp_ratio=inputs["ratio"],
        layout_q="TND",
        layout_k="PA_BBND",
        return_value=False,
    )

    window = engine.tensor(inputs["window"].reshape(-1, 128, 1, 544))
    pool = engine.tensor(inputs["pool"].reshape(-1, 128, 1, 320))
    ori = inputs["visible"].reshape(tokens, 1, -1)
    cmp = cmp_ids.reshape(tokens, 1, -1).to(torch.int32)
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
    return dict(attention=engine.host(value), selected_ids=cmp_ids.to(torch.int32).cpu().numpy()), {}


def input_sha256(inputs):
    digest = hashlib.sha256()
    for name in ("q", "window", "visible", "sink", "pool", "table", "query", "weight", "combined", "combined_pages"):
        arr = np.ascontiguousarray(inputs[name])
        digest.update(json.dumps([name, arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode("ascii") + b"\n")
        digest.update(memoryview(arr).cast("B"))
    digest.update(
        json.dumps(
            [inputs["start"], inputs["ratio"], [list(map(int, row)) for row in inputs["blocks"]]], separators=(",", ":")
        ).encode("ascii")
    )
    return digest.hexdigest()


def replay_cann(engine, inputs):
    """Use CANN QK matmul + QSLI BF16-FMA scoring and package SparseFlashMla on the same A5."""
    torch, torch_npu, tensor = engine.torch, engine.npu, engine.tensor
    tokens = len(inputs["q"])
    topk = 512
    query_packet = inputs["query"].reshape(tokens, 32, 68)
    query = tensor(dequant(query_packet[..., :64], query_packet[..., 64:]), torch.bfloat16)
    weights = inputs["weight"]
    pages = inputs["combined_pages"]
    records = inputs["combined"].reshape(-1, 544)
    codes = records[:, :512].reshape(-1, 64)
    scales = records[:, 512:].reshape(-1, 4)
    ids = torch.full((tokens, 1, topk), -1, dtype=torch.int32, device="npu:0")
    lengths = [(inputs["start"] + token + 1) // inputs["ratio"] for token in range(tokens)]
    for token, (length, blocks) in enumerate(zip(lengths, inputs["blocks"], strict=True)):
        positions = np.arange(length, dtype="<i4")
        positions = positions[np.isin(positions // 8, blocks)]
        if not positions.size:
            continue
        physical = 128 * pages[positions // 128] + positions % 128
        key = tensor(dequant(codes[physical], scales[physical]), torch.bfloat16)
        # Match QSLI per-head BF16-destination FMA over ReLU(K @ Q^T) and BF16 head weights.
        products = torch_npu.npu_fused_matmul(key, query[token].T.contiguous(), fused_op_type="16cast32")
        scores = tensor(position_scores(products.float().cpu().numpy(), weights[token]), torch.float32)
        _, order = torch.topk(scores, min(topk, len(positions)))
        selected = tensor(positions)[order]
        ids[token, 0, : len(order)] = selected.sort().values

    actual = engine.attention(
        inputs["q"], inputs["window"], inputs["visible"], inputs["sink"], inputs["pool"], inputs["table"], ids, lengths
    )
    return dict(attention=actual.float().cpu().numpy(), selected_ids=ids.cpu().numpy())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=golden.CASES)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    engine = PackageReplay()
    logical = golden.logical_inputs(golden.make_inputs(args.case))
    scored = golden.compute_scores(logical)
    args.out.mkdir(parents=True, exist_ok=False)
    with engine.torch.inference_mode():
        actual = replay_cann(engine, logical)
    ids = actual["selected_ids"]
    selected = attention_positions(ids, scored)
    results = {"selected_positions": measure_topk(ids, scored, source="QSLI BF16-FMA candidate re-scoring")}
    if selected is None:
        results["attention"] = dict(passed=False, reason="invalid indices supplied to sparse attention")
    else:
        expected = c1_reuse_attention(
            logical["q"],
            logical["window"],
            logical["visible"],
            logical["sink"],
            logical["pool"],
            logical["table"],
            selected,
        )
        results["attention"] = golden.measure(actual["attention"], expected, golden.SPARSE_ATTN)
    passed = all(result["passed"] for result in results.values())
    report = dict(
        operator="c1_reindex_fa",
        case=args.case,
        **engine.provenance(Path(__file__).resolve().parents[7]),
        selection_backend="CANN fused_matmul + QSLI BF16-FMA weighted reduction + TopK",
        attention_backend="aclnnSparseFlashMla with decoded BF16 cache rows",
        input_sha256=input_sha256(logical),
        results=results,
        pending={},
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
