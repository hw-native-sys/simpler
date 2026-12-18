# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay C1 retrieval with installed CANN operators on A5."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import c1_reuse_attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import (
    attention_positions,
    dequant,
    measure_topk,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.sparse_inputs import make_sample

from . import golden


def selected_ids(rows, tokens):
    """Positions selected by the production indexer, sorted for the CPU attention reference."""
    result = []
    for row in np.asarray(rows).reshape(tokens, -1):
        positions = row[row >= 0]
        result.append(np.sort(positions).astype("<i4"))
    return result


def prepare(case):
    logical = golden.logical_inputs(golden.make_inputs(case))
    # Sparse attention is a downstream stage in this A5 replay.
    sparse = make_sample("c1")
    logical.update(
        q=(sparse["q"].astype("<u4") << 16).view("<f4"),
        window=sparse["window"],
        visible=sparse["visible"],
        sink=sparse["sink"],
    )
    caches = golden.compute_caches(logical, fused_k=True)
    scores = golden.compute_scores(logical, caches, bf16_accumulation=True)
    ids = []
    padded = np.full((8, 512), -1, "<i4")
    for t, row_scores in enumerate(scores):
        k = min(len(row_scores), 512)
        order = np.lexsort((np.arange(len(row_scores)), -row_scores))[:k]
        order = np.sort(order).astype("<i4")
        ids.append(order)
        padded[t, :k] = order
    attention = c1_reuse_attention(
        logical["q"],
        logical["window"],
        logical["visible"],
        logical["sink"],
        caches["pool"],
        logical["table"],
        ids,
    )
    split_pages = logical["history"][0]
    n_new = len(logical["latent"])
    new_pos = np.arange(logical["start"] // logical["ratio"], logical["start"] // logical["ratio"] + n_new)
    new_slots = 128 * split_pages[new_pos // 128] + new_pos % 128
    k_deq = golden.dequant(caches["split_k"][new_slots], caches["split_s"][new_slots])
    payload = dict(logical, pool=caches["pool"], ids=padded, new_slots=new_slots)
    expected = dict(split_k_dequant=k_deq, attention=attention)
    rules = dict(split_k_dequant=golden.K_DEQUANT, attention=golden.SPARSE_ATTN)
    payload["selection_scores"] = [(row, np.arange(len(row))) for row in scores]
    return payload, expected, rules


def replay_layer_index(engine, inputs):
    """Run the pinned L20 QLI and mixed-quant MLA on the layer's packed split cache."""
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
    candidate_options = dict(candidate_topk_blocks=2048, candidate_block_size=8)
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
    return dict(
        attention=engine.host(value),
        selected_ids=cmp_ids.to(torch.int32).cpu().numpy(),
        candidate_blocks=candidates.to(torch.int32).cpu().numpy(),
        candidate_lengths=lengths.to(torch.int32).cpu().numpy(),
    )


def replay_cann(engine, inputs):
    torch = engine.torch
    tokens = len(inputs["q"])
    pages, _, weight, gamma, angles, history, scales = inputs["history"]
    if inputs["index_projection"] is not None:
        weight, gamma, angles = inputs["index_projection"]

    latent = engine.tensor(inputs["latent"], torch.bfloat16)
    weight = engine.tensor(weight, torch.bfloat16)
    projected = engine.npu.npu_fused_matmul(latent, weight.T, fused_op_type="16cast32").to(torch.bfloat16)
    values = projected.float()
    values = (
        (values * (values.square().mean(dim=-1, keepdim=True) + 1e-20).rsqrt() * engine.tensor(gamma))
        .to(torch.bfloat16)
        .float()
    )
    tail = values[:, 64:]
    pair = tail.unflatten(-1, (32, 2))
    cos, sin = engine.tensor(angles[: len(latent)]).unbind(dim=-1)
    left, right = pair.unbind(dim=-1)
    rotated = torch.stack((left * cos - right * sin, right * cos + left * sin), dim=-1)
    key = torch.cat((values[:, :64], rotated.flatten(1)), dim=-1).to(torch.bfloat16)
    new = fp4_pack(engine.host(key), "k")
    k_cache = np.full((len(pages) * 128, 64), 0xA5, "u1")
    k_scale = np.full((len(pages) * 128, 4), 0xA5, "u1")
    pos = np.arange(len(history))
    physical = 128 * pages[pos // 128] + pos % 128
    k_cache[physical], k_scale[physical] = history, scales
    k_cache[inputs["new_slots"]], k_scale[inputs["new_slots"]] = new[:, :64], new[:, 64:]

    q_packet = inputs["query_codes"].reshape(tokens, 32, 68)
    query = engine.tensor(dequant(q_packet[..., :64], q_packet[..., 64:]), torch.bfloat16)
    weights = engine.tensor(inputs["scan_weights"], torch.bfloat16)
    device = dict(device=query.device, dtype=torch.int32)
    ids = torch.full((tokens, 1, 512), -1, **device)
    candidates = torch.full((tokens, 2048), -1, **device)
    counts = np.empty(tokens, dtype="<i4")
    spans = (np.arange(inputs["start"] + 1, inputs["start"] + tokens + 1) // inputs["ratio"]).astype("<i4")
    for token, span in enumerate(spans):
        positions = np.arange(span)
        physical = 128 * pages[positions // 128] + positions % 128
        key = engine.tensor(dequant(k_cache[physical], k_scale[physical]), torch.bfloat16)
        products = engine.npu.npu_fused_matmul(key, query[token].T.contiguous(), fused_op_type="16cast32")
        products = products.to(torch.bfloat16).relu().float()
        # The position path rounds the accumulator to BF16 after each head.
        score = torch.zeros_like(products[:, 0], dtype=torch.bfloat16)
        for head, weight in enumerate(weights[token].float()):
            score = torch.addcmul(score.float(), products[:, head], weight).to(torch.bfloat16)
        count = min(span, ids.shape[-1])
        ids[token, 0, :count] = score.topk(count).indices.to(torch.int32)

        # Incomplete tail blocks are always retained by the candidate selector.
        whole, tail = divmod(span, 8)
        maxima = score[: whole * 8].reshape(whole, 8).amax(dim=-1)
        if tail:
            maxima = torch.cat((maxima, torch.full_like(score[:1], float("inf"))))
        counts[token] = min(len(maxima), candidates.shape[-1])
        candidates[token, : counts[token]] = maxima.topk(int(counts[token])).indices.to(torch.int32)

    value = engine.attention(
        inputs["q"], inputs["window"], inputs["visible"], inputs["sink"], inputs["pool"], inputs["table"], ids, spans
    )
    return dict(
        split_k_dequant=dequant(new[:, :64], new[:, 64:]),
        attention=engine.host(value),
        selected_ids=ids.cpu().numpy(),
        candidate_blocks=candidates.cpu().numpy(),
        candidate_lengths=counts,
    )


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


def input_sha256(inputs):
    digest = hashlib.sha256()
    for name in ("q", "window", "visible", "sink", "pool", "table", "ids"):
        arr = np.ascontiguousarray(inputs[name])
        digest.update(json.dumps([name, arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode("ascii") + b"\n")
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    engine = PackageReplay()
    logical, expected, rules = prepare(args.case)
    args.out.mkdir(parents=True, exist_ok=False)
    with engine.torch.inference_mode():
        actual = replay_cann(engine, logical)
    ids = actual.pop("selected_ids")
    scored = logical["selection_scores"]
    selection = measure_topk(ids, scored, source="CANN BF16 weighted Top-K by position")
    selected = attention_positions(ids, scored)
    if selected is not None:
        expected["attention"] = c1_reuse_attention(
            logical["q"],
            logical["window"],
            logical["visible"],
            logical["sink"],
            logical["pool"],
            logical["table"],
            selected,
        )
    results = {
        name: golden.measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing A5 observation")
        for name in expected
    }
    if selected is None:
        results["attention"] = dict(passed=False, reason="invalid indices supplied to sparse attention")
    results["selected_positions"] = selection
    results["candidate_blocks"] = measure_candidate_blocks(
        actual["candidate_blocks"], actual["candidate_lengths"], scored
    )
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="c1_retrieval",
        case=args.case,
        **engine.provenance(Path(__file__).resolve().parents[7]),
        selection_backend="CANN fused_matmul + BF16 weighted reduction + TopK",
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
