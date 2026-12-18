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
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_replay import (
    measure_candidate_blocks,
    replay_layer_index,  # noqa: F401 - public C1 replay API
)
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
