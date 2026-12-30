# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify K layout, candidate prefix and position IDs against independently reconstructed scores."""

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import cache_sample, result
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import fixture, generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import F4, bf16, bf16_fma
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import FA_GROUPS, LI_GROUPS


def bf_read(path):
    return (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4")


def dequant(codes, scales):
    nib = np.stack([codes & 15, codes >> 4], axis=-1)
    f = F4[nib].reshape(*codes.shape[:-1], 4, 32)
    return (f * np.exp2(scales.astype("i4") - 127).astype("f4")[..., None]).reshape(*codes.shape[:-1], 128)


def position_scores(qk, weights):
    positive = np.maximum(bf16(qk), 0)
    weights = bf16(weights)
    score = np.zeros(positive.shape[:-1], dtype=np.float32)
    for head in range(positive.shape[-1]):
        score = bf16_fma(positive[..., head], weights[..., head], score)
    return score


def validate_top(ids, scores, valid):
    valid = np.asarray(valid, dtype=np.int32)
    k = min(len(ids), len(valid))
    if np.any(ids[k:] != -1):
        return False
    chosen = ids[:k]
    if len(set(chosen)) != k or not set(chosen) <= set(valid):
        return False
    if not k:
        return True
    threshold = np.partition(scores[valid], -k)[-k]
    return set(valid[scores[valid] > threshold]) <= set(chosen) and np.all(scores[chosen] >= threshold)


def attention_positions(rows, scored, *, cap=512):
    """Decode only structurally valid selections for replaying sparse attention."""
    rows = np.asarray(rows)
    tokens = len(scored)
    if rows.dtype.kind not in "iu" or rows.shape not in ((tokens, cap), (tokens, 1, cap)):
        return None
    positions = []
    for row, (_, valid) in zip(rows.reshape(tokens, cap), scored, strict=True):
        count = min(cap, len(valid))
        chosen = row[:count]
        if np.any(row[count:] != -1) or len(np.unique(chosen)) != count or not np.isin(chosen, valid).all():
            return None
        positions.append(np.sort(chosen).astype("<i4"))
    return positions


def measure_topk(rows, scored, *, cap=512, source="FP32 Top-K by position"):
    """Check the padded production IDs against logical FP32 scores, allowing ties."""
    tokens = len(scored)
    rows = np.asarray(rows)
    if rows.dtype.kind not in "iu" or rows.shape not in ((tokens, cap), (tokens, 1, cap)):
        return dict(passed=False, elements=tokens * cap, reason="unexpected Top-K output shape or dtype")
    rows = rows.reshape(tokens, cap)
    failed = [t for t, (scores, valid) in enumerate(scored) if not validate_top(rows[t], scores, valid)]
    return dict(
        passed=not failed,
        elements=rows.size,
        bad=len(failed),
        allowed=0,
        first=failed[0] if failed else None,
        source=source,
    )


def main_cache_encoding(row):
    bits = (row.view("<u4") >> 16).astype("<u2").reshape(-1, 16)
    em = np.max(bits >> 7 & 255, axis=1).astype("i4")
    fields = np.maximum(em - 2, 0)
    scales = (fields << 7).astype("<u2")
    inv = ((0x7F00 - scales.astype("<u4")) << 16).view("<f4")
    data = row.reshape(-1, 16) * inv[:, None]
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype="f4")
    dist = np.abs(np.abs(data[:, :, None]) - levels)
    # Prefer even code at ties.
    ordered = [0, 2, 4, 6, 1, 3, 5, 7]
    codes = np.asarray(ordered, dtype="u1")[np.argmin(dist[:, :, ordered], axis=2)]
    codes |= np.signbit(data).astype("u1") << 3
    # MXFP4 retains the RoPE sign even in a group of signed zeros.
    codes[em == 0] &= 8
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes() + scales.tobytes()


def rounding_cutoff_fixture():
    """Place two scores on opposite sides of a BF16 rounding midpoint."""
    query = np.zeros((8, 32, 68), dtype="u1")
    query[..., 64:] = 127
    query[:, 0, 0] = 0x02
    query[:, 1, 0] = 0x30
    query[:, 1, 1] = 0x01
    weights = np.zeros((8, 32), dtype="<f4")
    weights[:, 0] = -(2.0**-25)
    weights[:, 1] = 1.15625

    keys = np.zeros((513, 64), dtype="u1")
    scales = np.full((513, 4), 127, dtype="u1")
    keys[:511, 0] = 0x40
    # The second head contributes 0.875 * 1.15625 at both positions.
    # Only position 511 carries the small negative first-head term.
    keys[511:513, 0] = [0x24, 0x20]
    keys[511:513, 1] = 0x01
    scales[511:513, 0] = 126
    return query, weights, keys, scales


def rounding_recheck_sample():
    query, weights, keys, scales = rounding_cutoff_fixture()
    start = len(keys) - 1
    pages = (start + len(query) + 127) // 128
    codes = np.zeros((pages * 128, 64), dtype="u1")
    scale_bytes = np.full((pages * 128, 4), 127, dtype="u1")
    codes[: len(keys)] = keys
    scale_bytes[: len(scales)] = scales
    combined = np.concatenate((codes.reshape(-1, 512), scale_bytes.reshape(-1, 32)), axis=1)
    blocks = [np.arange((start + t + 8) // 8, dtype="<i4") for t in range(len(query))]
    return dict(
        start=start,
        ratio=1,
        query_codes=query,
        scan_weights=weights,
        combined_k=combined,
        combined_pages=np.arange(pages, dtype="<u4"),
        candidate_blocks=blocks,
    )


def sample(ratio):
    start = 8 if ratio == 1 else 1
    root = generated("c1" if ratio == 1 else "c2")
    seed = 41083
    rng = np.random.default_rng(seed + ratio)
    y = bf16(rng.uniform(-1.0, 1.0, ((start + 8) // ratio - start // ratio, 512)))
    codes = rng.integers(0, 256, (8, 32, 68), dtype="u1")
    codes[..., 64:] = rng.integers(122, 128, (8, 32, 4), dtype="u1")
    return dict(
        **cache_sample(root),
        latent=y,
        scan_weights=rng.normal(size=(8, 32)).astype("<f4") / 64,
        query_codes=codes,
        seed=seed,
        start=start,
        ratio=ratio,
        history=fixture(seed, ratio, start),
    )


def with_history(data, case, ratio, recheck):
    starts = {
        "cross_page_top512": 1023,
        "candidate_capacity": 16401,
        "history_513": 513,
        "history_16401": 16401,
        "history_128k": 131072 - 8,
    }
    if case not in starts:
        return data
    start = starts[case]
    hist = fixture(41083, ratio, start)
    pages = len(hist[0])
    rng = np.random.default_rng(start)
    pool = data["pool"]
    data.update(
        start=start,
        history=hist,
        table=rng.permutation(pages).astype("<u4"),
        pool=np.tile(pool, (pages * 128 // len(pool) + 1, 1))[: pages * 128].copy(),
    )
    if recheck:
        combined = rng.integers(0, 256, (pages * 16, 544), dtype="u1")
        combined[:, 512:] = rng.integers(122, 128, (pages * 16, 32), dtype="u1")
        # Deliberately unordered candidate lists, partial last block and one empty query.
        blocks = []
        for t in range(8):
            visible = (start + t + 1 + 7) // 8
            blocks.append(rng.permutation(visible)[: min(2048, visible)] if t else [])
        data.update(combined=combined, combined_pages=hist[1], blocks=blocks)
    return data


def reference_cache(data, ratio):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import updated_cache  # noqa: PLC0415

    return updated_cache(
        data["latent"],
        ratio,
        data["start"],
        data["table"],
        data["pool"],
        data["history"],
        data.get("index_projection"),
    )


def ordered_ids(scores, positions, cap, threshold_last=False):
    chosen = positions[np.lexsort((positions, -scores[positions]))[:cap]]
    if threshold_last and len(chosen) == cap:
        threshold = scores[chosen[-1]]
        return chosen[np.lexsort((chosen, scores[chosen] == threshold))]
    return np.sort(chosen)


def reindex_scores(query, weights, combined, combined_pages, blocks, visible, *, score_positions=position_scores):
    """Score the visible candidate positions of one token against the paged MXFP4 K records.

    Returns the scored positions and the score table over ``range(visible)``
    with ``-inf`` outside the candidates. The WSE selection check and the
    Recipes replay of the selection operator share this reference.
    """
    positions = np.arange(visible, dtype="<i4")
    positions = positions[np.isin(positions // 8, blocks)]
    physical = 128 * combined_pages[positions // 128] + positions % 128
    records = combined[physical // 8]
    row = np.arange(len(records))
    key = records[:, :512].reshape(-1, 8, 64)[row, physical % 8]
    scale = records[:, 512:].reshape(-1, 8, 4)[row, physical % 8]
    scores = np.full(visible, -np.inf, "f4")
    scores[positions] = score_positions(dequant(key, scale) @ query.T, weights)
    return positions, scores


def check_selection(  # noqa: PLR0912
    data,
    views,
    ratio,
    recheck,
    *,
    check_attention=True,
    ordered=False,
    cutoff_last=False,
    score_positions=position_scores,
):
    if recheck:
        q = data["query"]
        w = data["weight"]
    else:
        caches = data["read_only_cache"] if "read_only_cache" in data else reference_cache(data, ratio)
        split = data["history"][0]
        q = data["query_codes"]
        w = data["scan_weights"]
    q = q.reshape(8, 32, 68)
    decoded = dequant(q[..., :64], q[..., 64:])
    ids = []
    errors = []
    count = sum(a.size for tensor in views.values() for a in tensor.values())
    for t in range(8):
        visible = (data["start"] + t + 1) // ratio
        if recheck:
            pos, scores = reindex_scores(
                decoded[t],
                w[t],
                data["combined"],
                data["combined_pages"],
                data["blocks"][t],
                visible,
                score_positions=score_positions,
            )
        else:
            pos = np.arange(visible)
            phys = 128 * split[pos // 128] + pos % 128
            key, scale = caches["split_k"][phys], caches["split_s"][phys]
            scores = np.full(visible, -np.inf, "f4")
            scores[pos] = score_positions(dequant(key, scale) @ decoded[t].T, w[t])
        if data.get("observe_scores"):
            blocks = (visible + 7) // 8
            for stripe, owner in enumerate(LI_GROUPS[t]):
                first = 8 * (blocks * stripe // 15)
                end = min(visible, 8 * (blocks * (stripe + 1) // 15))
                local_scores = views["scan_scores"][owner].ravel()[: end - first]
                if not np.array_equal(local_scores, scores[first:end]):
                    errors.append(f"query {t} stripe {stripe}: BF16 position scores differ")
        root = LI_GROUPS[t][0]
        row = views["selected_positions"][root].view("<i4").ravel()
        if row[0] != min(len(pos), 512) or not validate_top(row[1:], scores, pos):
            errors.append(f"query {t}: invalid visible position, padding, count, duplicate or score threshold")
        ids.append(row[1 : 1 + row[0]])
        if ordered and not np.array_equal(ids[-1], ordered_ids(scores, pos, 512, cutoff_last)):
            errors.append(f"query {t}: selected positions differ in membership or publication order")
        if ratio == 1 and not recheck:
            maxima = np.maximum.reduceat(scores, np.arange(0, visible, 8))
            if visible % 8:
                maxima[-1] = np.inf
            blocks = views["candidate_blocks"][root].view("<i4").ravel()
            if blocks[0] != min(len(maxima), 2048) or not validate_top(blocks[1:], maxima, np.arange(len(maxima))):
                errors.append(f"query {t}: invalid candidate set or block threshold")
            if ordered and not np.array_equal(
                blocks[1 : 1 + blocks[0]], ordered_ids(maxima, np.arange(len(maxima)), 2048, cutoff_last)
            ):
                errors.append(f"query {t}: candidate block IDs differ in membership or publication order")
    if errors or not check_attention:
        return errors, count
    # Evaluate FA using the specific legal IDs and ordering selected on device.
    # All weights, queries, cache records and slots come from the independent input/reference.
    expected = result(dict(data, ids=ids)).reshape(16, 32, 512)
    for i, g in enumerate(FA_GROUPS):
        ref = expected[i]
        actual = views["attention"][g[0]]
        delta = actual.astype("f8") - ref
        if not (
            np.isfinite(delta).all()
            and (np.abs(delta) <= 0.002 + 0.016 * np.abs(ref)).all()
            and np.linalg.norm(delta) <= 0.008 * np.linalg.norm(ref.astype("f8"))
        ):
            errors.append(f"FA query {i // 2} half {i % 2} for the actual selection: max error {np.max(np.abs(delta))}")
    return errors, count


def scan_weights(data):
    owners = np.empty(120, dtype=int)
    for token, group in enumerate(LI_GROUPS):
        owners[list(group)] = token
    return bf16(data["scan_weights"])[owners, None, :]


def cache_outputs(data, ratio):
    caches = reference_cache(data, ratio)
    expected = dict(scan_weights=scan_weights(data), compressed_pool=caches["pool"][None])
    for name in ("split_k", "split_s", "combined_k"):
        expected[name] = np.broadcast_to(caches[name], (8, *caches[name].shape))
    return expected
