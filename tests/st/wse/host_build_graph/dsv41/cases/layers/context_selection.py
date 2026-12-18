# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU producer records for standalone and strict WSE layer tests."""

from dataclasses import replace

import numpy as np

from ..common.golden import indexer, layer_math
from ..common.golden.index_search import dequant, position_scores
from ..common.golden.numerics import bf16, mx_decode, rms_norm
from ..common.golden.quant import quantize
from ..common.golden.retrieval import ordered_ids


def reindex_sample(index, seed):
    return dict(index, operands=indexer.operands(seed), qweights=[indexer.qweights(seed, head) for head in range(32)])


def _c1_front(inputs):
    """Replay only the prefix of evaluate_recipes needed to build an index input."""
    x, pre, fn, gamma, scale, bias, w, ws = inputs.front[0]
    hidden = layer_math._recipes_hc_pre_rms(x, pre, fn, gamma, scale, bias)["norm"]
    encoded = mx_decode(*quantize(hidden, "ocp_e4m3")).astype(np.float64)
    qa = bf16((encoded @ mx_decode(w, ws).astype(np.float64).T).astype(np.float32))
    return hidden, rms_norm(qa, inputs.front[1], eps=1e-20)


def _source_scores(cfg, index, hidden, qr, cache):
    """Use the same projections and BF16 position scores as the original indexer."""
    _, _, ww, _, _, _, _, cs_q = index["operands"]
    packet = layer_math.recipes_query_packet(mx_decode(*quantize(qr, "ocp_e4m3")), index["qweights"], cs_q, cfg)
    queries = dequant(packet[..., :64], packet[..., 64:])
    weights = bf16((bf16(hidden).astype(np.float64) @ ww.astype(np.float64).T).astype(np.float32) / np.float32(64.0))
    pages = index["history"][0]
    for token, query in enumerate(queries):
        positions = np.arange((cfg["index_start"] + token + 1) // cfg["index_ratio"], dtype="<i4")
        slots = 128 * pages[positions // 128] + positions % 128
        keys = dequant(cache["split_k"][slots], cache["split_s"][slots])
        yield position_scores(keys @ query.T, weights[token])


def _c2_source(inputs):
    cfg = dict(inputs.options, layer=2)
    _, mix, _, qr = layer_math.front(cfg, inputs.front)
    cache = layer_math.source_cache(cfg, mix["norm"], inputs.attention, inputs.index)
    scores = _source_scores(cfg, inputs.index, mix["norm"], qr, cache)
    ids = [ordered_ids(row, np.arange(len(row), dtype="<i4"), 512, threshold_last=True) for row in scores]
    return cache, ids


def c2_outputs(inputs):
    """Pass L2's Top-512 to the existing C2 attention path that accepts explicit IDs.

    The short full-scan path enumerates every visible position. Select the
    reuse path only for attention, keeping L2 weights, window and cache outputs.
    """
    cache, ids = _c2_source(inputs)
    attention = replace(inputs, options=dict(inputs.options, layer=3), incoming=dict(pool=cache["pool"], ids=ids))
    result = layer_math.evaluate(attention)
    return layer_math.layer_outputs(inputs, dict(result, **cache))


def _candidate_blocks(scores):
    # The retrieval contract always retains a partially filled last block.
    maxima = np.maximum.reduceat(scores, np.arange(0, len(scores), 8))
    if len(scores) % 8:
        maxima[-1] = np.inf
    return ordered_ids(maxima, np.arange(len(maxima), dtype="<i4"), 2048)


def c1_full(inputs, *, wse_mhc=False):
    """Keep the original Top-512 and compute the additional block handoff over all visible keys."""
    result = layer_math.evaluate_recipes(inputs, wse_mhc=wse_mhc)
    hidden, qr = _c1_front(inputs)
    scores = _source_scores(inputs.options, inputs.index, hidden, qr, result)
    result["candidates"] = [_candidate_blocks(row) for row in scores]
    return result


def cpu_predecessor(inputs):
    """Recompute only the producer stages, without accessing incoming device buffers."""
    cfg = inputs.options
    layer = cfg["layer"]
    table = inputs.attention["table"].copy()
    if layer == 3:
        cache, ids = _c2_source(inputs)
        return dict(pool=cache["pool"], table=table, ids=ids)
    if layer not in (24, 25):
        raise ValueError(f"no CPU predecessor for L{layer}")
    # L24 has private projections. Recover the source scan from the L20 seed.
    index = reindex_sample(inputs.index, cfg["index_seed"]) if layer == 24 else inputs.index
    hidden, qr = _c1_front(inputs)
    source = dict(cfg, layer=20)
    cache = layer_math._recipes_source_cache(source, hidden, inputs.attention, index)
    scores = _source_scores(source, index, hidden, qr, cache)
    blocks = layer_math.headers([_candidate_blocks(row) for row in scores], 2048).view("<i4")[:, 0]
    scan = dict(
        candidates=blocks[:, 1:],
        lengths=blocks[:, 0],
        combined=[cache["combined_k"]] * 8,
        combined_pages=index["history"][1].copy(),
    )
    if layer == 24:
        return dict(
            pool=cache["pool"],
            table=table,
            **scan,
            read_only_cache=dict(split_k=cache["split_k"], split_s=cache["split_s"]),
            index_cache_basis=cfg["index_history_basis"],
        )
    reindex = reindex_sample(index, cfg["index_seed"] + 4)
    ids = layer_math._recipes_select_ids(dict(cfg, layer=24), qr, hidden, reindex, None, None, None, scan, layer=24)
    return dict(pool=cache["pool"], table=table, ids=ids)


def cpu_inputs(inputs):
    return replace(inputs, incoming=cpu_predecessor(inputs))
