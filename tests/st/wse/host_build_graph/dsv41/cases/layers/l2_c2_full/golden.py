# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent WSE reference and pinned Recipes replay for C2 Full."""

from dataclasses import replace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math, recipes, tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import measure_topk
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference as reference,
)

from ...common.golden.tolerances import check
from ...common.golden.tolerances import layer_measure as measure
from .inputs import CASE_LAYERS, CASES, input_options, make_inputs

__all__ = ["CASE_LAYERS", "CASES", "input_options", "make_inputs", "reference", "check", "measure"]


# ── Results ───────────────────────────


def prepare(case):
    inputs = make_inputs(case)
    observations = {}
    expected = layer_math.layer_reference(inputs, a5_mla=True, a5_mhc=True, observations=observations)
    return inputs, dict(expected, **observations)


def select_and_attend(engine, inputs, qr, hidden, query, window, observations):
    from ...operators.c2_compressor.golden import compress  # noqa: PLC0415
    from ...operators.indexer_qw import golden as qw  # noqa: PLC0415
    from ...operators.retrieval import golden as retrieval  # noqa: PLC0415

    cfg = inputs.options
    start, ratio = cfg["index_start"], cfg["index_ratio"]
    _, _, ww, wk, wg, gamma, state, cs = inputs.index["operands"]
    history = inputs.index["history"]
    qweights = inputs.index["qweights"]
    if any(len(pair) != 2 for pair in qweights):
        raise ValueError("each indexer Q head requires a (weight, scale) pair")
    weights = np.concatenate([pair[0] for pair in qweights])
    scales = np.concatenate([pair[1] for pair in qweights])
    projected = qw.execute(
        engine, dict(x=engine.host(hidden), qr=engine.host(qr), ww=ww, cs=cs, q_weight=weights, q_scale=scales)
    )
    packet = np.concatenate((projected["index_q"], projected["index_scale"]), axis=-1)
    kv, latent, ring = compress(
        engine,
        dict(wk=wk, wg=wg, gamma=gamma, state=state, start=start),
        hidden,
        history[4],
        rms_norm_eps=engine.rms_norm_eps,
    )
    cache = retrieval.write_index(engine, latent, history, start, ratio)
    shared = dict(
        inputs.attention,
        start=start,
        ratio=ratio,
        split_pages=history[0],
        q=query,
        window=window,
        query_codes=packet,
        scan_weights=projected["index_weights"],
    )
    cache["pool"] = retrieval.write_pool(engine, kv, shared)
    scan = retrieval.replay_layer_index(engine, dict(shared, **cache))
    ids = scan["selected_ids"].reshape(len(query), -1)
    observations.update(
        projected, query=query, latent=engine.host(latent), attention=scan["attention"], selected_ids=ids
    )
    cache.update(carry=engine.host(ring[0, 0]), ids=[row[row >= 0] for row in ids])
    return cache, scan["attention"]


def execute(engine, inputs):
    observations = {}
    if inputs.engram is not None:
        from ...operators.engram import golden as engram  # noqa: PLC0415

        operands, gamma = inputs.front
        y = engram.execute(engine, dict(inputs.engram, x=operands[0]))["y"]
        observations["engram_y"] = y
        residual = y.reshape(engram.OWNERS, len(operands[0]), engram.STREAMS, engram.SHARD)
        residual = residual.transpose(1, 2, 0, 3).reshape(operands[0].shape)
        inputs = replace(inputs, front=((residual, *operands[1:]), gamma))

    def index_stage(*args):
        return select_and_attend(*args, observations)

    outputs = recipes.execute(engine, inputs, index_stage=index_stage, observations=observations)
    return dict(outputs, **observations)


def measure_replay(inputs, actual, expected):
    from ...operators.indexer_qw import golden as qw  # noqa: PLC0415

    results = {}
    scores, counts = expected["scores"], expected["visible_counts"]
    if len(scores) != len(counts):
        raise ValueError("scores and visible_counts length mismatch")
    scored = [(row[:n], np.arange(n)) for row, n in zip(scores, counts)]
    results["selected_positions"] = measure_topk(actual["selected_ids"], scored, source="C2 QLI BF16 Top-512")
    rules = dict(
        qw.RULES,
        query=tolerances.QKV_BF16,
        attention=tolerances.SPARSE_ATTENTION,
        attention_out=tolerances.O_PROJECTION,
    )
    for name, ref in expected.items():
        if name in ("scores", "visible_counts", "selected_positions"):
            continue
        if name in rules:
            results[name] = tolerances.measure(actual[name], ref, rules[name])
        elif name in ("c2_state", "weights") or "_weight_" in name:
            results[name] = recipes.measure_tensor(actual[name], ref, state=True)
        elif name in ("latent", "engram_y") or name.endswith("_result"):
            results[name] = recipes.measure_tensor(actual[name], ref)
        else:
            results[name] = tolerances.measure(actual[name], ref, tolerances.EXACT)
    return results


if __name__ == "__main__":
    raise SystemExit(recipes.c2_main("l2_c2_full", CASES, prepare, execute, measure_replay))
