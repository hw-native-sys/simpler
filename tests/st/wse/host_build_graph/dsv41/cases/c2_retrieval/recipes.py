# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the production K writer, QLI and mixed-quant MLA on the C2 fixtures."""

from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.c2_retrieval import golden
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import index_retrieval as index_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import attend
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_replay import (
    measure_candidate_blocks,
    replay_layer_index,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import measure_topk
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import ordered_ids
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.sparse_inputs import make_sample
from tests.st.wse.host_build_graph.dsv41.cases.layers import c2_recipes


def prepare(case):
    fixture = golden.make_inputs(case)
    inputs = index_math.logical_inputs(fixture)
    sparse = make_sample("c2" if inputs["ratio"] == 2 else "c1")
    inputs.update(
        q=(sparse["q"].astype("<u4") << 16).view("<f4"),
        window=sparse["window"],
        visible=sparse["visible"],
        sink=sparse["sink"],
    )
    caches = fixture["read_only_cache"]
    scores = index_math.compute_scores(inputs, caches, bf16_accumulation=True)
    inputs["scored"] = [(row, np.arange(len(row))) for row in scores]
    selected = [ordered_ids(row, positions, 512, threshold_last=True) for row, positions in inputs["scored"]]
    fixed_ids = np.full((len(selected), 512), -1, dtype="<i4")
    for token, positions in enumerate(selected):
        fixed_ids[token, : len(positions)] = positions
    inputs["fixed_ids"] = fixed_ids
    attention = attend(
        inputs["q"],
        inputs["window"],
        inputs["visible"],
        inputs["sink"],
        caches["pool"],
        inputs["table"],
        selected,
        mode="a5_mla",
    )
    return inputs, dict(caches, attention=attention)


def physical_slots(table, positions):
    return 128 * table[positions // 128] + positions % 128


def write_index(engine, latent, history, start, ratio, projection=None):
    """Initialize only historical rows. The fused K operator must append the new rows."""
    from cann_ops_transformer.ops.ds41 import indexer_prologue_k  # noqa: PLC0415
    from models.deepseek_v4_1.models.modules.indexer import Indexer  # noqa: PLC0415

    torch = engine.torch
    split, combined, wk, gamma, cs, codes, scales = history
    if projection is not None:
        wk, gamma, cs = projection
    if len(codes) != start // ratio:
        raise ValueError("history must end at the first new compressed position")
    rows = np.arange(len(codes))
    slots = physical_slots(split, rows)
    k = np.full((len(split) * 128, 64), 0xA5, "u1")
    s = np.full((len(split) * 128, 4), 0xA5, "u1")
    k[slots], s[slots] = codes, scales
    both = np.full((len(combined) * 16, 544), 0xA5, "u1")
    group, off = np.divmod(physical_slots(combined, rows), 8)
    both[group[:, None], 64 * off[:, None] + np.arange(64)] = codes
    both[group[:, None], 512 + 4 * off[:, None] + np.arange(4)] = scales
    k_cache = engine.tensor(k.reshape(-1, 128, 1, 64))
    s_cache = engine.tensor(s.reshape(-1, 128, 1, 4))
    packed = engine.tensor(both.reshape(-1, 16, 1, 544))
    weight = engine.npu.npu_format_cast(engine.tensor(wk, torch.bfloat16).contiguous(), 29)
    context = SimpleNamespace(
        wk=SimpleNamespace(input_size=wk.shape[1], weight=weight),
        k_norm=SimpleNamespace(weight=engine.tensor(gamma, torch.float32)),
        rope_head_dim=64,
        eps=RMS_NORM_EPS,
        indexer_prologue_k_op=indexer_prologue_k,
    )
    cos, sin = (engine.tensor(np.repeat(cs[: len(latent), :, lane], 2, axis=1), torch.float32) for lane in (0, 1))
    pos = len(codes) + np.arange(len(latent))
    for mode, table, cache, scale in ((0, split, k_cache, s_cache), (1, combined, packed, None)):
        idx = engine.tensor(physical_slots(table, pos), torch.int64)
        Indexer.write_prologue_k(
            context, latent, cos, sin, cache, scale, idx, storage_mode=mode, combined_block_size=8 if mode else -1
        )
    return dict(
        split_k=k_cache.cpu().numpy().reshape(k.shape),
        split_s=s_cache.cpu().numpy().reshape(s.shape),
        combined_k=packed.cpu().numpy().reshape(both.shape),
    )


def write_pool(engine, kv, inputs):
    from models.deepseek_v4_1.models.modules.compressor import write_compressed_kv  # noqa: PLC0415

    pos = inputs["start"] // inputs["ratio"] + np.arange(len(kv))
    pool = engine.tensor(inputs["pool"])
    slots = engine.tensor(physical_slots(inputs["table"], pos), engine.torch.int32)
    write_compressed_kv(kv, slots, pool)
    return pool.cpu().numpy()


def execute(engine, inputs):
    latent = engine.tensor(inputs["latent"], engine.torch.bfloat16)
    projection = inputs["index_projection"]
    cache = write_index(engine, latent, inputs["history"], inputs["start"], inputs["ratio"], projection)
    angles = projection[2] if projection is not None else inputs["history"][4]
    kv = engine.rotate_tail(latent.unsqueeze(1), angles[: len(latent)])
    cache["pool"] = write_pool(engine, kv, inputs)
    scan = replay_layer_index(engine, dict(inputs, **cache, split_pages=inputs["history"][0]))
    return dict(cache, **scan)


def measure(inputs, actual, expected):
    results = {
        name: tolerances.measure(
            actual[name], value, tolerances.SPARSE_ATTENTION if name == "attention" else tolerances.EXACT
        )
        for name, value in expected.items()
    }
    scored = inputs["scored"]
    ids = actual["selected_ids"]
    results["selected_positions"] = measure_topk(ids, scored, source="QLI BF16 weighted Top-512")
    if inputs["ratio"] == 1:
        results["candidate_blocks"] = measure_candidate_blocks(
            actual["candidate_blocks"], actual["candidate_lengths"], scored
        )
    return results


if __name__ == "__main__":
    raise SystemExit(c2_recipes.main("c2_retrieval", golden.CASES, prepare, execute, measure))
