# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for c1_retrieval."""

import json
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import (
    dequant,
    main_cache_encoding,
    position_scores,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.retrieval import sample, scan_weights


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


SPARSE_ATTN = Tolerance(0.003, 0.03, 0.0, "deepseek_v4_1_flash/sparse_attention.py:multirow output")
K_DEQUANT = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:k_cache dequant")
FP4_BYTE_MATCH_RATIO = 0.01  # >99% packed-byte match (custom-npu_swiglu_group_quant.md:180)


def measure(actual, expected, tolerance=None):
    """Compare one logical tensor and return JSON-serializable evidence."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    if tolerance is None:
        mask = actual != expected
        errors = int(np.count_nonzero(mask))
        first = list(map(int, np.argwhere(mask)[0])) if errors else None
        return dict(passed=errors == 0, elements=size, bad=errors, allowed=0, first=first)
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        return dict(passed=False, elements=size, reason="non-finite values", source=tolerance.source)
    value = actual.astype("f4", copy=False)
    reference = expected.astype("f4", copy=False)
    error = np.abs(value - reference)
    metrics = tolerance._asdict()
    mask = error > tolerance.atol + tolerance.rtol * np.abs(reference)
    allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    reference_norm = float(np.linalg.norm(reference.astype("f8").ravel()))
    error_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = error_norm / reference_norm if reference_norm else (None if error_norm else 0.0)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        max_abs=float(error.max(initial=0)),
        nrms=nrms,
        first=first,
        **metrics,
    )


def measure_fp4_bytes(actual, expected, max_error_ratio=FP4_BYTE_MATCH_RATIO):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    mask = actual != expected
    bad = int(np.count_nonzero(mask))
    allowed = round(max_error_ratio * size)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        first=first,
        max_error_ratio=max_error_ratio,
        source="custom-npu_swiglu_group_quant.md:fp4 byte match >99%",
    )


def report(case, observations, extra_results=None):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    if extra_results:
        results.update(extra_results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def make_inputs(case):
    inputs = sample(1)
    if case == "history_513":
        inputs["observe_scores"] = True
    if case == "candidate_capacity":
        # Tie all complete blocks for one query; the partial tail still wins.
        inputs["scan_weights"][0] = 0
    inputs = retrieval.with_history(inputs, case, 1, False)
    inputs["read_only_cache"] = retrieval.reference_cache(inputs, 1)
    return inputs


def logical_inputs(inputs):
    return dict(
        pool=inputs["pool"],
        table=inputs["table"],
        latent=inputs["latent"],
        scan_weights=inputs["scan_weights"],
        query_codes=inputs["query_codes"],
        start=inputs["start"],
        ratio=inputs["ratio"],
        history=inputs["history"],
        index_projection=inputs.get("index_projection"),
    )


def compute_caches(logical, *, fused_k=False):
    """Independent Recipes cache update: dense K projection, eps=1e-20 RMSNorm, BF16 RoPE, Formula-B RNE FP4."""
    split, combined, w_key, g_key, cs, hist, scales = logical["history"]
    if logical["index_projection"] is not None:
        w_key, g_key, cs = logical["index_projection"]
    y = logical["latent"]
    n = len(y)
    pos = np.arange(logical["start"] // logical["ratio"], logical["start"] // logical["ratio"] + n)
    pool = logical["pool"].copy()
    cs_bf16 = bf16(cs)

    def rotate_tail(a, angles):
        v = a.copy()
        u = a[:, -64::2]
        w = a[:, -63::2]
        v[:, -64::2] = bf16(u * angles[:n, :, 0] - w * angles[:n, :, 1])
        v[:, -63::2] = bf16(w * angles[:n, :, 0] + u * angles[:n, :, 1])
        return v

    for slot, row in zip(128 * logical["table"][pos // 128] + pos % 128, rotate_tail(y, cs_bf16)):
        pool[slot] = np.frombuffer(main_cache_encoding(row), "u1")

    key_proj = bf16((y.astype(np.float64) @ w_key.astype(np.float64).T).astype(np.float32))
    # The fused CANN K prologue takes FP32 RoPE angles, publishes BF16, and
    # chooses the lower-magnitude E2M1 code at a midpoint.
    key_angles = cs if fused_k else cs_bf16
    key = rotate_tail(rms_norm(key_proj, g_key, eps=1e-20), key_angles)
    packed = fp4_pack(key, "k" if fused_k else None)

    rows = len(split) * 128
    k = np.full((rows, 64), 0xA5, "u1")
    s = np.full((rows, 4), 0xA5, "u1")
    both = np.full((rows // 8, 544), 0xA5, "u1")
    for i, row in enumerate(np.concatenate((np.concatenate((hist, scales), axis=1), packed))):
        slot = 128 * int(split[i // 128]) + i % 128
        k[slot] = row[:64]
        s[slot] = row[64:]
        slot = 128 * int(combined[i // 128]) + i % 128
        g, j = divmod(slot, 8)
        both[g, 64 * j : 64 * j + 64] = row[:64]
        both[g, 512 + 4 * j : 516 + 4 * j] = row[64:]
    return dict(pool=pool, split_k=k, split_s=s, combined_k=both)


def compute_scores(logical, caches, *, bf16_accumulation=False):
    """Independent Recipes FP32 Lightning Indexer scoring: ReLU(K @ Q^T) @ w."""
    split = logical["history"][0]
    q = logical["query_codes"].reshape(8, 32, 68)
    decoded_q = dequant(q[..., :64], q[..., 64:])
    w = logical["scan_weights"]
    per_query = []
    for t in range(8):
        visible = (logical["start"] + t + 1) // logical["ratio"]
        pos = np.arange(visible)
        phys = 128 * split[pos // 128] + pos % 128
        key_val = dequant(caches["split_k"][phys], caches["split_s"][phys])
        qk = key_val @ decoded_q[t].T
        scores = position_scores(qk, w[t]) if bf16_accumulation else np.maximum(qk, np.float32(0.0)) @ w[t]
        per_query.append(scores.astype(np.float32))
    return per_query


def reference(inputs):
    return {"scan_weights": scan_weights(inputs)}


def check_precision(case, views):
    inputs = make_inputs(case)
    observations = {}
    extra = {}

    if "scan_weights" in views:
        observations["scan_weights"] = gather(views["scan_weights"]), scan_weights(inputs), None
    cache_names = ("compressed_pool", "split_k", "split_s", "combined_k")
    if any(name in views for name in cache_names):
        logical = logical_inputs(inputs)
        caches = compute_caches(logical)
        if "compressed_pool" in views:
            observations["compressed_pool"] = gather(views["compressed_pool"]), caches["pool"][None], None
        split_pages, combined_pages = logical["history"][:2]
        n_new = len(logical["latent"])
        new_pos = np.arange(logical["start"] // logical["ratio"], logical["start"] // logical["ratio"] + n_new)
        new_split_slots = 128 * split_pages[new_pos // 128] + new_pos % 128
        for name in ("split_k", "split_s", "combined_k"):
            if name in views:
                all_views = gather(views[name])
                if name == "split_k":
                    extra["split_k_new_bytes"] = measure_fp4_bytes(
                        all_views[0, new_split_slots], caches["split_k"][new_split_slots]
                    )
                    untouched = np.ones(len(caches["split_k"]), dtype=bool)
                    untouched[new_split_slots] = False
                    if np.any(untouched):
                        observations["split_k_untouched"] = all_views[0, untouched], caches["split_k"][untouched], None
                elif name == "combined_k":
                    new_comb_slots = 128 * combined_pages[new_pos // 128] + new_pos % 128
                    actual_new = np.stack(
                        [all_views[0, s // 8, 64 * (s % 8) : 64 * (s % 8) + 64] for s in new_comb_slots]
                    )
                    expect_new = np.stack(
                        [caches["combined_k"][s // 8, 64 * (s % 8) : 64 * (s % 8) + 64] for s in new_comb_slots]
                    )
                    extra["combined_k_new_bytes"] = measure_fp4_bytes(actual_new, expect_new)
                else:
                    observations[name] = all_views[0], caches[name], None
                for idx in range(1, len(all_views)):
                    if not np.array_equal(all_views[idx], all_views[0]):
                        observations[f"{name}_replica_{idx}"] = all_views[idx], all_views[0], None
        if "split_k" in views and "split_s" in views:
            actual_k = gather(views["split_k"])[0]
            actual_s = gather(views["split_s"])[0]
            observations["split_k_dequant"] = (
                dequant(actual_k[new_split_slots], actual_s[new_split_slots]),
                dequant(caches["split_k"][new_split_slots], caches["split_s"][new_split_slots]),
                K_DEQUANT,
            )

    return report(case, observations, extra)


def check_selection(case, views):
    return selection_reference(make_inputs(case), views)


def selection_reference(inputs, views):
    return retrieval.check_selection(inputs, views, 1, False, check_attention=False, ordered=True)
