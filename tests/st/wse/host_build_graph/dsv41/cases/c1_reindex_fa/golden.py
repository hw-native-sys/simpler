# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for c1_reindex_fa."""

import json
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import retrieval
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import c1_reuse_attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant, position_scores
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import headers
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.sparse_inputs import make_sample
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS, LI_GROUPS

CASES = ("fixed_batch", "history_513", "history_16401", "history_128k", "score_rounding_top512")


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


SPARSE_ATTN = Tolerance(0.003, 0.03, 0.0, "deepseek_v4_1_flash/sparse_attention.py:multirow output")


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


def report(case, observations, extra_results=None):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    if extra_results:
        results.update(extra_results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def make_inputs(case):
    inputs = make_sample("c1")
    if case == "score_rounding_top512":
        recheck = retrieval.rounding_recheck_sample()
        table = recheck["combined_pages"]
        rows = 128 * len(table)
        pool = inputs["pool"]
        inputs.update(
            start=recheck["start"],
            ratio=recheck["ratio"],
            query=recheck["query_codes"],
            weight=recheck["scan_weights"],
            combined=recheck["combined_k"],
            combined_pages=table,
            blocks=recheck["candidate_blocks"],
            table=table,
            pool=np.tile(pool, ((rows + len(pool) - 1) // len(pool), 1))[:rows],
            check_order=True,
        )
        return inputs
    # Different visible subsets per token, including an empty history.
    inputs["blocks"] = [[], [0], [1], [0, 1], [1], [0], [1], [0, 1]]
    rng = np.random.default_rng(4124)
    q = rng.integers(0, 256, (8, 32, 68), dtype="u1")
    q[..., 64:] = 124
    k = rng.integers(0, 256, (16, 544), dtype="u1")
    k[:, 512:] = 125
    inputs.update(query=q, weight=rng.uniform(0.01, 0.05, (8, 32)).astype("<f4"), combined=k)
    inputs.update(ratio=1, start=8, combined_pages=np.array([0], "<u4"))
    inputs = retrieval.with_history(inputs, case, 1, True)
    if case == "history_128k":
        # Keep the first query empty. Put the last visible block first, including partial tails.
        for token, row in enumerate(inputs["blocks"][1:], 1):
            last = (inputs["start"] + token) // 8
            inputs["blocks"][token] = np.r_[last, row[row != last][: len(row) - 1]]
        inputs["weight"][1].fill(0)  # All visible candidates tie for this query.
    return inputs


def logical_inputs(inputs):
    return dict(
        q=(inputs["q"].astype("<u4") << 16).view("<f4"),
        window=inputs["window"],
        visible=inputs["visible"],
        sink=inputs["sink"],
        pool=inputs["pool"],
        table=inputs["table"],
        query=inputs["query"],
        weight=inputs["weight"],
        combined=inputs["combined"],
        combined_pages=inputs["combined_pages"],
        blocks=inputs["blocks"],
        start=inputs["start"],
        ratio=inputs["ratio"],
    )


def compute_scores(logical):
    """Independent QSLI BF16-FMA candidate-pool re-scoring: per-head BF16 FMA of ReLU(K @ Q^T) and w."""
    q = logical["query"].reshape(8, 32, 68)
    decoded_q = dequant(q[..., :64], q[..., 64:])
    w = logical["weight"].astype(np.float32)
    per_query = []
    for t in range(8):
        visible = (logical["start"] + t + 1) // logical["ratio"]
        pos = np.arange(visible)
        pos = pos[np.isin(pos // 8, logical["blocks"][t])]
        scores = np.full(visible, -np.inf, "f4")
        if len(pos):
            phys = 128 * logical["combined_pages"][pos // 128] + pos % 128
            rec = logical["combined"][phys // 8]
            rr = np.arange(len(rec))
            key = rec[:, :512].reshape(-1, 8, 64)[rr, phys % 8]
            scale = rec[:, 512:].reshape(-1, 8, 4)[rr, phys % 8]
            qk = dequant(key, scale) @ decoded_q[t].T
            scores[pos] = position_scores(qk, w[t])
        per_query.append((scores, pos))
    return per_query


def check_precision(case, views):
    inputs = make_inputs(case)
    if inputs.get("check_order"):
        return selection_reference(inputs, views)
    logical = logical_inputs(inputs)
    ids = [retrieval.ordered_ids(scores, pos, 512) for scores, pos in compute_scores(logical)]
    expected_rows = headers(ids, 512).view("<i4")[:, 0]
    actual_rows = np.stack([views["selected_positions"][group[0]].view("<i4").ravel() for group in LI_GROUPS])
    selection = measure(actual_rows, expected_rows)
    selection["source"] = "quant_sparse_lightning_indexer (BF16 FMA scores)"

    expected_attn = c1_reuse_attention(
        logical["q"],
        logical["window"],
        logical["visible"],
        logical["sink"],
        logical["pool"],
        logical["table"],
        ids,
    )
    actual_attn = np.stack([views["attention"][g[0]] for g in FA_GROUPS]).reshape(expected_attn.shape)
    return report(case, {"attention": (actual_attn, expected_attn, SPARSE_ATTN)}, {"selected_positions": selection})


def selection_reference(inputs, views):
    return retrieval.check_selection(
        inputs, views, 1, True, ordered=inputs.get("check_order", False), score_positions=position_scores
    )


reference = selection_reference
