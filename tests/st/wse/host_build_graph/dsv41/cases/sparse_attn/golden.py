# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for sparse_attn."""

import json
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import c1_reuse_attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.inputs import Inputs, Tensor

QUERIES = 8
HEADS = 64
HEAD_DIM = 512
WINDOW_ROWS = 128
CACHE_ROWS = 640
TOPK = 512
HEADS_PER_GROUP = 32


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


def report(case, observations):
    """Return the final_check verdict and emit the per-observation evidence."""
    results = {name: measure(*values) for name, values in observations.items()}
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def _e2m1(x):
    v = np.abs(np.asarray(x, dtype="<f4"))
    n = np.where(
        v <= 0.25,
        0,
        np.where(
            v < 0.75,
            1,
            np.where(
                v <= 1.25,
                2,
                np.where(
                    v < 1.75,
                    3,
                    np.where(
                        v <= 2.5,
                        4,
                        np.where(v < 3.5, 5, np.where(v <= 5.0, 6, 7)),
                    ),
                ),
            ),
        ),
    )
    return (n | ((np.asarray(x) < 0).astype(np.uint8) << 3)).astype(np.uint8)


def _quantize_window(window):
    codes, scales = mx_quantize(window)
    record = np.empty((window.shape[0], HEAD_DIM + HEAD_DIM // 32 * 2), np.uint8)
    record[:, :HEAD_DIM] = codes
    record[:, HEAD_DIM:] = (scales.astype("<u2") << 7).view(np.uint8).reshape(window.shape[0], HEAD_DIM // 32 * 2)
    return record


def _quantize_cache(cache):
    x = np.asarray(cache, dtype="<f4")
    bits = (bf16(x).view("<u4") >> 16).astype("<u2")
    rows = x.shape[0]
    groups = HEAD_DIM // 16
    record = np.empty((rows, HEAD_DIM // 2 + groups * 2), np.uint8)
    for g in range(groups):
        chunk = bits[:, 16 * g : 16 * g + 16]
        emax = ((chunk >> 7) & 255).max(axis=1)
        scale = np.where(
            emax == 255,
            np.uint16(0x7F81),
            np.where(emax > 2, (emax.astype("<u2") - 2) << 7, np.uint16(0)),
        )
        inv_bits = (np.uint16(0x7F00) - scale).astype("<u2")
        inv = (inv_bits.astype("<u4") << 16).view("<f4")
        values = ((chunk.astype("<u4") << 16).view("<f4")) * inv[:, None]
        codes = _e2m1(values)
        record[:, 8 * g : 8 * g + 8] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        record[:, HEAD_DIM // 2 + 2 * g : HEAD_DIM // 2 + 2 * g + 2] = scale.view(np.uint8).reshape(rows, 2)
    return record


def _case(case):
    if case in ("dense128", "rounding_sink"):
        return 42001, 0, 0
    if case == "hybrid640":
        return 42002, CACHE_ROWS, TOPK
    raise ValueError("unknown sparse_attn case: " + str(case))


def fixture(case):
    seed, cache_rows, topk = _case(case)
    rng = np.random.default_rng(seed)
    q = bf16(rng.normal(0.0, 0.5, (QUERIES, HEADS, HEAD_DIM)).astype("<f4"))
    window = _quantize_window(bf16(rng.normal(0.0, 0.5, (WINDOW_ROWS, HEAD_DIM)).astype("<f4")))
    cache = (
        _quantize_cache(bf16(rng.normal(0.0, 0.5, (cache_rows, HEAD_DIM)).astype("<f4")))
        if cache_rows
        else np.zeros((0, HEAD_DIM // 2 + HEAD_DIM // 16 * 2), np.uint8)
    )
    sink = rng.uniform(-0.5, 0.5, HEADS).astype("<f4")
    window_slots = np.tile(np.arange(WINDOW_ROWS, dtype="<i4"), (QUERIES, 1))
    cache_ids = np.full((QUERIES, topk), -1, "<i4")
    table = np.arange(cache_rows // 128, dtype="<u4")[::-1].copy()
    if case == "rounding_sink":
        q.fill(0)
        sink.fill(0)
        values = np.ones((WINDOW_ROWS, HEAD_DIM), dtype="<f4")
        values[32] = 4
        window = _quantize_window(values)
        window_slots.fill(-1)
        window_slots[:, 0] = 0
        window_slots[:, 32] = 32
        window_slots[-1].fill(-1)
    if topk:
        for query in range(QUERIES):
            cache_ids[query] = rng.permutation(cache_rows)[:topk]
    return dict(q=q, window=window, window_slots=window_slots, cache=cache, cache_ids=cache_ids, table=table, sink=sink)


def make_inputs(case):
    data = fixture(case)
    return Inputs(
        q=Tensor(("query", "head", "dim"), data["q"], "bf16"),
        window=Tensor(("slot", "byte"), data["window"], "u8"),
        window_slots=Tensor(("query", "position"), data["window_slots"], "i32"),
        cache=Tensor(("slot", "byte"), data["cache"], "u8"),
        cache_ids=Tensor(("query", "position"), data["cache_ids"], "i32"),
        table=Tensor(("page",), data["table"], "u32"),
        sink=Tensor(("head",), data["sink"], "fp32"),
    )


def logical_arrays(data):
    cache = data["cache"]
    cache_ids = data["cache_ids"]
    return dict(
        q=data["q"].astype("<f4"),
        window=data["window"],
        visible=data["window_slots"],
        sink=data["sink"],
        pool=cache if cache.shape[0] else None,
        table=data["table"] if cache.shape[0] else None,
        ids=cache_ids if cache_ids.shape[1] else None,
    )


def logical_reference(logical):
    ids = [row[row >= 0] for row in logical["ids"]] if logical["ids"] is not None else None
    return c1_reuse_attention(
        logical["q"],
        logical["window"],
        logical["visible"],
        logical["sink"],
        logical["pool"],
        logical["table"],
        ids,
    )


def logical_inputs(inputs):
    return logical_arrays(
        {name: inputs[name].data for name in ("q", "window", "window_slots", "cache", "cache_ids", "table", "sink")}
    )


def reference(inputs):
    attention = logical_reference(logical_inputs(inputs))
    return dict(attention=attention.reshape(16, HEADS_PER_GROUP, HEAD_DIM))


def check_precision(case, views):
    expected = logical_reference(logical_inputs(make_inputs(case)))
    actual = gather(views["attention"]).reshape(expected.shape)
    rule = None if case == "rounding_sink" else SPARSE_ATTN
    return report(case, {"attention": (actual, expected, rule)})
