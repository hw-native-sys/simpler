# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent expected bytes for real 80-core outputs."""

from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import (
    bf16_bits,
    postprocess,
    project_partial,
    sum_partials,
)


def inputs():
    r = np.arange(256, dtype=np.float32).reshape(8, 32)
    return [(((-1 if rank % 2 else 1) * (rank + 1)) + (r % 17 - 8) / 32).astype("<f4") for rank in range(80)]


def projection_inputs():
    rng = np.random.default_rng(20261125)
    result = []
    for rank in range(80):
        x = bf16_bits(rng.integers(-4, 5, (8, 64)).astype(np.float32) / 8)
        w = bf16_bits(rng.integers(-4, 5, (64, 32)).astype(np.float32) / 8)
        result.append(dict(x=x, w=w))
    return result


def golden(mode, fixtures):
    partials = (project_partial(v["x"], v["w"]) for v in fixtures) if mode == "projection_pipeline" else fixtures
    return postprocess(sum_partials(partials))[None, ...]


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


WEIGHT_BF16 = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:weights_bf16")


def measure(actual, expected, tolerance=None):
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
    ref = expected.astype("f4", copy=False)
    error = np.abs(value - ref)
    metrics = tolerance._asdict()
    mask = error > tolerance.atol + tolerance.rtol * np.abs(ref)
    allowed = round(tolerance.max_error_ratio * size)
    bad = int(np.count_nonzero(mask))
    ref_norm = float(np.linalg.norm(ref.astype("f8").ravel()))
    err_norm = float(np.linalg.norm(error.astype("f8").ravel()))
    nrms = err_norm / ref_norm if ref_norm else (None if err_norm else 0.0)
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
