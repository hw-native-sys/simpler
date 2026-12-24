# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference for grouped MXFP8 WO-A and WO-B."""

import json

import numpy as np

from ..common.golden.generated_inputs import generated
from ..common.golden.numerics import bf16, mx_decode
from ..common.golden.projection import logical_wo_weights, recipes_wo, wo_capture
from ..common.golden.quant import quantize
from ..common.golden.tolerances import O_PROJECTION

ATOL = O_PROJECTION.atol
RTOL = O_PROJECTION.rtol
MAX_ERROR_RATIO = O_PROJECTION.max_error_ratio


def make_inputs(case):
    root = generated("wo")
    rng = np.random.default_rng(4197)
    codes, scales = quantize(bf16(rng.normal(size=(8, 64, 512))), "ocp_e4m3")
    if case == "native_grouped_projection":
        codes = np.fromfile(root / "D99/x.bin", "u1").reshape(8, 64, 512)
        scales = np.fromfile(root / "D99/x_scale.bin", "u1").reshape(8, 64, 16)

    return dict(codes=codes, scales=scales, **wo_capture(root))


def logical_inputs(inputs):
    return dict(codes=inputs["codes"], scales=inputs["scales"], **logical_wo_weights(inputs))


def compute(codes, scales, wa, sa, wb, sb):
    activation = mx_decode(codes, scales).reshape(len(codes), 8, 4096)
    return recipes_wo(activation, wa, sa, wb, sb)


def reference(inputs):
    value = compute(**logical_inputs(inputs))
    return dict(attention_out=value.reshape(8, 80, 64).transpose(1, 0, 2))


def compare_output(actual, expected):
    """Apply upstream ratio_allclose to one logical BF16 output."""
    if actual.shape != expected.shape:
        return dict(passed=False, elements=0, actual_shape=actual.shape, expected_shape=expected.shape)
    actual = actual.astype(np.float32, copy=False)
    expected = expected.astype(np.float32, copy=False)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return dict(passed=False, elements=expected.size, reason="non-finite output")
    error = np.abs(actual - expected)
    tolerance = ATOL + RTOL * np.abs(expected)
    flat = np.flatnonzero(error > tolerance)
    allowed = round(MAX_ERROR_RATIO * expected.size)
    first = tuple(map(int, np.unravel_index(flat[0], expected.shape))) if flat.size else None
    ref_norm = float(np.linalg.norm(expected.astype(np.float64).ravel()))
    err_norm = float(np.linalg.norm(error.astype(np.float64).ravel()))
    return dict(
        passed=flat.size <= allowed,
        elements=expected.size,
        bad=int(flat.size),
        allowed=allowed,
        atol=ATOL,
        rtol=RTOL,
        max_error_ratio=MAX_ERROR_RATIO,
        max_abs=float(error.max(initial=0)),
        nrms=err_norm / ref_norm if ref_norm else (None if err_norm else 0.0),
        first=first,
        actual=float(actual[first]) if first is not None else None,
        expected=float(expected[first]) if first is not None else None,
        first_abs_error=float(error[first]) if first is not None else None,
        first_tolerance=float(tolerance[first]) if first is not None else None,
    )


def check_precision(case, views):
    expected = compute(**logical_inputs(make_inputs(case)))
    shards = views.get("attention_out", {})
    if shards.keys() != set(range(80)) or any(value.shape != (8, 64) for value in shards.values()):
        result = dict(passed=False, elements=0, received_blocks=sorted(shards), expected_block_shape=(8, 64))
    else:
        actual = np.stack([shards[block] for block in sorted(shards)], axis=1).reshape(expected.shape)
        result = compare_output(actual, expected)
    print(json.dumps(dict(case=case, observations={"attention_out": result}), sort_keys=True), flush=True)
    errors = [] if result["passed"] else [f"{case} attention_out: {result}"]
    return errors, result["elements"]
