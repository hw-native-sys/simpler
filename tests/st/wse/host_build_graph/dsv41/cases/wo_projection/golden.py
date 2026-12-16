# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU reference for grouped MXFP8 WO-A and WO-B, following the Recipes Wo path."""

import json

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import recipes_wo
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import O_PROJECTION

# The standalone WO-A + WO-B output rule, PyPTO-Lib o_proj.py compare_o_proj.
# The operator replay compares the same quantity with the same rule.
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

    def file(name, shape):
        return np.memmap(root / name, mode="r", dtype="u1", shape=shape)

    return dict(
        codes=codes,
        scales=scales,
        wa=file("D99/w_nz.bin", (8, 32, 4096, 32)),
        sa=file("D99/w_scale.bin", (8, 64, 1024, 2)),
        wb=file("D102/w_nz.bin", (160, 8192, 32)),
        sb=file("D102/w_scale.bin", (128, 5120, 2)),
    )


def logical_inputs(inputs):
    return dict(
        codes=inputs["codes"],
        scales=inputs["scales"],
        wa=inputs["wa"].transpose(0, 1, 3, 2).reshape(8, 1024, 4096),
        sa=inputs["sa"].transpose(0, 2, 1, 3).reshape(8, 1024, 128),
        wb=inputs["wb"].transpose(0, 2, 1).reshape(5120, 8192),
        sb=inputs["sb"].transpose(1, 0, 2).reshape(5120, 256),
    )


def compute(codes, scales, wa, sa, wb, sb):
    activation = mx_decode(codes, scales).reshape(len(codes), 8, 4096)
    # The same Wo reference as the L24/L25 layer Golden.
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
