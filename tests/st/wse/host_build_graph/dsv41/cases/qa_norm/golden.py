# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent CPU reference and logical comparisons for qa_norm."""

from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import qr_fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


QKV_BF16 = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/qkv_proj_rope.py:compare_qkv_output")
TAIL_BF16 = QKV_BF16._replace(max_error_ratio=0)
CASES = ("fixed_batch", "random", "boundary", "low_rms")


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


def compute(qa, gamma):
    return rms_norm(qa, gamma, eps=RMS_NORM_EPS)


def mx(values):
    return quantize(values, "ocp_e4m3")


def regression_inputs(case):
    if case == "low_rms":
        return np.full((8, 1280), 2.0**-12, dtype="<f4"), np.ones(1280, dtype="<f4")
    if case == "boundary":
        # Unit QA makes QR equal to Gamma, exposing the MX32 conversion boundaries.
        groups = np.zeros((40, 32), dtype="<f4")
        groups[1::4, :6] = [1, 1.0625, 1.1875, -1.0625, -1.1875, -0.0]  # ties
        groups[2::4, :5] = [1.9921875, 0.5, -0.5, 0.00048828125, -0.00048828125]  # clipping
        groups[3::4, :5] = [2, 1.9921875, -2, 2.0**-124, -(2.0**-124)]  # scale step and underflow
        groups[0, :2] = [2.0**-122, -(2.0**-122)]  # zero E8M0 scale for a nonzero peak
        return np.ones((8, 1280), dtype="<f4"), bf16(groups.ravel())

    rng = np.random.default_rng(41)
    qa = rng.normal(size=(8, 1280)).astype("<f4")
    gamma = rng.uniform(-2, 2, size=1280).astype("<f4")
    qa[0, -1] = 128
    qa[3] = 0
    return bf16(qa), bf16(gamma)


def make_inputs(case):
    if case not in CASES:
        raise ValueError(f"unknown qa_norm case: {case}")
    if case == "fixed_batch":
        gamma, qa = qr_fixture(41080)
        qa = np.where(qa < 0, -1.0, 1.0).astype("f4") * np.exp2(np.arange(8, dtype="f4")[:, None] - 4)
    else:
        qa, gamma = regression_inputs(case)
    return dict(qa=qa, gamma=gamma)


def reference(inputs):
    qr = compute(inputs["qa"], inputs["gamma"])
    codes, scales = mx(qr)
    return dict(qr=qr.reshape(80, 1, 128), qr_codes=codes.reshape(80, 1, 128), qr_scales=scales.reshape(80, 1, 4))


def check_random_rows(actual, expected):
    """Check the tail's effect on the other channels and require an exact zero row."""
    return {
        "qr_tail_row": measure(actual[0], expected[0], TAIL_BF16),
        "qr_zero_row": measure(actual[3], np.zeros_like(expected[3])),
    }


def check_shards(case, views):
    inputs = make_inputs(case)
    expected = reference(inputs)
    outputs = {name: np.stack([parts[b] for b in range(80)]) for name, parts in views.items()}
    errors = []
    for name, values in outputs.items():
        tolerance = QKV_BF16 if name == "qr" and case == "random" else None
        result = measure(values, expected[name], tolerance)
        if not result["passed"]:
            errors.append(f"{name}: {result}")
    qr = outputs["qr"].reshape(8, 1280)
    if case == "random":
        for name, result in check_random_rows(qr, expected["qr"].reshape(8, 1280)).items():
            if not result["passed"]:
                errors.append(f"{name}: {result}")
    codes, scales = mx(qr)
    for name, derived in (("qr_codes", codes), ("qr_scales", scales)):
        if not np.array_equal(outputs[name].reshape(derived.shape), derived):
            errors.append(f"{name} does not encode the published BF16 QR")
    return errors, sum(value.size for value in outputs.values())
