# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent CPU reference and logical comparisons for hc_ffn."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import read_bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_post, hc_pre_rms
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


class RecipesMhcTolerance(NamedTuple):
    diff_thd: float
    pct_thd: float
    source: str


RMS_BF16 = Tolerance(1e-4, 1 / 128, 0.005, "deepseek_v4_flash_lowlat/rmsnorm.py:x_normed")


HC_COEFFICIENT = RecipesMhcTolerance(1e-4, 0.005, "test_npu_hc_pre.py:pre/post/comb")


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
    if isinstance(tolerance, RecipesMhcTolerance):
        denominator = np.maximum(np.maximum(np.abs(value), np.abs(reference)), (2.0**-14) / tolerance.diff_thd)
        relative = np.where(error < tolerance.diff_thd, error, error / (denominator + 1e-9))
        mask = relative > tolerance.diff_thd
        allowed = int(tolerance.pct_thd * size)
        metrics.update(method="cann_recipes_data_compare", max_relative_diff=float(relative.max(initial=0)))
    else:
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


def coefficients(actual, expected):
    return {
        name: (actual[..., lo:hi], expected[..., lo:hi], HC_COEFFICIENT)
        for name, lo, hi in (("pre_mix", 0, 4), ("post_mix", 4, 8), ("residual_mix", 8, 24))
    }


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def hc_ffn(residual, attention, coefficients, fn, gamma, scale, bias):
    post = hc_post(attention, residual, coefficients)
    output = hc_pre_rms(post, coefficients[:, :4], fn, gamma, scale, bias)
    return dict(output, post_z=post)


def make_inputs(case):
    root = generated("hc")
    pre, post = root / "ffn-hc-950", root / "mhc-post-a3"
    coeff = np.concatenate(
        [np.fromfile(f, "<f4").reshape(8, -1) for f in (pre / "pre_mix.bin", post / "post.bin", post / "comb.bin")],
        axis=1,
    )
    return dict(
        native_root=str(root),
        attention=np.fromfile(post / "att.bin", "<u2").reshape(8, 5120),
        residual=np.fromfile(post / "x.bin", "<u2").reshape(8, 4, 5120),
        coeff=coeff,
    )


# PyPTO V4.1 hc.py uses this rule at the standalone HC Post boundary.
# Its output is FP32. Here both references observe the BF16 storage boundary.
POST = Tolerance(1e-6, 1e-5, 0.005, "deepseek_v4_1_flash/hc.py:HC Post output")
RULES = dict(post_z=POST, xffn=RMS_BF16, pre_mix=HC_COEFFICIENT, post_mix=HC_COEFFICIENT, residual_mix=HC_COEFFICIENT)


def logical_inputs(inputs):
    root = Path(inputs["native_root"])
    pre = root / "ffn-hc-950"
    return dict(
        attention=(inputs["attention"].astype("<u4") << 16).view("<f4"),
        residual=(inputs["residual"].astype("<u4") << 16).view("<f4"),
        coefficients=inputs["coeff"],
        fn=np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120),
        gamma=read_bf16(root / "norm-a3-D105/gamma.bin", 5120),
        scale=np.fromfile(pre / "scales.bin", "<f4"),
        bias=np.fromfile(pre / "base.bin", "<f4"),
    )


def values(result):
    return dict(
        post_z=result["post_z"],
        xffn=result["norm"],
        **{name: group[0] for name, group in coefficients(result["coefficients"], result["coefficients"]).items()},
    )


def reference(inputs):
    result = hc_ffn(**logical_inputs(inputs))
    return dict(
        post_z=result["post_z"].reshape(32, 80, 64).transpose(1, 0, 2),
        xffn=result["norm"].reshape(8, 80, 64).transpose(1, 0, 2),
        ffn_coeff=np.broadcast_to(result["coefficients"], (80, 8, 24)),
    )


def check_precision(case, views):
    expected = hc_ffn(**logical_inputs(make_inputs(case)))
    observations = {}
    for name, source in (("post_z", "post_z"), ("xffn", "norm")):
        value = gather(views[name]).transpose(1, 0, 2).reshape(expected[source].shape)
        observations[name] = value, expected[source], RULES[name]
    replicas = views["ffn_coeff"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        observations.update(
            {f"{name}_core_{owner}": tensors for name, tensors in coefficients(value, expected["coefficients"]).items()}
        )
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            observations[f"ffn_coeff_replica_core_{owner}"] = value, replicas[first_owner]
    return report(case, observations)
