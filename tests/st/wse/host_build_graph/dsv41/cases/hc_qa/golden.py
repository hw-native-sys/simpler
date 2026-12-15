# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for hc_qa."""

import json
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_pre, recipes_rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.mhc import fixture
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import recipes_mx_dot
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize

HC_PRE_RMS_EPS = 1e-20
STANDALONE_RMS_EPS = 1e-6
HC_EPS = 1e-6


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


class RecipesMhcTolerance(NamedTuple):
    diff_thd: float
    pct_thd: float
    source: str


QKV_BF16 = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/qkv_proj_rope.py:compare_qkv_output")


RMS_BF16 = Tolerance(1e-4, 1 / 128, 0.005, "deepseek_v4_flash_lowlat/rmsnorm.py:x_normed")


HC_BF16 = RecipesMhcTolerance(0.004, 0.02, "test_npu_hc_pre.py:y")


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


def _hc_pre_rms(x, pre, fn, gamma, scale, bias):
    output = hc_pre(x, pre, fn, scale, bias, norm_eps=HC_PRE_RMS_EPS, hc_eps=HC_EPS)
    return dict(output, norm=recipes_rms_norm(output["y"], gamma, eps=STANDALONE_RMS_EPS))


def compute(x, pre, fn, gamma, scale, bias, weight, weight_scale):
    output = _hc_pre_rms(x, pre, fn, gamma, scale, bias)
    codes, scales = quantize(output["norm"], "ocp_e4m3")
    qa = bf16(recipes_mx_dot(mx_decode(codes, scales), mx_decode(weight, weight_scale)))
    return dict(output, qa=qa, q=codes, qscale=scales)


def make_inputs(case):
    operands = fixture(41080)
    if case == "boundary":
        x, pre, _, gamma, *_ = operands
        x[:3] = 0
        pre[:3] = [1, 0, 0, 0]
        # Unit Y exposes the Gamma values at the MX rounding and scale boundaries.
        x[1, 0] = 1
        groups = gamma.reshape(-1, 32)
        groups[0, :] = 0
        groups[0, :2] = [2.0**-122, -(2.0**-122)]
        groups[1, :6] = [1, 1.0625, 1.1875, -1.0625, -1.1875, -0.0]
        groups[2, :5] = [1.9921875, 0.5, -0.5, 0.00048828125, -0.00048828125]
        groups[3, :3] = [2, 1.9921875, -2]
        # Different magnitudes in the first and last shard test the global denominator.
        x[2, 0, 4] = 1
        x[2, 0, -1] = 128
    return operands, case


INPUTS = ("x", "pre", "fn", "gamma", "scale", "bias", "weight", "weight_scale")
RULES = dict(
    y=HC_BF16,
    norm=RMS_BF16,
    qa=QKV_BF16,
    pre_mix=HC_COEFFICIENT,
    post_mix=HC_COEFFICIENT,
    residual_mix=HC_COEFFICIENT,
    q=None,
    qscale=None,
)


def logical_inputs(inputs):
    return dict(zip(INPUTS, inputs[0], strict=True))


def observations(values):
    return dict(
        y=values["y"],
        norm=values["norm"],
        qa=values["qa"],
        pre_mix=values["coefficients"][:, :4],
        post_mix=values["coefficients"][:, 4:8],
        residual_mix=values["coefficients"][:, 8:],
        q=values["q"],
        qscale=values["qscale"],
    )


def logical_reference(inputs):
    return compute(**inputs)


def reference(inputs):
    values = logical_reference(logical_inputs(inputs))

    def shards(tensor):
        return tensor.reshape(8, 80, -1).transpose(1, 0, 2)

    return dict(
        y=shards(values["y"]),
        norm=shards(values["norm"]),
        coefficients=np.broadcast_to(values["coefficients"], (80, 8, 24)),
        qa=np.broadcast_to(values["qa"], (80, 8, 1280)),
    )


def check_precision(case, views):
    operands = logical_inputs(make_inputs(case))
    expected = logical_reference(operands)
    compared = {}
    for name in ("y", "norm"):
        logical = gather(views[name]).transpose(1, 0, 2).reshape(expected[name].shape)
        compared[name] = logical, expected[name], RULES[name]
    replicas = views["qa"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        compared[f"qa_core_{owner}"] = value, expected["qa"], RULES["qa"]
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            compared[f"qa_replica_core_{owner}"] = value, replicas[first_owner]
    replicas = views["coefficients"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        compared.update(
            {f"{name}_core_{owner}": tensors for name, tensors in coefficients(value, expected["coefficients"]).items()}
        )
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            compared[f"coefficients_replica_core_{owner}"] = value, replicas[first_owner]
    return report(case, compared)


def check_mx_panels(case, views):
    operands = logical_inputs(make_inputs(case))
    reference_norm = _hc_pre_rms(**{name: operands[name] for name in INPUTS[:6]})["norm"]
    reference_codes, reference_scales = quantize(reference_norm, "ocp_e4m3")
    errors = []
    checked = 0
    for owner, norm in views["norm"].items():
        if not np.isfinite(norm).all():
            errors.append(f"core {owner}: nonfinite BF16 norm")
        codes = reference_codes[:, owner * 64 : (owner + 1) * 64]
        scales = reference_scales[:, owner * 2 : (owner + 1) * 2]
        if case == "boundary" and np.any(norm[0]):
            errors.append(f"core {owner}: the zero input row produced a nonzero norm")
        checks = {
            "q": (views["q"][owner], codes),
            "qscale": (views["qscale"][owner], scales),
        }
        # The code buffer holds the shared A rows followed by four private B panels.
        panel_codes = views["cube_a"][owner].ravel()
        panel_scales = views["cube_as"][owner].ravel()
        activation = panel_codes[: 8 * 128].reshape(8, 128)
        activation_scales = panel_scales.reshape(8, 4)
        checks["activation codes"] = (activation[:, :64], codes)
        checks["activation scales"] = (activation_scales[:, :2], scales)
        weight_padding = panel_codes[8 * 128 :].reshape(4, 128, 32)[:, 64:]
        for name, padding, expected in (
            ("activation code padding", activation[:, 64:], 0),
            ("activation scale padding", activation_scales[:, 2:], 127),
            ("weight code padding", weight_padding, 0),
        ):
            checks[name] = (padding, expected)
        for name, (actual, expected) in checks.items():
            checked += actual.size
            mismatch = actual != expected
            if np.any(mismatch):
                first = tuple(map(int, np.argwhere(mismatch)[0]))
                want = expected[first] if isinstance(expected, np.ndarray) else expected
                errors.append(
                    f"core {owner}: incorrect {name}, {np.count_nonzero(mismatch)} different, "
                    f"first at {first}: actual={actual[first]}, expected={want}"
                )
    return errors, checked
