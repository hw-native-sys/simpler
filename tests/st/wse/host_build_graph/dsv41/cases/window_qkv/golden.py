# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for window_qkv."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import window_qkv
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.inputs import Tensor


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


QKV_BF16 = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/qkv_proj_rope.py:compare_qkv_output")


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


def _write_capture(directory, tensors):
    """Write one capture with the checksum manifest read by deploy.py."""
    directory.mkdir()
    checksums = {}
    for name, tensor in tensors.items():
        payload = tensor.tobytes()
        (directory / f"{name}.bin").write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest()
    (directory / "source.json").write_text(json.dumps({"sha256": checksums}), encoding="utf-8")


def _synthetic_captures(root):
    rng = np.random.default_rng(4101)
    codes = np.array([0, 48, 56, 64, 176, 184, 192], dtype="u1")
    for name, n, k in (("projection", 32768, 1280), ("kv_projection", 512, 5120)):
        # The capture groups N in blocks of 32 and stores pairs of K32 scales.
        weight = codes[rng.integers(codes.size, size=(n // 32, k, 32), dtype="u1")]
        scales = rng.integers(126, 129, (k // 64, n, 2), dtype="u1")
        _write_capture(root / name, {"w_nz": weight, "w_scale": scales})
    angle = rng.uniform(-3, 3, (8, 32)).astype("<f4")
    _write_capture(
        root / "rotation",
        {
            "cos": np.repeat(np.cos(angle), 2, axis=1),
            "sin": np.repeat(np.sin(angle), 2, axis=1),
        },
    )
    return {name: str(root / name) for name in ("projection", "kv_projection", "rotation")}


def make_inputs(case, *, fixture_dir=None):
    if case == "synthetic":
        options = _synthetic_captures(Path(fixture_dir))
    elif case == "fixed_batch":
        options = dict(
            projection=str(generated("projection")),
            rotation=str(generated("rotation")),
            kv_projection=str(generated("kv_projection")),
        )
    else:
        raise ValueError(f"unknown window_qkv case: {case}")
    rng = np.random.default_rng(4188)
    qr = bf16(rng.normal(size=(8, 1280)))
    hidden = bf16(rng.normal(size=(8, 5120)))
    inputs = dict(qr=qr, hidden=hidden, options=options)
    q, qs = quantize(inputs["qr"], "ocp_e4m3")
    inputs["qr_input"] = Tensor(("token", "K"), q, "u8")
    inputs["qr_scales"] = Tensor(("token", "K_group"), qs, "u8")
    return inputs


# The WSE accumulator is FP32, so use PyPTO's FP32 matmul test rule.
KV_ACCUMULATOR = Tolerance(1e-3, 1e-3, 0.0, "examples/beginner/matmul.py:FP32 output")


def logical_inputs(inputs):
    options = inputs["options"]
    result = {name: inputs[name] for name in ("qr", "hidden")}
    for prefix, capture, n, k in (("wqb", "projection", 32768, 1280), ("wkv", "kv_projection", 512, 5120)):
        root = Path(options[capture])
        nz = np.fromfile(root / "w_nz.bin", "u1").reshape(n // 32, k, 32)
        scale = np.fromfile(root / "w_scale.bin", "u1").reshape(k // 64, n, 2)
        result[prefix] = nz.transpose(0, 2, 1).reshape(n, k)
        result[prefix + "_scale"] = scale.transpose(1, 0, 2).reshape(n, k // 32)
    for name in ("cos", "sin"):
        result[name] = bf16(np.fromfile(Path(options["rotation"]) / (name + ".bin"), "<f4").reshape(8, 64)[:, ::2])
    return result


def reference(inputs):
    result = window_qkv(**logical_inputs(inputs))
    return dict(
        kv_codes=result["kv_codes"].reshape(8, 40, 128).transpose(1, 0, 2),
        kv_scales=result["kv_scales"].reshape(8, 40, 4).transpose(1, 0, 2),
        query=result["query"].transpose(1, 0, 2),
        kv_sum=np.broadcast_to(result["kv_sum"], (40, 8, 512)),
    )


def check_precision(case, views):
    fixture = TemporaryDirectory(prefix="window-qkv-") if case == "synthetic" else nullcontext()
    with fixture as directory:
        result = window_qkv(**logical_inputs(make_inputs(case, fixture_dir=directory)))
    observations = {"query": (gather(views["query"]).transpose(1, 0, 2), result["query"], QKV_BF16)}
    replicas = views["kv_sum"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        observations[f"kv_sum_core_{owner}"] = value, result["kv_sum"], KV_ACCUMULATOR
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            observations[f"kv_sum_replica_core_{owner}"] = value, replicas[first_owner]
    for name in ("kv_codes", "kv_scales"):
        value = gather(views[name]).transpose(1, 0, 2).reshape(result[name].shape)
        observations[name] = value, result[name]
    return report(case, observations)
