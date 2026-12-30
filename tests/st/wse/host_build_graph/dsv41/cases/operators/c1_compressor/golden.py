# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for c1_compressor."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay

from .inputs import make_inputs

ROWS, HIDDEN, CHANNELS, SHARD_K = 8, 5120, 512, 64
WORK_CORES = HIDDEN // SHARD_K


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


LATENT_FP32 = Tolerance(1e-3, 1e-3, 0.0, "examples/beginner/matmul.py:FP32 output")
RMS_BF16 = Tolerance(1e-4, 1 / 128, 0.005, "deepseek_v4_flash_lowlat/rmsnorm.py:x_normed")


def measure(actual, expected, tolerance: Tolerance):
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


def logical_inputs(inputs):
    return dict(wk=inputs["wk"], gamma=inputs["gamma"], batches=inputs["batches"])


def compute(wk, gamma, batches):
    """Independent Recipes C1 compressor projection and RMSNorm (DSv4.1-Flash eps=1e-20)."""
    weight = wk.astype("f8")
    results = []
    for x in batches:
        projected = (x.astype("f8") @ weight.T).astype("<f4")
        normalized = rms_norm(projected, gamma, eps=1e-20)
        results.append(dict(latent=projected, latent_out=normalized))
    return results


def reference(inputs):
    expected = {}
    batches = compute(**logical_inputs(inputs))
    for batch, values in enumerate(batches):
        suffix = f"_{batch}" if len(batches) > 1 else ""
        expected["latent" + suffix] = values["latent"][:, None, :]
        expected["latent_out" + suffix] = values["latent_out"][:, None, :]
    return expected


def check_precision(case, views):
    inputs = make_inputs(case)
    batches = compute(**logical_inputs(inputs))
    observations = {}
    for batch, values in enumerate(batches):
        suffix = f"_{batch}" if len(batches) > 1 else ""
        for name, rule in (("latent", LATENT_FP32), ("latent_out", RMS_BF16)):
            key = name + suffix
            observations[key] = (
                gather(views[key]).reshape(values[name].shape),
                values[name],
                rule,
            )
    return report(case, observations)


def prepare(case):
    logical = logical_inputs(make_inputs(case))
    batches = compute(**logical)
    expected, rules = {}, {}
    for batch, values in enumerate(batches):
        suffix = f"_{batch}" if len(batches) > 1 else ""
        expected["latent" + suffix] = values["latent"]
        expected["latent_out" + suffix] = values["latent_out"]
        rules["latent" + suffix] = LATENT_FP32
        rules["latent_out" + suffix] = RMS_BF16
    return logical, expected, rules


def execute(engine, logical):
    torch = engine.torch
    w = engine.tensor(logical["wk"], torch.bfloat16)
    actual = {}
    for batch, x_arr in enumerate(logical["batches"]):
        suffix = f"_{batch}" if len(logical["batches"]) > 1 else ""
        x = engine.tensor(x_arr, torch.bfloat16)
        proj = engine.npu.npu_fused_matmul(x, w.T, fused_op_type="16cast32")
        norm = engine.rms(proj.to(torch.bfloat16), logical["gamma"])
        actual["latent" + suffix] = engine.host(proj)
        actual["latent_out" + suffix] = engine.host(norm)
    return actual, {}


def input_sha256(logical):
    digest = hashlib.sha256()
    for name in ("wk", "gamma"):
        arr = np.ascontiguousarray(logical[name])
        digest.update(json.dumps([name, arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode("ascii") + b"\n")
        digest.update(memoryview(arr).cast("B"))
    for idx, x in enumerate(logical["batches"]):
        arr = np.ascontiguousarray(x)
        digest.update(
            json.dumps([f"x_{idx}", arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode("ascii") + b"\n"
        )
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    engine = PackageReplay()
    logical, expected, rules = prepare(args.case)
    args.out.mkdir(parents=True, exist_ok=False)
    with engine.torch.inference_mode():
        actual, pending = execute(engine, logical)
    results = {
        name: measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing A5 observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="c1_compressor",
        case=args.case,
        **engine.provenance(Path(__file__).resolve().parents[7]),
        input_sha256=input_sha256(logical),
        results=results,
        pending=pending,
        passed=passed,
    )
    text = json.dumps(report, indent=2) + "\n"
    (args.out / "report.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
