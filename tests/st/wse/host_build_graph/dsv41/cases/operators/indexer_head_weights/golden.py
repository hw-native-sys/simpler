# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent expected bytes for real 80-core outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    from_bf16,
    project_partial,
    sum_partials,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    weights_postprocess as postprocess,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_head_weights.inputs import inputs, projection_inputs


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


def prepare(case):
    fixtures = projection_inputs() if case == "projection_pipeline" else inputs()
    result = golden(case, fixtures)[0]
    if case == "projection_pipeline":
        x = np.concatenate([from_bf16(v["x"]) for v in fixtures], axis=1)
        w = np.concatenate([from_bf16(v["w"]) for v in fixtures], axis=0)
        logical = dict(x=x, w=w)
    else:
        logical = dict(partials=np.stack(fixtures))
    return logical, dict(result=result), dict(result=WEIGHT_BF16)


def execute(engine, logical):
    torch = engine.torch
    if "x" in logical:
        summed = engine.npu.npu_fused_matmul(
            engine.tensor(logical["x"], torch.bfloat16),
            engine.tensor(logical["w"], torch.bfloat16),
            fused_op_type="16cast32",
        )
    else:
        summed = engine.tensor(logical["partials"]).sum(dim=0)
    result = (summed / 64.0).to(torch.bfloat16)
    return dict(result=engine.host(result)), {}


def input_sha256(logical):
    digest = hashlib.sha256()
    for name, arr in sorted(logical.items()):
        arr = np.ascontiguousarray(arr)
        digest.update(json.dumps([name, arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode("ascii") + b"\n")
        digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--compat-unused-indexer-imports", action="store_true", help=argparse.SUPPRESS)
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
        operator="weights",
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
