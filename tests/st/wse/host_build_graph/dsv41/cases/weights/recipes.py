# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay weights on A5 using the installed CANN package."""

# Default replay environment: CANN 9.3.0 with compatible PyTorch and torch_npu.
# Source set_env.sh for the chosen installation and run from the repository root.
# ASCEND_RT_VISIBLE_DEVICES=0 python -m tests.st.wse.host_build_graph.dsv41.cases.weights.recipes CASE --out OUTPUT

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.weights_reference import from_bf16
from tests.st.wse.host_build_graph.dsv41.cases.weights import golden


def prepare(case):
    fixtures = golden.projection_inputs() if case == "projection_pipeline" else golden.inputs()
    result = golden.golden(case, fixtures)[0]
    if case == "projection_pipeline":
        x = np.concatenate([from_bf16(v["x"]) for v in fixtures], axis=1)
        w = np.concatenate([from_bf16(v["w"]) for v in fixtures], axis=0)
        logical = dict(x=x, w=w)
    else:
        logical = dict(partials=np.stack(fixtures))
    return logical, dict(result=result), dict(result=golden.WEIGHT_BF16)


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
        name: golden.measure(actual[name], expected[name], rules[name])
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
