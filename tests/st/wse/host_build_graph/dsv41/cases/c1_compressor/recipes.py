# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay c1_compressor on A5 using the installed CANN package."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay

from . import golden


def prepare(case):
    logical = golden.logical_inputs(golden.make_inputs(case))
    batches = golden.compute(**logical)
    expected, rules = {}, {}
    for batch, values in enumerate(batches):
        suffix = f"_{batch}" if len(batches) > 1 else ""
        expected["latent" + suffix] = values["latent"]
        expected["latent_out" + suffix] = values["latent_out"]
        rules["latent" + suffix] = golden.LATENT_FP32
        rules["latent_out" + suffix] = golden.RMS_BF16
    return logical, expected, rules


def execute(engine, logical):
    torch = engine.torch
    w = engine.tensor(logical["wk"], torch.bfloat16)
    actual = {}
    for batch, (x_arr, _) in enumerate(logical["batches"]):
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
    for idx, (x, _) in enumerate(logical["batches"]):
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
        name: golden.measure(actual[name], expected[name], rules[name])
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
