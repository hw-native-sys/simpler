# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay sparse_attn on A5 using the installed CANN package."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay

from . import golden


def prepare(case):
    logical = golden.logical_arrays(golden.fixture(case))
    return logical, {"attention": golden.logical_reference(logical)}, {"attention": golden.SPARSE_ATTN}


def execute(engine, inputs):
    torch = engine.torch
    selected = inputs["ids"]
    if selected is not None:
        selected = engine.tensor(selected[:, None, :], torch.int32)
    value = engine.attention(
        inputs["q"], inputs["window"], inputs["visible"], inputs["sink"], inputs["pool"], inputs["table"], selected
    )
    return {"attention": engine.host(value)}, {}


def input_sha256(inputs):
    digest = hashlib.sha256()
    for name, array in sorted(inputs.items()):
        if array is None:
            continue
        array = np.ascontiguousarray(array)
        header = json.dumps([name, array.dtype.str, list(array.shape)], separators=(",", ":"))
        digest.update(header.encode("ascii") + b"\n")
        if array.size:
            digest.update(memoryview(array).cast("B"))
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
        operator="sparse_attn",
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
