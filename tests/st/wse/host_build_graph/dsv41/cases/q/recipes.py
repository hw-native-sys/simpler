# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay q on A5 using the installed CANN package."""

# Default replay environment: CANN 9.3.0 with compatible PyTorch and torch_npu.
# Source set_env.sh for the chosen installation and run from the repository root.
# ASCEND_RT_VISIBLE_DEVICES=0 python -m tests.st.wse.host_build_graph.dsv41.cases.q.recipes CASE --out OUTPUT

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_encoding import fp4_pack
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.q_reference import bf16, decode_fp8, unbf16
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay
from tests.st.wse.host_build_graph.dsv41.cases.q import golden


def prepare(case):
    inputs = golden.make_inputs(case)
    logical = golden.projection_inputs(inputs, np.random.default_rng(inputs["seed"]))
    p = inputs["plan"]
    q, k = p.query_count, p.qr_width
    qr_p, qr_s = quantize(unbf16(logical["qr"]), "ocp_e4m3")
    proj = (
        decode_fp8(qr_p, qr_s.reshape(q, k // 32)).astype(np.float64)
        @ decode_fp8(logical["weight_payload"], logical["weight_scales"]).astype(np.float64).T
    ).astype(np.float32)
    rope = proj.copy()
    cos_b, sin_b = unbf16(bf16(logical["cosine"][:q])), unbf16(bf16(logical["sine"][:q]))
    for head in range(p.heads):
        b = head * 128 + 64
        even, odd = proj[:, b : b + 64 : 2], proj[:, b + 1 : b + 64 : 2]
        rope[:, b : b + 64 : 2] = (even * cos_b[:, ::2] - odd * sin_b[:, ::2]).astype(np.float32)
        rope[:, b + 1 : b + 64 : 2] = (even * sin_b[:, 1::2] + odd * cos_b[:, 1::2]).astype(np.float32)
    h = unbf16(logical["hadamard_transpose"]).T.astype(np.float64)
    out = unbf16(bf16((unbf16(bf16(rope)).reshape(q * p.heads, 128) @ h * 0.125).astype(np.float32)))
    rec = fp4_pack(out, None).reshape(q, p.heads, 68)
    payload = dict(
        qr_p=qr_p,
        qr_s=qr_s.reshape(q, k // 32),
        wp=logical["weight_payload"],
        ws=logical["weight_scales"],
        cos=cos_b,
        sin=sin_b,
        ht=unbf16(logical["hadamard_transpose"]),
        heads=np.array([p.heads], "<i4"),
        quant_mode=np.array([inputs["quant_mode"]], "<i4"),
    )
    return payload, dict(q_records=rec), dict(q_records=None)


def execute(engine, payload):
    torch = engine.torch

    heads = int(payload["heads"][0])
    q = len(payload["qr_p"])
    proj = engine.mx_matmul(
        payload["qr_p"], payload["qr_s"], payload["wp"], payload["ws"], dtype=torch.bfloat16
    ).reshape(q, heads, 128)
    rot = engine.rope(proj, payload["cos"], payload["sin"])
    ht = engine.tensor(payload["ht"], torch.bfloat16)
    out = (torch.matmul(rot.reshape(q * heads, 128), ht.T).float() * 0.125).to(torch.bfloat16)
    rec = fp4_pack(engine.host(out), None).reshape(q, heads, 68)
    return dict(q_records=rec), {}


def input_sha256(payload):
    digest = hashlib.sha256()
    for name, arr in sorted(payload.items()):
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
        operator="q",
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
