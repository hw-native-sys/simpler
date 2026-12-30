# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical K fixtures and independent numerical reference."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    decode,
    fp4_pack,
    quantize_k,
    sum_partials,
    wk_partial,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    k_bf16 as bf16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    k_postprocess as postprocess,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import rms_norm
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay

from .inputs import make_inputs, pipeline_inputs


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


K_BF16 = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:k_output")
K_DEQUANT = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:k_records dequant")
FP4_BYTE_MATCH_RATIO = 0.01  # >99% packed-byte match (custom-npu_swiglu_group_quant.md:180)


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


def measure_fp4_bytes(actual, expected, max_error_ratio=FP4_BYTE_MATCH_RATIO):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            elements=0,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    size = int(expected.size)
    mask = actual != expected
    bad = int(np.count_nonzero(mask))
    allowed = round(max_error_ratio * size)
    first = list(map(int, np.argwhere(mask)[0])) if bad else None
    return dict(
        passed=bad <= allowed,
        elements=size,
        bad=bad,
        allowed=allowed,
        first=first,
        max_error_ratio=max_error_ratio,
        source="custom-npu_swiglu_group_quant.md:fp4 byte match >99%",
    )


def report(case, observations, extra_results=None):
    results = {name: measure(*values) for name, values in observations.items()}
    if extra_results:
        results.update(extra_results)
    print(json.dumps(dict(case=case, observations=results), sort_keys=True), flush=True)
    errors = [f"{case} {name}: {result}" for name, result in results.items() if not result["passed"]]
    return errors, sum(result["elements"] for result in results.values())


def gather(views):
    return np.stack([views[owner] for owner in sorted(views)])


def recipes_postprocess(reduced, gamma, sine, cosine, ht, eps=1e-20, scale=1 / np.sqrt(128)):
    """Independent Recipes K postprocess: RMSNorm(eps=1e-20), BF16 RoPE, FP64 Hadamard."""
    normed = rms_norm(reduced, gamma, eps=eps)
    rope = normed.copy()
    cos_b, sin_b = bf16(cosine), bf16(sine)
    e, o = normed[:, 64::2], normed[:, 65::2]
    rope[:, 64::2] = bf16(e * cos_b[:, ::2] - o * sin_b[:, ::2])
    rope[:, 65::2] = bf16(e * sin_b[:, 1::2] + o * cos_b[:, 1::2])
    out = bf16((rope.astype(np.float64) @ ht.astype(np.float64).T * np.float64(scale)).astype(np.float32))
    return normed, rope, out


def check_precision(case, views):
    if case in ("pipeline", "pipeline_cann"):
        inputs = pipeline_inputs(case)
        reduced = (decode(inputs["x"]).astype(np.float64) @ decode(inputs["wk"]).astype(np.float64).T).astype(
            np.float32
        )
        _, rope, output = recipes_postprocess(
            reduced, decode(inputs["gamma"]), inputs["sine"], inputs["cosine"], decode(inputs["ht"])
        )
        # Independent Formula-B IEEE RNE FP4 (no kernel-mirroring standalone branch).
        records = fp4_pack(output, None)
        actual_rec = gather(views["k_pipeline_records"])
        observations = {
            "k_pipeline_partial": (
                gather(views["k_pipeline_partial"]),
                reduced[None],
                Tolerance(1e-3, 1e-3, 0.0, "matmul"),
            ),
            "k_pipeline_rope": (gather(views["k_pipeline_rope"]), rope[None], K_BF16),
            "k_pipeline_output": (gather(views["k_pipeline_output"]), output[None], K_BF16),
            "k_pipeline_records_dequant": (
                dequant(actual_rec[0, :, :64], actual_rec[0, :, 64:]),
                dequant(records[:, :64], records[:, 64:]),
                K_DEQUANT,
            ),
        }
        extra = {"k_pipeline_records": measure_fp4_bytes(actual_rec, records[None])}
        return report(case, observations, extra)
    inputs = make_inputs(case)
    _, rope, output = recipes_postprocess(
        inputs["reduced"], decode(inputs["gamma"]), inputs["sine"], inputs["cosine"], decode(inputs["ht"])
    )
    # Independent Formula-B IEEE RNE FP4 (no kernel-mirroring standalone branch).
    records = fp4_pack(output, None)
    actual_rec = gather(views["records"])
    actual_pay = gather(views["payload"])
    actual_scl = gather(views["scales"])
    observations = {
        "rope": (gather(views["rope"]), rope[None], K_BF16),
        "output": (gather(views["output"]), output[None], K_BF16),
        "records_dequant": (
            dequant(actual_rec[0, :, :64], actual_rec[0, :, 64:]),
            dequant(records[:, :64], records[:, 64:]),
            K_DEQUANT,
        ),
        "scales": (actual_scl, records[:, 64:][None], None),
    }
    extra = {
        "records": measure_fp4_bytes(actual_rec, records[None]),
        "payload": measure_fp4_bytes(actual_pay, records[:, :64][None]),
    }
    return report(case, observations, extra)


def reference(inputs):
    _norm, rope, _cube, output = postprocess(
        inputs["reduced"], decode(inputs["gamma"]), inputs["sine"], inputs["cosine"], decode(inputs["ht"])
    )
    records = quantize_k(output)
    result = dict(
        rope=rope,
        output=output,
        records=records,
        payload=records[:, :64].copy(),
        scales=records[:, 64:].copy(),
    )
    result.update({name: inputs[name] for name in ("reduced", "gamma", "sine", "cosine", "ht")})
    for name in ("gamma", "ht"):
        result[name] = decode(result[name])
    return {
        name: np.asarray(value).reshape(1, *((1, 128) if name == "gamma" else value.shape))
        for name, value in result.items()
    }


def pipeline_reference(inputs):
    reduced = sum_partials(
        wk_partial(
            decode(inputs["x"])[:, rank * 64 : (rank + 1) * 64], decode(inputs["wk"])[:, rank * 64 : (rank + 1) * 64]
        )
        for rank in range(8)
    )
    _, rope, _, output = postprocess(
        reduced, decode(inputs["gamma"]), inputs["sine"], inputs["cosine"], decode(inputs["ht"])
    )
    records = quantize_k(output)
    return dict(
        k_pipeline_partial=reduced[None],
        k_pipeline_rope=rope[None],
        k_pipeline_output=output[None],
        k_pipeline_records=records[None],
    )


# Default replay environment: CANN 9.3.0 with compatible PyTorch and torch_npu.
# Source set_env.sh for the chosen installation and run from the repository root.
# ASCEND_RT_VISIBLE_DEVICES=0 python -m tests.st.wse.host_build_graph.dsv41.cases.k.recipes CASE --out OUTPUT


def prepare(case):
    if case in ("pipeline", "pipeline_cann"):
        inp = pipeline_inputs(case)
        reduced = (decode(inp["x"]).astype(np.float64) @ decode(inp["wk"]).astype(np.float64).T).astype(np.float32)
    else:
        inp = make_inputs(case)
        reduced = inp["reduced"]
    logical = dict(
        reduced=reduced,
        gamma=decode(inp["gamma"]),
        sine=inp["sine"],
        cosine=inp["cosine"],
        ht=decode(inp["ht"]),
        quant_mode=inp["quant_mode"],
    )
    _, rope, output = recipes_postprocess(
        logical["reduced"], logical["gamma"], logical["sine"], logical["cosine"], logical["ht"]
    )
    return logical, dict(rope=rope, output=output), dict(rope=K_BF16, output=K_BF16)


def execute(engine, logical):
    torch = engine.torch
    normed = engine.rms(engine.tensor(logical["reduced"], torch.bfloat16), logical["gamma"])
    rope = engine.rope(normed.unsqueeze(1), logical["cosine"], logical["sine"]).squeeze(1)
    ht = engine.tensor(logical["ht"], torch.bfloat16)
    output = (torch.matmul(rope, ht.T).float() * (128.0**-0.5)).to(torch.bfloat16)
    return dict(rope=engine.host(rope), output=engine.host(output)), {}


def input_sha256(logical):
    digest = hashlib.sha256()
    for name in ("reduced", "gamma", "sine", "cosine", "ht"):
        arr = np.ascontiguousarray(logical[name])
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
        operator="k",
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
