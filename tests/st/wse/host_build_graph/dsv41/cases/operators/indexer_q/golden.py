# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Seeded Q inputs and independent expected bytes for the example."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    decode_fp8,
    fp4_pack,
    records,
    unbf16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    q_bf16 as bf16,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import dequant
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import quantize
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_q.inputs import (
    make_deployment_inputs,
    projection_inputs,
)
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import make_q_inputs as make_inputs
from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import q_core_count as core_count

__all__ = [
    "make_inputs",
    "core_count",
    "projection_inputs",
    "make_deployment_inputs",
    "fixture",
    "golden",
    "check_precision",
    "measure",
    "measure_fp4_bytes",
    "report",
    "Q_DEQUANT",
    "Tolerance",
    "FP4_BYTE_MATCH_RATIO",
]


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


Q_DEQUANT = Tolerance(1e-2, 1 / 128, 0.005, "deepseek_v4_1_flash/indexer.py:q_records")
FP4_BYTE_MATCH_RATIO = 0.01  # >99% packed-byte match (custom-npu_swiglu_group_quant.md:180)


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


def check_precision(case, views, *, spec=None):
    inputs = make_inputs(case, spec)
    cores = len(views["records"])
    logical = make_deployment_inputs(inputs, cores)
    p = inputs["plan"]
    q, k = p.query_count, p.qr_width
    observations = {}
    if inputs["mode"]:
        qr_p, qr_s = quantize(unbf16(logical["qr"]), "ocp_e4m3")
        proj = (
            decode_fp8(qr_p, qr_s.reshape(q, k // 32)).astype(np.float64)
            @ decode_fp8(logical["weight_payload"], logical["weight_scales"]).astype(np.float64).T
        ).astype(np.float32)
        rope = proj.copy()
        cos_b = unbf16(bf16(logical["cosine"][:q]))
        sin_b = unbf16(bf16(logical["sine"][:q]))
        for head in range(p.heads):
            b = head * 128 + 64
            even, odd = proj[:, b : b + 64 : 2], proj[:, b + 1 : b + 64 : 2]
            rope[:, b : b + 64 : 2] = (even * cos_b[:, ::2] - odd * sin_b[:, ::2]).astype(np.float32)
            rope[:, b + 1 : b + 64 : 2] = (even * sin_b[:, 1::2] + odd * cos_b[:, 1::2]).astype(np.float32)
        h = unbf16(logical["hadamard_transpose"]).T.astype(np.float64)
        transformed = (unbf16(bf16(rope)).reshape(q * p.heads, 128).astype(np.float64) @ h).astype(np.float32)
        normalized = bf16((transformed * np.float32(0.125)).astype(np.float32))
        # Independent Formula-B IEEE RNE FP4 (no kernel-mirroring quant_mode branch).
        expected_rec = fp4_pack(unbf16(normalized), None).reshape(q, p.heads, 68)
        extra = {}
        for qi, receivers in enumerate(p.li_receivers):
            owner = receivers[0]
            actual_rec = (
                views["records"][owner]
                .ravel()[64 + qi * p.heads * 68 : 64 + (qi + 1) * p.heads * 68]
                .reshape(p.heads, 68)
            )
            extra[f"q_records_q{qi}"] = measure_fp4_bytes(actual_rec, expected_rec[qi])
            observations[f"q_records_dequant_q{qi}"] = (
                dequant(actual_rec[:, :64], actual_rec[:, 64:]),
                dequant(expected_rec[qi, :, :64], expected_rec[qi, :, 64:]),
                Q_DEQUANT,
            )
        return report(case, observations, extra)
    raise ValueError("Q route cases compare resident buffers directly")


def fixture(inputs, cores, *, reference=True):  # noqa: PLR0912
    from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import (  # noqa: PLC0415
        GUARD,
        pack_initial_states,
    )

    logical = make_deployment_inputs(inputs, cores)
    p = inputs["plan"]
    q, k, n = p.query_count, p.qr_width, p.q_width
    exchanges = p.exchanges()
    stride = logical["phase_stride"]
    qr = logical["qr"]
    wp = logical["weight_payload"]
    ws = logical["weight_scales"]
    sine = logical["sine"]
    cosine = logical["cosine"]
    h = unbf16(logical["hadamard_transpose"]).T.astype(np.float64)
    qr_p = np.zeros((q, k), np.uint8)
    qr_s = np.full((q, k // 32), 127, np.uint8)
    if inputs["mode"]:
        qr_p, qr_s = quantize(unbf16(qr), "ocp_e4m3")
        qr_s = qr_s.reshape(q, k // 32)
    sources = logical["sources"].copy()
    destinations = np.full_like(sources, GUARD)
    # Independent physical landing model: QR is padded M64; each query gets
    # a separate M64x128 BF16 Hadamard block.
    destinations[:, 64 : 64 + 64 * k] = 0
    destinations[:, 64 + 64 * k : 64 + 64 * k + 64 * k // 32] = 127
    destinations[:, stride + 64 : stride + 64 + q * 64 * 128 * 2] = 0
    result_records = None
    rope_bits = None
    if reference:
        projection = (
            (decode_fp8(qr_p, qr_s) @ decode_fp8(wp, ws).T).astype(np.float32)
            if inputs["mode"]
            else np.zeros((q, n), np.float32)
        )
        rope = projection.copy()
        for head in range(p.heads):
            b = head * 128 + 64
            even = projection[:, b : b + 64 : 2]
            odd = projection[:, b + 1 : b + 64 : 2]
            rope[:, b : b + 64 : 2] = (even * cosine[:q, ::2]).astype(np.float32) - (odd * sine[:q, ::2]).astype(
                np.float32
            )
            rope[:, b + 1 : b + 64 : 2] = (even * sine[:q, 1::2]).astype(np.float32) + (odd * cosine[:q, 1::2]).astype(
                np.float32
            )
        rope_bits = bf16(rope)
        transformed = (unbf16(rope_bits).reshape(q * p.heads, 128) @ h).astype(np.float32)
        normalized = bf16((transformed * np.float32(0.125)).astype(np.float32))
        result_records = records(unbf16(normalized), inputs["quant_mode"] == 0).reshape(q, p.heads, 68)
    for phase, e in enumerate(exchanges):
        start = phase * stride + 64
        if inputs["mode"] and phase in (0, 1):
            for c in range(cores):
                sources[c, start : start + e.source_bytes] = 0
            if not reference:
                continue
            if phase == 0:
                flat = np.concatenate((qr_p.reshape(-1), qr_s.reshape(-1)))
                for t in p.qr_tasks:
                    rb, re = t.rows
                    b, en = t.channels
                    for r in range(rb, re):
                        sources[t.core, start + r * k + b : start + r * k + en] = flat[r * k + b : r * k + en]
                        off = q * k + r * (k // 32) + b // 32
                        count = (en - b) // 32
                        sources[t.core, start + off : start + off + count] = flat[off : off + count]
            else:
                raw = rope_bits.view(np.uint8).reshape(-1)
                for t in p.qb_tasks:
                    for r in range(*t.rows):
                        b, en = t.channels
                        off = (r * n + b) * 2
                        sources[t.core, start + off : start + off + (en - b) * 2] = raw[off : off + (en - b) * 2]
        for s in e.segments:
            offset = s.destination_offset
            end = offset + s.count
            while offset < end:
                if phase == 0:
                    payload_bytes = q * k
                    dest = offset if offset < payload_bytes else 64 * k + offset - payload_bytes
                    stop = min(end, payload_bytes) if offset < payload_bytes else end
                elif phase == 1:
                    query, within = divmod(offset, n * 2)
                    dest = query * 64 * 128 * 2 + within
                    stop = min(end, (query + 1) * n * 2)
                else:
                    dest = offset
                    stop = end
                source = start + s.source_offset + offset - s.destination_offset
                destinations[s.receiver, start + dest : start + dest + stop - offset] = sources[
                    s.source, source : source + stop - offset
                ]
                offset = stop
    per_core = []
    for c, initial in enumerate(pack_initial_states(logical, cores)):
        expected_record = np.frombuffer(initial["records"], np.uint8).copy()
        if inputs["mode"] and reference:
            for qi, receivers in enumerate(p.li_receivers):
                if c in receivers:
                    expected_record[64 + qi * p.heads * 68 : 64 + (qi + 1) * p.heads * 68] = result_records[qi].reshape(
                        -1
                    )
        expected = {
            name: initial[name] for name in ("header", "tasks", "qb_weights", "qb_scales", "sine", "cosine", "hadamard")
        }
        expected.update(
            source=sources[c].tobytes(),
            destination=destinations[c].tobytes(),
            records=expected_record.tobytes(),
        )
        per_core.append((initial, expected))
    return per_core


def golden(inputs, cores):
    from tests.st.wse.host_build_graph.dsv41.operators.indexer_q.program import (  # noqa: PLC0415
        NATIVE_FIELDS,
    )

    states = fixture(inputs, cores)
    sizes = {name: max(128, *(len(initial.get(name, b"")) for initial, _ in states)) for name in NATIVE_FIELDS}
    result = {
        (c, name): data + bytes(sizes[name] - len(data))
        for c, (_, expected) in enumerate(states)
        for name, data in expected.items()
    }
    p = inputs["plan"]
    for c in dict.fromkeys(t.core for t in p.qb_tasks):
        dst = states[c][1]["destination"]
        result[c, "qb_input_payload"] = dst[64 : 64 + p.query_count * p.qr_width]
        start = 64 + 64 * p.qr_width
        result[c, "qb_input_scale"] = dst[start : start + p.query_count * (p.qr_width // 32)]
    return result


def prepare(case):
    inputs = make_inputs(case)
    logical = projection_inputs(inputs, np.random.default_rng(inputs["seed"]))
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
        name: measure(actual[name], expected[name], rules[name])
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
