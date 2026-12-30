# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for sparse_attn."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import c1_reuse_attention
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.recipes import PackageReplay
from tests.st.wse.host_build_graph.dsv41.cases.operators.sparse_attn.inputs import (
    HEAD_DIM,
    HEADS_PER_GROUP,
    fixture,
    make_inputs,
)

# ── Results ───────────────────────────


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


SPARSE_ATTN = Tolerance(0.003, 0.03, 0.0, "deepseek_v4_1_flash/sparse_attention.py:multirow output")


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


def logical_arrays(data):
    cache = data["cache"]
    cache_ids = data["cache_ids"]
    return dict(
        q=data["q"].astype("<f4"),
        window=data["window"],
        visible=data["window_slots"],
        sink=data["sink"],
        pool=cache if cache.shape[0] else None,
        table=data["table"] if cache.shape[0] else None,
        ids=cache_ids if cache_ids.shape[1] else None,
    )


def logical_reference(logical):
    ids = [row[row >= 0] for row in logical["ids"]] if logical["ids"] is not None else None
    return c1_reuse_attention(
        logical["q"],
        logical["window"],
        logical["visible"],
        logical["sink"],
        logical["pool"],
        logical["table"],
        ids,
    )


def logical_inputs(inputs):
    return logical_arrays(
        {name: inputs[name].data for name in ("q", "window", "window_slots", "cache", "cache_ids", "table", "sink")}
    )


def reference(inputs):
    attention = logical_reference(logical_inputs(inputs))
    return dict(attention=attention.reshape(16, HEADS_PER_GROUP, HEAD_DIM))


def check_precision(case, views):
    expected = logical_reference(logical_inputs(make_inputs(case)))
    actual = gather(views["attention"]).reshape(expected.shape)
    rule = None if case == "rounding_sink" else SPARSE_ATTN
    return report(case, {"attention": (actual, expected, rule)})


# ── Execution ─────────────────────────


def prepare(case):
    logical = logical_arrays(fixture(case))
    return logical, {"attention": logical_reference(logical)}, {"attention": SPARSE_ATTN}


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
        name: measure(actual[name], expected[name], rules[name])
        if name in actual
        else dict(passed=False, reason="missing A5 observation")
        for name in expected
        if name not in pending
    }
    passed = bool(results) and all(result["passed"] for result in results.values())
    report = dict(
        operator="sparse_attn",
        case=args.case,
        **engine.provenance(Path(__file__).resolve().parents[8]),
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
