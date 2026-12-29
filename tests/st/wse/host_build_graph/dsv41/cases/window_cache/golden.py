# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for window_cache."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import read_bf16, window_records
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, decode_fp8


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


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


def window_cache(kv, gamma, cos, sin, initial, slots):
    records = window_records(kv, gamma, bf16(cos), bf16(sin), norm_eps=1e-6)
    result = initial.copy()
    for token, slot in enumerate(slots):
        result[slot] = records[token]
    return result


def make_inputs(case):
    rng = np.random.default_rng(41093)
    paths = dict(cache_capture=str(generated("window-20")), kv_norm=str(generated("kv_norm")))
    angle = rng.uniform(-2, 2, (8, 32)).astype("f4")
    rng.standard_normal((8, 32768))  # Preserve the fixed case's KV fixture.
    kv = rng.normal(size=(8, 512)).astype("f4")
    kv[0] = 0
    if case == "low_amplitude":
        kv[1].fill(1e-5)
        angle[1].fill(0)
    return dict(
        paths=paths,
        kv=kv,
        rotation=np.stack((np.cos(angle), np.sin(angle)), axis=2),
    )


PAYLOAD = Tolerance(2**-9, 2**-3, 0.0, "deepseek_v4_1_flash/decode_c1a_reuse.py:window_cache payload")
SCALE = Tolerance(0, 2**-7, 0.0, "deepseek_v4_1_flash/decode_c1a_reuse.py:window_cache_scale")
RULES = dict(window_payload=PAYLOAD, window_scale=SCALE, unwritten=None)


def logical_inputs(inputs):
    paths = inputs["paths"]
    root = Path(paths["cache_capture"])
    cs = inputs["rotation"]
    return dict(
        kv=inputs["kv"],
        gamma=read_bf16(Path(paths["kv_norm"]) / "gamma.bin", 512),
        cos=cs[:, :, 0],
        sin=cs[:, :, 1],
        initial=np.fromfile(root / "initial.bin", "u1").reshape(256, 544),
        slots=np.fromfile(root / "slots.bin", "<u4"),
    )


def fields(window, slots):
    written = window[slots]
    unwritten = np.ones(len(window), dtype=bool)
    unwritten[slots] = False
    return dict(
        window_payload=decode_fp8(written[:, :512]),
        window_scale=(written[:, 512:].copy().view("<u2").astype("<u4") << 16).view("<f4"),
        unwritten=window[unwritten],
    )


def reference(inputs):
    window = window_cache(**logical_inputs(inputs))
    return {"window": np.broadcast_to(window, (80, *window.shape))}


def check_precision(case, views):
    inputs = make_inputs(case)
    logical = logical_inputs(inputs)
    expected = reference(inputs)
    observations = {
        "window_bytes": (gather(views["window"]), expected["window"]),
    }
    reference_fields = fields(expected["window"][0], logical["slots"])
    replicas = views["window"]
    first_owner = min(replicas)
    for owner, value in sorted(replicas.items()):
        actual = fields(value, logical["slots"])
        observations.update(
            {f"{name}_core_{owner}": (actual[name], reference_fields[name], rule) for name, rule in RULES.items()}
        )
        if owner != first_owner and not np.array_equal(value, replicas[first_owner]):
            observations[f"window_replica_core_{owner}"] = value, replicas[first_owner]
    return report(case, observations)
