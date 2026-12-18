# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference and logical comparisons for c1_compressor."""

import json
from typing import NamedTuple

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.indexer import operands
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, rms_norm
from tests.st.wse.host_build_graph.dsv41.common.deployment import CORES

ROWS, HIDDEN, CHANNELS, SHARD_K = 8, 5120, 512, 64
WORK_CORES = HIDDEN // SHARD_K
QUERY_SHARDS, QUERY_ROW_BYTES = 128, 17


class Tolerance(NamedTuple):
    atol: float
    rtol: float
    max_error_ratio: float
    source: str


LATENT_FP32 = Tolerance(1e-3, 1e-3, 0.0, "examples/beginner/matmul.py:FP32 output")
RMS_BF16 = Tolerance(1e-4, 1 / 128, 0.005, "deepseek_v4_flash_lowlat/rmsnorm.py:x_normed")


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


def make_inputs(case):
    members = list(range(WORK_CORES))
    if case == "fixed_batch":
        fixed_x, _, _, weight, _, gamma, _, _ = operands(41012)
        seeds = (41012,)
    else:
        rng = np.random.default_rng(41020)
        weight = rng.uniform(-0.02, 0.02, (CHANNELS, HIDDEN))
        weight[:2] = 0
        weight[0, ::SHARD_K] = 0.015625
        weight[1, SHARD_K - 1 :: SHARD_K] = -0.015625
        weight = bf16(weight)
        gamma = bf16(rng.uniform(0.75, 1.25, CHANNELS))
        seeds = (41012, 41032)
        if case == "permuted_two_batches":
            members = [(11 + 29 * rank) % CORES for rank in range(WORK_CORES)]

    batches = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        generated_x = rng.normal(size=(ROWS, HIDDEN))
        x = fixed_x if case == "fixed_batch" else bf16(generated_x)
        query = rng.integers(0, 256, (ROWS, QUERY_SHARDS, QUERY_ROW_BYTES), dtype="u1")
        query[:, :, -1] = rng.integers(116, 121, (ROWS, QUERY_SHARDS), dtype="u1")
        batches.append((x, query))
    return dict(wk=weight, gamma=gamma, members=members, batches=batches)


def logical_inputs(inputs):
    return dict(wk=inputs["wk"], gamma=inputs["gamma"], batches=inputs["batches"])


def compute(wk, gamma, batches):
    """Independent Recipes C1 compressor projection and RMSNorm (DSv4.1-Flash eps=1e-20)."""
    weight = wk.astype("f8")
    results = []
    for x, query in batches:
        projected = (x.astype("f8") @ weight.T).astype("<f4")
        normalized = rms_norm(projected, gamma, eps=1e-20)
        results.append(dict(latent=projected, latent_out=normalized, q_gather=query.reshape(ROWS, -1)))
    return results


def reference(inputs):
    expected = {}
    batches = compute(**logical_inputs(inputs))
    for batch, values in enumerate(batches):
        suffix = f"_{batch}" if len(batches) > 1 else ""
        expected["latent" + suffix] = values["latent"][:, None, :]
        expected["latent_out" + suffix] = np.broadcast_to(values["latent_out"], (WORK_CORES, ROWS, CHANNELS))
        expected["q_gather" + suffix] = np.broadcast_to(
            values["q_gather"], (WORK_CORES, ROWS, QUERY_SHARDS * QUERY_ROW_BYTES)
        )
    return expected


def check_precision(case, views):
    inputs = make_inputs(case)
    batches = compute(**logical_inputs(inputs))
    observations = {}
    for batch, values in enumerate(batches):
        suffix = f"_{batch}" if len(batches) > 1 else ""
        latent_name = "latent" + suffix
        observations[latent_name] = (
            gather(views[latent_name]).reshape(values["latent"].shape),
            values["latent"],
            LATENT_FP32,
        )
        for name, rule in (("latent_out" + suffix, RMS_BF16), ("q_gather" + suffix, None)):
            all_views = gather(views[name])
            observations[name] = all_views[0], values[name.removesuffix(suffix)], rule
            for idx in range(1, len(all_views)):
                if not np.array_equal(all_views[idx], all_views[0]):
                    observations[f"{name}_replica_{idx}"] = all_views[idx], all_views[0], None
    return report(case, observations)
