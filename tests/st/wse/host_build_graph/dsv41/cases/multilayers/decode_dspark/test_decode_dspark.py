# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare every verified ID and all 904,960 live base scores with an independent chain."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler.task_interface import CallConfig
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.decode_dspark import golden
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.dspark_drafter import test_dspark_drafter
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.dspark_drafter.golden import check_logits, check_rows
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l0_l39.test_l0_l39 import (  # noqa: F401
    _backbone_worker,
    chain_fixtures,
    wse_backbone_profile,
)
from tests.st.wse.host_build_graph.dsv41.cases.operators.dspark_projection.golden import project
from tests.st.wse.host_build_graph.dsv41.multilayers.decode_dspark import program
from tests.st.wse.host_build_graph.dsv41.operators.dspark_target_hidden import program as hidden

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

FEATURE_TAPS = (36, 37, 38)
FEATURE_WIDTH = 5120
# Cumulative limits measured on the fixed upstream/main fixture: the worst
# global NRMS is 0.0283, the worst-row NRMS is 0.0343 and pre_mix is
# 0.0095/0.0139.  The caps keep 13-30% margin over that baseline; single-
# operator cann-recipes-infer rules apply to the matched-input checks.
TARGET_LIMITS = {
    "L36.feature": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.25),
    "L37.feature": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.25),
    "L38.feature": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.25),
    "F": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.25),
    "L39.x": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.25),
    "L39.pre_mix": dict(max_nrms=0.012, max_row_nrms=0.018, max_abs_limit=0.02),
    "HC.h": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.5),
    "HC.z": dict(max_nrms=0.032, max_row_nrms=0.04, max_abs_limit=0.2),
}


def check_target_intermediates(actual, expected):
    """Check every Target intermediate against the independent CPU recurrence."""
    assert hidden.FEATURE_LAYERS == FEATURE_TAPS, f"feature tap order {hidden.FEATURE_LAYERS} != {FEATURE_TAPS}"
    features = actual["features"]
    expected_taps = expected["feature_taps"]
    assert tuple(sorted(expected_taps)) == FEATURE_TAPS, (
        f"reference taps {tuple(sorted(expected_taps))} != {FEATURE_TAPS}"
    )
    assert features.shape == (8, len(FEATURE_TAPS) * FEATURE_WIDTH), f"F shape {features.shape} is invalid"
    assert features.dtype == np.float32, f"F dtype {features.dtype} is not float32"
    assert np.isfinite(features).all(), "F has non-finite values"
    taps = {
        layer: features[:, index * FEATURE_WIDTH : (index + 1) * FEATURE_WIDTH]
        for index, layer in enumerate(FEATURE_TAPS)
    }
    assert np.array_equal(features, np.concatenate([taps[layer] for layer in FEATURE_TAPS], axis=1)), (
        "F is not the ordered concatenation of the L36, L37 and L38 taps"
    )
    tensors = [
        ("L36.feature", taps[36], expected_taps[36]),
        ("L37.feature", taps[37], expected_taps[37]),
        ("L38.feature", taps[38], expected_taps[38]),
        ("F", features, expected["features"]),
        ("L39.x", actual["x"], expected["x"]),
        ("L39.pre_mix", actual["pre_mix"], expected["pre_mix"]),
        ("HC.h", actual["h"], expected["h"]),
        ("HC.z", actual["z"], expected["z"]),
    ]
    metrics = {}
    failures = []
    for label, value, reference in tensors:
        limits = TARGET_LIMITS[label]
        result = tolerances.measure_chain(value, reference, **limits)
        metrics[label] = result
        if result["passed"]:
            continue
        reason = result.get("reason")
        if reason is not None:
            failures.append(f"{label}: {reason}")
            continue
        exceeded = []
        if not result["nrms_ok"]:
            nrms = result.get("nrms")
            exceeded.append(f"nrms={'none' if nrms is None else f'{nrms:.6g}'}>{limits['max_nrms']:.6g}")
        if not result["row_ok"]:
            exceeded.append(
                f"row={result['worst_row']} worst_row_nrms={result['worst_row_nrms']:.6g}>{limits['max_row_nrms']:.6g}"
            )
        if not result["max_abs_ok"]:
            exceeded.append(f"max_abs={result['max_abs']:.6g}>{limits['max_abs_limit']:.6g}")
        failures.append(f"{label}: " + ", ".join(exceeded))
    return dict(passed=not failures, failures=failures, metrics=metrics)


@contextmanager
def observe_round(worker):
    """Associate each real L2 submission with its wait and first Host read."""
    events = []
    runs = []
    submit = worker._submit_locked
    wait = SramBinding.wait
    copy_from = worker.copy_from

    def observe(entry, *args, **kwargs):
        print("Decode submit", len(runs) + 1, entry)
        run = submit(entry, *args, **kwargs)
        runs.append(run)
        events.append("submit")
        return run

    def finish(batch, run, *args, **kwargs):
        assert run is runs[-1]
        wait(batch, run, *args, **kwargs)
        assert run.finalized
        events.append("wait")

    def read(*args, **kwargs):
        assert events[-1] in ("wait", "read")
        result = copy_from(*args, **kwargs)
        if events[-1] == "wait":
            events.append("read")
        return result

    def record(name, function):
        def call(*args, **kwargs):
            events.append(name)
            return function(*args, **kwargs)

        return call

    with (
        patch.object(worker, "_submit_locked", observe),
        patch.object(SramBinding, "wait", finish),
        patch.object(worker, "copy_from", read),
        patch.object(program, "embed", record("embed", program.embed)),
        patch.object(program, "deploy", record("target", program.deploy)),
        patch.object(program, "run_head", record("head", program.run_head)),
        patch.object(program, "accept", record("accept", program.accept)),
        patch.object(program.drafter, "prepare", record("prepare", program.drafter.prepare)),
        patch.object(program.drafter, "deploy", record("deploy", program.drafter.deploy)),
        patch.object(program.drafter, "run", record("draft", program.drafter.run)),
    ):
        try:
            yield events
        finally:
            print("Decode sequence", events)


def test_decode_dspark(wse_backbone_worker, tmp_path):
    check_round(wse_backbone_worker, tmp_path, "continue", {}, 8, None)


@pytest.mark.parametrize(
    ("case", "limits", "length", "reason"),
    [
        ("budget", dict(budget=8), 8, "budget"),
        ("eos", dict(eos=29, budget=4, position_limit=12), 4, "eos"),
        ("position", dict(position_limit=11), 3, "position"),
        ("mismatch", {}, 1, None),
    ],
)
def test_decode_branches(wse_backbone_worker, tmp_path, case, limits, length, reason):
    check_round(wse_backbone_worker, tmp_path, case, limits, length, reason)


def check_round(worker, tmp_path, case, limits, length, reason):
    mismatch = case == "mismatch"
    ids, samples, weights, expected = golden.prepare(tmp_path, first_mismatch=mismatch)
    draft_config = CallConfig()
    draft_config.enable_dep_gen = True
    draft_config.output_prefix = str(tmp_path / "draft")
    with observe_round(worker) as events:
        actual = program.run(
            worker, ids, samples, weights, build_dir=tmp_path / "build", draft_config=draft_config, **limits
        )
    transfer = ["submit", "wait", "read"]
    sequence = ["embed", *transfer, "target", *transfer, "head", *transfer, "accept"]
    if reason is None:
        sequence.extend(["prepare", "deploy", "draft", *transfer])
    assert events == sequence
    assert not worker._fixed_allocations
    assert actual["peak_bytes"] <= 160 << 20
    folder = "decode_dspark_8" if case == "continue" else f"decode_dspark_{case}"
    report = Path(os.environ.get("DSV41_MULTI_WORK", tmp_path)) / folder
    report.mkdir(parents=True, exist_ok=True)

    target = check_target_intermediates(actual, expected)
    print("Target NRMS", {label: value.get("nrms") for label, value in target["metrics"].items()})
    np.savez(
        report / "target.npz",
        features=actual["features"],
        reference=expected["features"],
        feature_taps=np.stack(
            [actual["features"][:, index * FEATURE_WIDTH : (index + 1) * FEATURE_WIDTH] for index in range(3)]
        ),
        reference_feature_taps=np.stack([expected["feature_taps"][layer] for layer in FEATURE_TAPS]),
        x=actual["x"],
        reference_x=expected["x"],
        pre_mix=actual["pre_mix"],
        reference_pre_mix=expected["pre_mix"],
        h=actual["h"],
        reference_h=expected["h"],
        z=actual["z"],
        reference_z=expected["z"],
        predictions=actual["predictions"],
    )
    np.testing.assert_array_equal(actual["predictions"], expected["predictions"])
    choice = actual["decision"]
    np.testing.assert_array_equal(choice.emitted, expected["emitted"][:length])
    assert (choice.matched, choice.n, choice.position) == (0 if mismatch else 7, length, 8 + length)
    assert choice.stop_reason == reason and choice.anchor == expected["emitted"][length - 1]
    summary = dict(
        n=choice.n,
        emitted=choice.emitted.tolist(),
        stop_reason=choice.stop_reason,
        target=dict(passed=target["passed"], metrics=target["metrics"]),
        peak_bytes=actual["peak_bytes"],
        draft_submissions=events.count("submit") - 3,
        sequence=events,
        predictions=actual["predictions"].tolist(),
    )
    if reason is not None:
        assert choice.finished and actual["draft"] is None
    else:
        assert not choice.finished
        test_dspark_drafter.check_graph(tmp_path / "draft")
        summary.update(check_draft(actual, expected, weights))
    (report / "summary.json").write_text(json.dumps(summary, allow_nan=False) + "\n")
    assert target["passed"], "Target intermediate precision failed: " + "; ".join(target["failures"])


def check_draft(actual, expected, weights):
    draft = actual["draft"]
    choice = actual["decision"]
    peak = draft["application_bytes"]
    assert len(peak) == 120 and max(peak.values()) <= 158 << 20
    local = project(actual["features"], choice.n, *weights["draft"]["projection"])
    check_rows(draft["c"], local, 0.008)
    for layer, ref in zip(draft["layers"], expected["draft"]["layers"], strict=True):
        np.testing.assert_array_equal(layer["choices"], ref["choices"])
    metrics = check_logits(draft["logits"], expected["draft"]["logits"])
    return dict(
        scores=metrics,
        draft_peak_core=max(peak, key=peak.get),
        draft_application_bytes=max(peak.values()),
        draft_capacity_bytes=158 << 20,
    )
