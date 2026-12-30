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

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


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

    def relative(key):
        return float(np.linalg.norm(actual[key] - expected[key]) / np.linalg.norm(expected[key]))

    errors = {key: relative(key) for key in ("features", "h", "z")}
    print("Target chain NRMS", errors)
    np.savez(
        report / "target.npz",
        features=actual["features"],
        reference=expected["features"],
        predictions=actual["predictions"],
    )
    np.testing.assert_array_equal(actual["predictions"], expected["predictions"])
    choice = actual["decision"]
    np.testing.assert_array_equal(choice.emitted, expected["emitted"][:length])
    assert (choice.matched, choice.n, choice.position) == (0 if mismatch else 7, length, 8 + length)
    assert choice.stop_reason == reason and choice.anchor == expected["emitted"][length - 1]
    for key in ("features", "h", "z"):
        assert actual[key].shape == expected[key].shape and np.isfinite(actual[key]).all()
    summary = dict(
        n=choice.n,
        emitted=choice.emitted.tolist(),
        stop_reason=choice.stop_reason,
        target_chain=errors,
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
