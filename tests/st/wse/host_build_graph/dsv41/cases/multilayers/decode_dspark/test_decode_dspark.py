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
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.dspark_projection.golden import project
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.decode_dspark import golden
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.dspark_drafter import graph
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.dspark_drafter.golden import check_logits, check_rows
from tests.st.wse.host_build_graph.dsv41.multilayers.decode_dspark import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_decode_dspark(wse_backbone_worker, tmp_path):
    ids, samples, weights, expected = golden.prepare(tmp_path)
    worker = wse_backbone_worker
    draft_config = CallConfig()
    draft_config.enable_dep_gen = True
    draft_config.output_prefix = str(tmp_path / "draft")
    draft_run = program.drafter.run
    runs = []

    def verify_submission(*args, **kwargs):
        with graph.single_run(worker) as submissions:
            result = draft_run(*args, **kwargs)
        runs.extend(submissions)
        return result

    with patch.object(program.drafter, "run", side_effect=verify_submission):
        actual = program.run(worker, ids, samples, weights, build_dir=tmp_path / "build", draft_config=draft_config)
    assert len(runs) == 1
    graph.check_graph(tmp_path / "draft")
    assert not worker._fixed_allocations
    assert actual["peak_bytes"] <= 160 << 20
    report = Path(os.environ.get("DSV41_MULTI_WORK", tmp_path)) / "decode_dspark_8"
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
    np.testing.assert_array_equal(choice.emitted, expected["emitted"])
    assert (choice.matched, choice.n, choice.position) == (7, 8, 16)
    assert not choice.finished and choice.anchor == expected["emitted"][-1]
    for key in ("features", "h", "z"):
        assert actual[key].shape == expected[key].shape and np.isfinite(actual[key]).all()
    draft = actual["draft"]
    peak = draft["application_bytes"]
    assert len(peak) == 120 and max(peak.values()) <= 158 << 20
    local = project(actual["features"], choice.n, *weights["draft"]["projection"])
    check_rows(draft["c"], local, 0.008)
    for layer, ref in zip(draft["layers"], expected["draft"]["layers"], strict=True):
        np.testing.assert_array_equal(layer["choices"], ref["choices"])
    metrics = check_logits(draft["logits"], expected["draft"]["logits"])
    summary = dict(
        n=choice.n,
        emitted=choice.emitted.tolist(),
        scores=metrics,
        target_chain=errors,
        peak_bytes=actual["peak_bytes"],
        draft_submissions=len(runs),
        draft_peak_core=max(peak, key=peak.get),
        draft_application_bytes=max(peak.values()),
        draft_capacity_bytes=158 << 20,
        predictions=actual["predictions"].tolist(),
    )
    (report / "summary.json").write_text(json.dumps(summary, allow_nan=False) + "\n")
