# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Finite managed-workspace refusal with retained graphs, not device OOM."""

import re

import pytest

from tests.st.common.kernel_capture._capture_capacity import probe_output, run_probe, write_input_identities
from tests.st.common.kernel_capture.prepare_probes import probe_inputs

pytestmark = [
    pytest.mark.device_count(1),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a2a3", "a5"]),
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("capture_replay"),
]


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param("host_build_graph", marks=pytest.mark.runtime("host_build_graph")),
        pytest.param(
            "tensormap_and_ringbuffer",
            marks=[pytest.mark.runtime("tensormap_and_ringbuffer"), pytest.mark.manual(["a2a3"])],
        ),
    ],
)
def test_finite_workspace_refusal_preserves_graphs(tmp_path, request, runtime):
    command, identity = probe_inputs(
        tmp_path / "build", request.config.getoption("--platform"), "capture_capacity", runtime
    )
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    output = probe_output(f"capacity-{runtime}-device-{device}-")
    write_input_identities(output, identity)
    stdout = run_probe(command, device, output)
    if runtime == "tensormap_and_ringbuffer":
        assert "TMR_CALLER_EAGER_PASS" in stdout
        assert "TMR_CALLER_STREAM_ORDER_PASS" in stdout
    refused = -1004 if runtime == "host_build_graph" else -1007
    assert re.search(
        rf"CAPTURE_WORKSPACE_CAPACITY_PASS runtime={runtime} budget=268435456 "
        rf"models=3 grants=2 offset_views=2 refused={refused} recovered=1",
        stdout,
    )
    for stage in (
        "launch-observer-reached",
        "refusal-before-kernel-submission",
        "refusal-budget-balanced",
        "refused-prepare-released",
        "refusal-keeps-live-callable",
        "readmit-capture",
        "workspace-reclaimed",
    ):
        assert f"stage={stage} rc=0" in stdout


@pytest.mark.parametrize(
    "runtime",
    [
        pytest.param("host_build_graph", marks=pytest.mark.runtime("host_build_graph")),
        pytest.param(
            "tensormap_and_ringbuffer",
            marks=[pytest.mark.runtime("tensormap_and_ringbuffer"), pytest.mark.manual(["a2a3", "a5"])],
        ),
    ],
)
def test_cumulative_workspace_release_readmits_same_request(tmp_path, request, runtime):
    command, identity = probe_inputs(
        tmp_path / "build", request.config.getoption("--platform"), "capture_capacity_pressure", runtime
    )
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    output = probe_output(f"cumulative-{runtime}-device-{device}-")
    write_input_identities(output, identity)
    stdout = run_probe(command, device, output)
    if runtime == "host_build_graph":
        assert (
            "CAPTURE_SHARED_HEAP_CAPACITY_PASS runtime=host_build_graph budget=268435456 request=33554432 "
            "models=9 grants=2 same_pressure_recovered=1"
        ) in stdout
        for stage in (
            "heap-does-not-scale-with-retained-models",
            "retained-models-share-workspace",
            "same-pressure-readmitted",
            "workspace-reclaimed",
        ):
            assert f"stage={stage} rc=0" in stdout
        return
    match = re.search(
        rf"CAPTURE_CUMULATIVE_CAPACITY_PASS runtime={runtime} budget=268435456 request=33554432 "
        r"accepted=([3-8]) maximum_models=9 grants=2 refused=-1007 same_pressure_recovered=1",
        stdout,
    )
    assert match, stdout
    accepted = int(match.group(1))
    assert stdout.count("stage=retained-model-accounted rc=0") == accepted
    assert stdout.count("stage=first-model-reuses-initial-instance rc=0") == 1
    assert stdout.count("stage=retained-budget-increased rc=0") == accepted - 1
    for stage in (
        "at-least-three-live-models",
        "refusal-before-kernel-submission",
        "refused-prepare-released",
        "refusal-budget-balanced",
        "bounded-cumulative-refusal",
        "same-pressure-readmitted",
        "workspace-reclaimed",
    ):
        assert f"stage={stage} rc=0" in stdout
