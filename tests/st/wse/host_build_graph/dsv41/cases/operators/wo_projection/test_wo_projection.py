# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check WO Projection on one Device."""

import json

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection import golden as projection_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def run_projection(worker, binding, chip, config):
    """Retire only this call's registration once the device has released it."""
    batch = binding["batch"]
    if batch.worker is not worker:
        raise ValueError("WO projection belongs to another Worker")
    if getattr(worker, "_dsv41_pending", None) is not None or getattr(worker, "_dsv41_lost_registration", None):
        raise RuntimeError("WO projection requires Worker teardown")
    handle = worker.register(chip)
    run = None
    try:
        run = wo_projection.launch(worker, handle, binding, config)
        batch.wait(run, timeout=180)
    except BaseException:
        if batch._state in ("quarantined", "interrupted") or (run is not None and not run.finalized):
            worker._dsv41_pending = (batch, handle)
        else:
            try:
                worker.unregister(handle)
            except BaseException as retirement:
                worker._dsv41_lost_registration = [(handle, type(retirement).__name__, str(retirement))]
        raise
    try:
        worker.unregister(handle)
    except BaseException as error:
        worker._dsv41_lost_registration = [(handle, type(error).__name__, str(error))]
        raise
    return run


def _run(worker, binding, tmp_path, st_platform):
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    chip = wo_projection.build_fields(st_platform, build_dir=tmp_path / "build")
    run_projection(worker, binding, chip, config)
    calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
    assert {job["task"] for row in calendar["cores"] for job in row} == {0}
    return sum(bool(row) for row in calendar["cores"])


@pytest.mark.parametrize("case", samples.cases)
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = samples.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = wo_projection.prepare_fields(worker, inputs)
        assert _run(worker, binding, tmp_path, st_platform) == 80
        endpoints = wo_projection.output_bindings(worker, binding)["attention_out"]
        actual = {rank: read(worker, endpoint, "bf16", (8, 64)) for rank, endpoint in enumerate(endpoints)}
        errors, checked = projection_golden.check_precision(case, {"attention_out": actual})
        assert checked > 0 and not errors, "\n".join(errors)
        binding["batch"].close()
