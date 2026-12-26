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

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection import application
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection import golden as projection_golden
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.resident_chain import (
    check_completed_chain,
    run_resident_chain,
)
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _run(worker, binding, tmp_path, st_platform):
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    chip = wo_projection.build(st_platform, build_dir=tmp_path / "build")
    handle = worker.register(chip)
    binding["batch"].wait(wo_projection.launch(worker, handle, binding, config), timeout=180)
    calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
    assert {job["task"] for row in calendar["cores"] for job in row} == {0}
    return sum(bool(row) for row in calendar["cores"])


@pytest.mark.parametrize("case", application.cases)
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = projection_golden.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = wo_projection.prepare(worker, inputs)
        assert _run(worker, binding, tmp_path, st_platform) == 80
        endpoints = wo_projection.output_bindings(worker, binding)["attention_out"]
        actual = {rank: read(worker, endpoint, "bf16", (8, 64)) for rank, endpoint in enumerate(endpoints)}
        errors, checked = projection_golden.check_precision(case, {"attention_out": actual})
        assert checked > 0 and not errors, "\n".join(errors)
        binding["batch"].close()


@pytest.mark.parametrize("remapped", [False, True], ids=["default", "remapped"])
def test_whole_operator_finite_resident_chain(tmp_path, st_platform, st_device_ids, monkeypatch, remapped):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_resident_chain(tmp_path, platform=st_platform, device_ids=st_device_ids, remapped=remapped)


@pytest.mark.parametrize("different_cores", [False, True], ids=["reordered", "distinct-core-sets"])
def test_completed_chain(tmp_path, st_platform, st_device_ids, monkeypatch, different_cores):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        check_completed_chain(worker, st_device_ids, tmp_path, platform=st_platform, different_cores=different_cores)
