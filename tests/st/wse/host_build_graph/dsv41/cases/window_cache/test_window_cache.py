# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Window Cache on one Device."""

import json

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.window_cache import application, golden
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", application.cases)
def test_window_cache(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs(case)
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs)
        handle = worker.register(program.build(st_platform, build_dir=tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        binding["batch"].wait(program.launch(worker, handle, binding, config), timeout=180)
        views = {
            "window": {
                rank: read(worker, endpoint, "u1", (256, 544))
                for rank, endpoint in binding.output_endpoints["window"].items()
            }
        }
        errors, checked = golden.check_precision(case, views)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for row in calendar["cores"] for job in row} == {0, 1}
        assert sum(bool(row) for row in calendar["cores"]) == 120
        binding["batch"].close()
