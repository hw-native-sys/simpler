# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check WO Input packing on one Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.wo_input import application as input_application
from tests.st.wse.host_build_graph.dsv41.cases.wo_input.runner import _outputs
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _run(worker, binding, tmp_path):
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    chip = wo_input.build(build_dir=tmp_path / "build", attention_count=len(binding["attention"]))
    handle = worker.register(chip)
    binding["batch"].wait(wo_input.launch_device(worker, handle, binding, config), timeout=180)
    calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
    assert {job["task"] for row in calendar["cores"] for job in row} == {0}
    return sum(bool(row) for row in calendar["cores"])


def test_whole_operator(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            binding = wo_input.prepare(worker, inputs)
            assert _run(worker, binding, tmp_path) == 64
            result = _outputs(worker, binding)
            binding["batch"].close()
            return result

        input_application.example("fixed_batch", run, np.testing.assert_array_equal)
