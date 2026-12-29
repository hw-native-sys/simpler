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


def test_core29_single_source_rotation(tmp_path, st_platform, st_device_ids, monkeypatch):
    """Verify an external single-source rotation on Core 29 via default wo_input.build()."""
    from simpler.task_interface import DataType  # noqa: PLC0415

    from tests.st.wse.host_build_graph.dsv41.common.deployment import allocate_frames  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.common.host_binding import preparation  # noqa: PLC0415

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = input_application.golden.make_inputs("fixed_batch")
    expected = input_application.golden.reference(inputs)
    coeff = np.asarray(inputs["rotation"].data, dtype="<f4").tobytes()
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with preparation(worker) as batch:
            (addr,), cleanup = allocate_frames(batch, (29,), (len(coeff),))
            view = batch.input(addr.tensor((8, 32, 2), DataType.FLOAT32), address=addr, child=0, core=29, data=coeff)
            resident = dict(attention=inputs["attention"], rotation=view)
            binding = wo_input.prepare(worker, resident, batch=batch)
            wo_input.allocate_workspaces(batch, binding)
        assert _run(worker, binding, tmp_path / "core29") == 65
        actual = _outputs(worker, binding)
        for name, value in expected.items():
            np.testing.assert_array_equal(actual[name], value)
        binding["batch"].close()
        cleanup.close()
