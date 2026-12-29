# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Sparse Attention on one Device."""

import json
import os
import uuid

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_attention_groups
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn import golden
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, FA_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", ["dense128", "hybrid640", "rounding_sink"])
def test_sparse_attn(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    inputs = golden.make_inputs(case)
    cores = None
    if case == "hybrid640":
        cores = [physical_core_id(owner) for owner in range(CORES)]
        cores[FA_GROUPS[-1][-1]], cores[-1] = cores[-1], cores[FA_GROUPS[-1][-1]]
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
            monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
            monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    device = st_device_ids[0]
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs, placement=cores)
        entry = worker.register(program.build_device(binding, tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        binding["batch"].wait(program.launch(worker, entry, binding, config), timeout=180)
        views = {
            "attention": {
                group[0]: read(worker, endpoint, "bf16", (32, 512))
                for group, endpoint in zip(FA_GROUPS, binding.output_endpoints, strict=True)
            }
        }
        errors, count = golden.check_precision(case, views)
        assert count > 0 and not errors, "\n".join(errors)
        check_attention_groups(tmp_path / "capture", (device,))
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for row in calendar["cores"] for job in row} == {0}
        active = [core for core, row in enumerate(calendar["cores"]) if row]
        assert active == sorted(physical_core_id(owner, cores) for row in FA_GROUPS for owner in row)
        assert len(active) == 80 and len(calendar["groups"]) == 16
        assert all(group["scope"] == "local" for group in calendar["groups"])
        binding["batch"].close()
