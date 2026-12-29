# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Window QKV on one Device."""

import json

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.window_cache import golden as cache_golden
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv import application, golden
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.window_cache import program as cache_program
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


SHAPES = {
    "query": ((8, 512), "bf16"),
    "kv_sum": ((8, 512), "f4"),
    "kv_codes": ((8, 128), "u1"),
    "kv_scales": ((8, 4), "u1"),
}


@pytest.mark.parametrize(
    ("case", "compensated"),
    [
        *(pytest.param(case, True, id=case) for case in application.cases),
        pytest.param("synthetic", False, id="synthetic-uncompensated"),
    ],
)
def test_window_qkv(case, compensated, tmp_path, st_platform, st_device_ids, monkeypatch):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    monkeypatch.setenv("DSV41_FIXTURES", str(fixtures))
    inputs = golden.make_inputs(case, fixture_dir=fixtures)
    core_ids = [physical_core_id(owner) for owner in range(CORES)]
    core_ids[119], core_ids[109] = core_ids[109], core_ids[119]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs, core_ids=core_ids, compensated=compensated)
        handle = worker.register(program.build(build_dir=tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        run = program.launch(worker, handle, binding, config)
        handoff = case == "synthetic" and compensated
        if handoff:
            run.wait(timeout=180)
        else:
            binding["batch"].wait(run, timeout=180)
        values = {
            name: {
                rank: read(worker, endpoint, dtype, shape) for rank, endpoint in binding.output_endpoints[name].items()
            }
            for name, (shape, dtype) in SHAPES.items()
        }
        errors, checked = golden.check_precision(case, values)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        cores = {
            task: {i for i, row in enumerate(calendar["cores"]) if any(job["task"] == task for job in row)}
            for task in (0, 1)
        }
        assert len(cores[0]) == 64 and len(cores[1]) == 40
        assert cores[0].isdisjoint(cores[1]) and 109 in cores[1] and 119 not in cores[1]
        if handoff:
            resident = {
                name: dict(binding["outputs"][source], completion=run)
                for name, source in (("kv_sum", "kv_sum"), ("rotation", "kv_rotation"))
            }
            cache = cache_program.prepare(
                worker, cache_golden.make_inputs("fixed_batch"), cores=core_ids, upstream=binding, resident=resident
            )
            cache["batch"].close()
        else:
            binding["batch"].close()
        worker.unregister(handle)
