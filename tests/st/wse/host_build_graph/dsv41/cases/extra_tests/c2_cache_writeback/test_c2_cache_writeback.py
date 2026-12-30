# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check each compressor's actual K writeback and the subsequent cache readers."""

import json
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id, region_owner
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c1_cache_writeback.runner import compare
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback import application as c2
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.c2_cache_writeback.runner import _read_binding
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.cache_writeback import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    ("case", "placement"),
    [(case, "default") for case in c2.cases]
    + [("scan_top512", "swap"), ("scan_top512", "scatter"), ("single_page", "remapped_probe")],
)
def test_whole_case(case, placement, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        built = program.build(build_dir=tmp_path)
        config = CallConfig()
        config.enable_dep_gen = placement != "default"
        capture = tmp_path / "capture"
        config.output_prefix = str(capture)
        scope, members = list(range(CORES)), None
        if placement == "swap":
            scope[:2] = [1, 0]
        if placement == "scatter":
            scope[:] = [region_owner(child, (29 - 7 * core + child) % 30) for child in range(4) for core in range(30)]
            members = tuple(range(8))
        if placement == "remapped_probe":
            for first, second in ((114, 115), (0, 1), (2, 34)):
                scope[first], scope[second] = scope[second], scope[first]

        def run(inputs):
            with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
                outputs, plan, scan = c2.deploy(
                    worker,
                    inputs,
                    built=built,
                    device_ids=tuple(st_device_ids),
                    scope_owners=tuple(scope),
                    k_members=members,
                    config=config,
                )
            try:
                submit.assert_called_once()
                for key in plan.keys:
                    assert key.arguments.scalar(8) == inputs.get("publish_delay_iters", 0)
                if placement != "default":
                    _check_placement(plan, scan, scope, placement, capture)
                return {name: _read_binding(worker, name, field) for name, field in outputs.items()}
            finally:
                plan.batch.close()

        c2.example(case, run, compare)


def _check_placement(plan, scan, scope, placement, capture):
    graph = json.loads((capture / "deps.json").read_text())
    kernels = {kernel for task in graph["tasks"] for kernel in task["kernel_ids"]}
    assert {62, 132} <= kernels
    for stage, probe in zip(plan.keys, plan.probes, strict=True):
        assert probe.result.core == physical_core_id(scope[c2.PROBE_BLOCK])
        assert probe.result.nbytes == 16 * 68
        assert sum(ep.nbytes for row in probe.targets for ep in row) == 8 * stage.rows * 136
        if placement == "swap":
            assert stage.targets == probe.targets and not probe.writers
        else:
            assert not stage.targets and len(probe.writers) == 8
    if scan is not None:
        assert scan["retrieval"]["actual_cache_endpoints"] == 2 * CORES
