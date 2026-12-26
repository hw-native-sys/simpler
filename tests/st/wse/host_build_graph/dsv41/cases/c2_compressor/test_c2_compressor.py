# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run each complete compressor on a single Device."""

from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.c1_compressor import runner as c1_runner
from tests.st.wse.host_build_graph.dsv41.cases.c2_compressor import application as c2_case
from tests.st.wse.host_build_graph.dsv41.cases.c2_compressor import runner as c2_runner
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, interleaved_owner, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", (*c2_case.cases, "fixed_batch-remapped"))
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    compiled = c2.build(build_dir=tmp_path / "build")
    remapped = case == "fixed_batch-remapped"
    placement = (143, *(physical_core_id(i) for i in range(1, CORES))) if remapped else None
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            deployment = c2.prepare(worker, inputs, placement=placement)
            entry = compiled.register_device(deployment)
            try:
                with patch.object(KernelCompiler, "compile_orchestration", side_effect=AssertionError("late compile")):
                    deployment.wait(deployment.launch(entry), timeout=300)
                    if remapped:
                        assert {frame.core for frame in deployment.frames} == {
                            placement[interleaved_owner(rank)] for rank in range(80)
                        }
                    return c2_runner._outputs(deployment)
            finally:
                deployment.batch.close()
                worker.unregister(entry)

        c2_case.example("fixed_batch" if remapped else case, run, c1_runner.compare)


@pytest.mark.parametrize(
    ("case", "remapped"),
    [("norm", False), ("norm_following", False), ("norm_following_main_cache", False), ("norm_following", True)],
)
def test_resident_whole_operator(case, remapped, tmp_path, st_platform, st_device_ids, monkeypatch):
    from tests.st.wse.host_build_graph.dsv41.cases.c2_compressor.resident import run_resident_case  # noqa: PLC0415

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    placement = (143, *(physical_core_id(i) for i in range(1, CORES))) if remapped else None
    run_resident_case(case, tmp_path, platform=st_platform, device_ids=st_device_ids, placement=placement)
