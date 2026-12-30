# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check QA Norm on one Device."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import qa_projection
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.operators.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.qa_norm import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.qa_norm.test_qa_norm import read_outputs
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", ("sharded", "boundary"))
def test_hc_resident(case, tmp_path, st_platform, st_device_ids):
    inputs = hc_golden.make_inputs(case)
    gamma = golden.make_inputs("fixed_batch")["gamma"]
    reference = hc_golden.compute(*inputs[0])
    qa = qa_projection(reference["q"], reference["qscale"], *inputs[0][-2:])
    expected = golden.reference(dict(qa=qa, gamma=gamma))
    cores = [physical_core_id(owner) for owner in range(CORES)]
    if case == "boundary":
        cores[30], cores[119] = cores[119], cores[30]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        producer = hc.prepare(worker, inputs, cores=cores)
        hc_entry = worker.register(hc.build(producer, build_dir=tmp_path / "hc"))
        completion = hc.launch(worker, hc_entry, producer, CallConfig())
        completion.wait(timeout=180)
        binding = program.prepare(
            worker,
            dict(qa=producer["outputs"]["qa"], gamma=gamma),
            upstream=producer,
            cores=producer["cores"],
        )
        assert binding.input_endpoints["qa"] == producer.output_endpoints["qa"]
        sources = {core: value for row in producer["outputs"]["qa"]["windows"] for core, value in row.items()}
        args = program.arguments(binding, 0)
        for rank, core in enumerate(binding.cores[0]):
            assert args.tensor(80 + rank) == sources[core]
        handle = program.register(worker, build_dir=tmp_path / "qa")
        for _ in range(2):
            binding["batch"].wait(program.launch(worker, handle, binding, CallConfig()), timeout=180)
            actual = read_outputs(worker, binding)
            for name, values in expected.items():
                np.testing.assert_array_equal(np.stack([actual[name][rank] for rank in range(80)]), values)
        binding["batch"].close()
