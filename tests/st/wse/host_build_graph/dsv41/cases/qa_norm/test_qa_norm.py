# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check QA Norm on one Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.projection import qa_projection
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import golden as hc_golden
from tests.st.wse.host_build_graph.dsv41.cases.qa_norm import golden
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm.kernels.orchestration.layout import FIELDS

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def read_outputs(worker, binding):
    views = {}
    for name, shards in binding.output_endpoints.items():
        dtype, shape = ("bf16", (1, 128)) if name == "qr" else ("u1", (1, FIELDS[name][1]))
        views[name] = {rank: read(worker, endpoint, dtype, shape) for rank, endpoint in shards.items()}
    return views


@pytest.mark.parametrize(
    "case,remapped",
    [("fixed_batch", False), ("random", False), ("boundary", False), ("random", True)],
)
def test_qa_norm(case, remapped, tmp_path, st_platform, st_device_ids):
    inputs = golden.make_inputs(case)
    cores = None
    if remapped:
        cores = [physical_core_id(owner) for owner in range(CORES)]
        cores[109], cores[-1] = cores[-1], cores[109]
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs, cores=cores)
        args = program.arguments(binding, 0)
        assert args.scalar_count() == (12 if remapped else 2)
        handle = program.register(worker, build_dir=tmp_path / "build")
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        binding["batch"].wait(program.launch(worker, handle, binding, config), timeout=120)
        outputs = read_outputs(worker, binding)
        errors, checked = golden.check_shards(case, outputs)
        assert checked > 0 and not errors, "\n".join(errors)
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for row in calendar["cores"] for job in row} == {0}
        assert tuple(i for i, row in enumerate(calendar["cores"]) if row) == tuple(sorted(binding.cores[0]))
        binding["batch"].close()
        if case == "fixed_batch":
            limited = program.prepare(worker, inputs, publish_bf16=False)
            try:
                limited["batch"].wait(program.launch(worker, handle, limited, CallConfig()), timeout=120)
                assert set(limited.output_endpoints) == {"qr_codes", "qr_scales"}
                for name, shards in read_outputs(worker, limited).items():
                    for rank, value in shards.items():
                        np.testing.assert_array_equal(value, outputs[name][rank])
            finally:
                limited["batch"].close()


@pytest.mark.parametrize("case", ("sharded", "boundary"))
def test_hc_resident(case, tmp_path, st_platform, st_device_ids):
    inputs = hc_golden.make_inputs(case)
    gamma = golden.make_inputs("fixed_batch")["gamma"]
    reference = hc_golden.compute(*inputs[0])
    qa = qa_projection(reference["q"], reference["qscale"], *inputs[0][-2:])
    expected = golden.reference(dict(qa=qa, gamma=gamma))
    cores = [physical_core_id(owner) for owner in range(CORES)]
    if case == "boundary":
        cores[30], cores[-1] = cores[-1], cores[30]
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
