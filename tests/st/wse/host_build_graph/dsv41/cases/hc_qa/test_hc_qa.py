# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the original HC QA input variants on one Device."""

import json

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.hc_qa import application
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


SHAPES = {
    "y": ((8, 64), "bf16"),
    "norm": ((8, 64), "bf16"),
    "qa": ((8, 1280), "bf16"),
    "coefficients": ((8, 24), "f4"),
    "q": ((8, 64), "u1"),
    "qscale": ((8, 2), "u1"),
    "cube_a": ((17408,), "u1"),
    "cube_as": ((8, 4), "u1"),
}


@pytest.mark.parametrize("case", application.cases)
def test_hc_qa(case, tmp_path, st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        observed = {}

        def run(inputs):
            binding = program.prepare(worker, inputs)
            handle = worker.register(program.build(binding, build_dir=tmp_path / "build"))
            config = CallConfig()
            config.enable_dep_gen = True
            config.output_prefix = str(tmp_path / "capture")
            binding["batch"].wait(program.launch(worker, handle, binding, config), timeout=300)
            calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
            assert {job["task"] for row in calendar["cores"] for job in row} == {0, 1}
            values = {
                name: {
                    rank: read(worker, endpoint, dtype, shape)
                    for rank, endpoint in binding.output_endpoints[name].items()
                }
                for name, (shape, dtype) in SHAPES.items()
            }
            binding["batch"].close()
            observed.update(values)
            return values

        checks = set()

        def compare(actual, *, final_check):
            checks.add(final_check)

        application.example(case, run, compare)
        assert checks == {"hc_qa_precision", "mx_panels"}
        for check in sorted(checks):
            errors, checked = application.final_checks[check](case, observed)
            assert checked > 0 and not errors, "\n".join(errors)


def test_resident_fields(tmp_path, st_platform, st_device_ids):
    operands, _ = application.golden.make_inputs("sharded")
    inputs = dict(zip(program.deployment.OPERANDS, operands, strict=True))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        source = program.prepare(worker, inputs)
        host = worker.register(program.build(build_dir=tmp_path))
        config = CallConfig()
        completion = program.launch(worker, host, source, config)
        source["batch"].wait(completion, timeout=300)

        def results(binding):
            outputs = binding.output_endpoints
            return [
                read(worker, ep, "u1", (ep.nbytes,)).tobytes()
                for name in ("norm", "qa")
                for ep in outputs[name].values()
            ]

        expected = results(source)
        endpoints = source.input_endpoints
        # Keep the producer's local frames alive across all three independent
        # consumer batches. A new SramBinding otherwise retires the previous
        # owner's cleanup before the next resident read.
        retained_source = source["cleanup"].pop_all()
        handles = {}
        try:
            for mask, count in ((1, 240), (2, 240), (3, 320)):
                values = dict(inputs)
                for i, name in enumerate(("x", "pre_mix")):
                    if mask & (1 << i):
                        values[name] = dict(endpoints=tuple(endpoints[name].values()), completion=completion)
                binding = program.prepare(worker, values)
                try:
                    args = binding["root_args"][0]
                    assert (args.tensor_count(), args.scalar_count(), args.scalar(2)) == (count, 13, mask)
                    if count not in handles:
                        handles[count] = worker.register(program.build(binding, build_dir=tmp_path))
                    run = program.launch(worker, handles[count], binding, config)
                    binding["batch"].wait(run, timeout=300)
                    assert results(binding) == expected
                finally:
                    binding["batch"].close()
        finally:
            retained_source.close()
        source["batch"].close()
