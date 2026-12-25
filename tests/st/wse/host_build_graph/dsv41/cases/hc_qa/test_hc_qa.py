# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole original cases; all operator math runs through native public entries."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog.audit import submitted
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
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
def test_hc_qa(request, case, tmp_path, native_profile, st_platform, st_device_ids):
    built = program.build(st_platform, build_dir=str(tmp_path / "build"))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        handle = worker.register(built)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = requested_chip_level(request)
        all_values = {}
        samples = []
        checks = set()

        def run(inputs):
            binding = program.prepare(worker, inputs, device_ids=st_device_ids)
            for iteration in range(2):
                config.output_prefix = str(tmp_path / "trace" / str(iteration))
                with submitted("hc", binding):
                    program.launch(worker, handle, binding, config).wait(timeout=1800)
                if config.enable_chip_swimlane:
                    paths = list(dispatch_files(tmp_path / "trace" / str(iteration), "chip_swimlane_records.json"))
                    assert len(paths) == len(st_device_ids)
                    for path in paths:
                        norm, projection = json.loads(path.read_text())["tasks"]
                        assert norm["block_num"] == projection["block_num"] == 20
                        assert norm["sync_start"] and projection["sync_start"]
                        assert not norm["waits"] and norm["task_id"] in projection["waits"]
                values = {
                    name: {
                        rank: read(worker, endpoint, dtype, shape)
                        for rank, endpoint in binding.output_endpoints[name].items()
                    }
                    for name, (shape, dtype) in SHAPES.items()
                }
                if all_values:
                    for name, owners in values.items():
                        for rank, value in owners.items():
                            assert np.array_equal(value, all_values[name][rank])
                samples.append(values)
                all_values.update(values)
            return all_values

        def compare(_actual, *, final_check):
            checks.add(final_check)

        application.example(case, run, compare)
        assert len(samples) == 2 and checks == {"hc_qa_precision", "mx_panels"}
        for sample in samples:
            for check in sorted(checks):
                errors, count = application.final_checks[check](case, sample)
                assert count > 0 and not errors, "\n".join(errors)
        (tmp_path / "validation.json").write_text(
            json.dumps(dict(case=case, repetitions=2, checks=sorted(checks)), indent=2)
        )
    finally:
        worker.close()
