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
from dataclasses import replace

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import peer_routes, read
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.deploy import OBSERVATION_BYTES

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
def test_hc_qa(case, tmp_path, native_profile, st_platform, st_device_ids):
    built = program.build(st_platform, build_dir=str(tmp_path / "build"))
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handle = worker.register(built)
        worker.init()
        config = CallConfig()
        config.enable_chip_swimlane = 2
        all_values = {}
        checks = set()
        routes = []

        def run(inputs):
            binding = program.deploy(worker, inputs, device_ids=st_device_ids)
            statistics = replace(binding, observations=binding.statistics_observations)
            observation_endpoints = (*binding.observations.values(), *statistics.observations.values())
            # Each PE reduces two statistics chunks on ranks 0 and 1 but has one QA chunk on every rank.
            expected_stats = {rank: 4 * (80 if rank < 2 else 2) for rank in range(80)}
            expected_qa = dict.fromkeys(range(80), 4 * 80)
            zero = worker.create_buffer(OBSERVATION_BYTES)
            try:
                zero.shm.buf[:] = bytes(OBSERVATION_BYTES)
                for iteration in range(2):
                    for endpoint in observation_endpoints:
                        worker.copy_to(endpoint.address, zero)
                    config.output_prefix = str(tmp_path / "trace" / str(iteration))
                    program.launch(worker, handle, binding, config).wait(timeout=1800)
                    iteration_routes = {
                        "statistics": peer_routes(worker, statistics, 80),
                        "qa": peer_routes(worker, binding, 80),
                    }
                    for name, expected in (("statistics", expected_stats), ("qa", expected_qa)):
                        actual = {row["rank"]: row["records"] for row in iteration_routes[name]}
                        assert actual == expected, f"iteration {iteration}: incomplete {name} route observations"
                    routes.append(iteration_routes)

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
                    all_values.update(values)
            finally:
                worker.release_buffer(zero)
            return all_values

        def compare(_actual, *, final_check):
            checks.add(final_check)

        application.example(case, run, compare)
        for check in checks:
            errors, count = application.final_checks[check](case, all_values)
            assert count > 0 and not errors, "\n".join(errors)
        (tmp_path / "validation.json").write_text(
            json.dumps(dict(case=case, repetitions=2, checks=sorted(checks), routes=routes), indent=2)
        )
    finally:
        worker.close()
