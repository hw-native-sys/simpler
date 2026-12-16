# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Real resident MLA component chain, explicitly outside full-layer acceptance."""

import json

import numpy as np
import pytest
from simpler import Worker
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import peer_routes, read
from tests.st.wse.host_build_graph.dsv41.cases.mla_prolog import application, golden
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]
SHAPES = dict(
    y=((8, 64), "bf16"),
    norm=((8, 64), "bf16"),
    qa=((8, 1280), "bf16"),
    coefficients=((8, 24), "f4"),
    qr_codes=((128,), "u1"),
    qr_scales=((4,), "u1"),
    projected_query=((8, 512), "bf16"),
    kv_sum=((8, 512), "f4"),
    query=((32, 512), "bf16"),
    window=((256, 544), "u1"),
)


@pytest.mark.parametrize("case", application.cases)
def test_mla_prolog_component_chain(case, tmp_path, native_profile, st_platform, st_device_ids):
    inputs = golden.make_inputs(case)
    built = program.build(st_platform, build_dir=str(tmp_path / "build"))
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, num_sub_workers=0
    )
    try:
        handles = program.register(worker, built)
        worker.init()
        binding = program.deploy(worker, inputs, built=built, device_ids=st_device_ids)
        # Source layer scopes: Q/QA [:80], KV [80:120], cache [80:112].
        for rank, endpoint in binding.qkv.input_endpoints["hidden"].items():
            assert (endpoint.device_id, endpoint.core) == (st_device_ids[rank % 4], 20 + rank // 4)
        for rank, endpoint in binding.cache.output_endpoints["shard"].items():
            assert (endpoint.device_id, endpoint.core) == (st_device_ids[rank % 4], 20 + rank // 4)
        expected = golden.reference(inputs)
        previous = None
        observations = []
        config = CallConfig()
        config.enable_chip_swimlane = 2
        for iteration in range(2):
            config.output_prefix = str(tmp_path / "trace" / str(iteration))
            program.launch(worker, handles, binding, config).wait(timeout=3600)
            actual = {
                name: {
                    rank: read(worker, endpoint, dtype, shape)
                    for rank, endpoint in (
                        binding.qa.output_endpoints[name]
                        if name in ("qr_codes", "qr_scales")
                        else binding.outputs[name]
                    ).items()
                }
                for name, (shape, dtype) in SHAPES.items()
            }
            results = golden.check(actual, expected)
            assert all(result["passed"] for result in results.values()), json.dumps(
                {name: value for name, value in results.items() if not value["passed"]}
            )
            qr_codes = np.stack([actual["qr_codes"][rank] for rank in range(80)]).reshape(8, 1280)
            qr_scales = np.stack([actual["qr_scales"][rank] for rank in range(80)]).reshape(8, 40)
            assert set(binding.outputs["qr_input"]) == set(range(64))
            assert set(binding.outputs["qr_scales"]) == set(range(64))
            for owner in range(64):
                np.testing.assert_array_equal(
                    read(worker, binding.outputs["qr_input"][owner], "u1", (8, 1280)), qr_codes
                )
                np.testing.assert_array_equal(
                    read(worker, binding.outputs["qr_scales"][owner], "u1", (8, 40)), qr_scales
                )
            if previous is not None:
                assert all(
                    np.array_equal(value, previous[name][owner])
                    for name, owners in actual.items()
                    for owner, value in owners.items()
                )
            observations.append(
                dict(
                    transfers=binding.verify_routes(worker),
                    hc=peer_routes(worker, binding.front, 80),
                    kv=peer_routes(worker, binding.qkv, 40),
                )
            )
            previous = actual
        (tmp_path / "validation.json").write_text(
            json.dumps(
                dict(
                    scope="MLA component chain; not full L25",
                    case=case,
                    repetitions=2,
                    results=results,
                    routes=observations,
                ),
                indent=2,
            )
        )
    finally:
        worker.close()
