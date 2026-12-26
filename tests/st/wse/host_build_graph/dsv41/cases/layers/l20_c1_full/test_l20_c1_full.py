# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the full C1 layer using the original layer outputs and a single Host submission."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import measure_topk
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import measure_layer_fp4
from tests.st.wse.host_build_graph.dsv41.cases.conftest import dsv41_compilation_cache  # noqa: F401
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.runner import run_case
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_compilation_cache"),
]


@pytest.mark.parametrize("pool_offset", [None, 16 << 20], ids=["default-offset", "explicit-offset"])
def test_single_device_l20(pool_offset, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_case("l20_c1_full", tmp_path, platform=st_platform, device_id=st_device_ids[0], pool_offset=pool_offset)


def test_single_device_combine(tmp_path, st_platform, st_device_ids, monkeypatch):
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (  # noqa: PLC0415
        evaluate_recipes,
        recipes_moe_tail,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.golden import (  # noqa: PLC0415
        nrms,
        remote_expert_outputs,
        x_shards,
    )

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    sample = golden.make_inputs("l20_c1_full")
    reference = evaluate_recipes(sample, wse_mhc=True)
    remote = remote_expert_outputs(sample, reference)
    expected_x = recipes_moe_tail(sample, reference, remote_outputs=remote)["layer_output"]
    expected_pre_mix = reference["ffn_coeff"][:, :4]
    inputs = dict(vars(sample), publish_layer_output=True, remote_expert_outputs=remote)
    build_dir = tmp_path / "build"
    built = program.build(build_dir=build_dir, publish_layer_output=True)
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy(worker, inputs, built=built, build_dir=build_dir, config=config)
        try:
            submit.assert_called_once()
            x = np.stack([read(worker, ep, "bf16", (8, 4, 64)) for ep in binding.outputs["x"]]).reshape(80, 32, 64)
            pre_mix = np.stack([read(worker, ep, "<f4", (8, 4)) for ep in binding.outputs["pre_mix"]])
            assert nrms(x, x_shards(expected_x)) <= 0.008
            np.testing.assert_array_equal(pre_mix, np.broadcast_to(pre_mix[0], pre_mix.shape))
            np.testing.assert_allclose(pre_mix[0], expected_pre_mix, atol=0.002, rtol=0.012)
            assert nrms(pre_mix[0], expected_pre_mix) <= 0.008
        finally:
            binding.batch.close()


def test_production_topk_padding_membership_and_ties():
    score = np.array([4, 3, 3, 0], "f4")
    scored = [(score, np.arange(4)), (score, np.array([0, 2]))]
    rows = np.array([[[2, 0]], [[0, 2]]], "<i4")
    assert measure_topk(rows, scored, cap=2)["passed"]
    rows[1, 0, 1] = 1
    assert measure_topk(rows, scored, cap=2)["first"] == 1
    assert not measure_topk(np.array([[0, -2]]), [(score, [0])], cap=2)["passed"]


def test_combined_fp4_budget():
    pages = np.array([0], "<u4")
    history = np.zeros((8, 64), "u1")
    inputs = SimpleNamespace(
        index=dict(history=(pages, pages, None, None, None, history, None)),
        options=dict(index_ratio=1, index_start=8),
        front=[(np.empty((8,)),)],
    )
    reference = np.zeros((8, 16, 544), "u1")
    reference[:, :, 512:] = 127
    expected = dict(combined_k=reference)
    actual = reference.copy()
    actual[:, 1, 0] = 8  # Negative zero has an equivalent decoded value.
    results = measure_layer_fp4("combined_k", actual, expected, inputs)
    assert all(result["passed"] for result in results.values())

    actual[0, 1, 1] = 8
    actual[:, 0, 0] = 8
    results = measure_layer_fp4("combined_k", actual, expected, inputs)
    assert not results["combined_k_replicas"]["passed"]
    assert not results["combined_k_unchanged"]["passed"]

    actual = reference.copy()
    actual[:, 1, :6] = 8
    actual[:, 1, 512] += 1
    results = measure_layer_fp4("combined_k", actual, expected, inputs)
    assert results["combined_k"]["allowed"] == 5 and not results["combined_k"]["passed"]
    assert not results["combined_k_unchanged"]["passed"]
