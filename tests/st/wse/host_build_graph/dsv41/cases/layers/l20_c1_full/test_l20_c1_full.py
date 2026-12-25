# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the explicit L20 pool address through production and attention."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import measure_topk
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import measure_layer_fp4
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.runner import run_with_worker
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_explicit_pool_offset(request, wse_layer_worker, st_device_ids, tmp_path):
    offset = 0x1000000
    built = program.build(build_dir=tmp_path / "build", k_postprocess="four_pe")
    original = set(wse_layer_worker._fixed_allocations)
    binding, inputs, _, _, _, evidence = run_with_worker(
        wse_layer_worker,
        "l20_c1_full",
        tmp_path / "layer",
        chip_level=requested_chip_level(request),
        built=built,
        pool_offset=offset,
        device_ids=st_device_ids,
    )
    pool = binding.outputs["main_cache"]["pool"]
    assert pool["global_offset"] == offset
    assert binding.next_global_offset >= offset + pool["nbytes"]
    for task, home in zip(binding.stages["attention"]["tasks"], pool["home_tensors"], strict=True):
        assert task.tensor_count() == 81 and task.scalar_count() == 19
        actual = task.tensor(80)
        assert actual.buffer == home.buffer and actual.byte_offset == home.byte_offset == offset
        assert tuple(actual.shapes) == tuple(home.shapes) == tuple(pool["shape"])

    checks = evidence["checks"]
    assert set(checks["cand_pool"]["checks"]) == {"exact"}
    assert checks["cand_pool"]["checks"]["exact"]["elements"] == 120 * 8196
    for field in (
        "selected_positions",
        "candidate_blocks",
        "compressed_pool",
        "compressed_pages",
        "combined_pages",
        "split_s",
    ):
        assert set(checks[field]["checks"]) == {"exact", "layer_precision"}
    for field in ("split_k", "combined_k"):
        assert set(checks[field]["checks"]) == {
            "layer_precision",
            f"{field}_unchanged",
            f"{field}_replicas",
            f"{field}_dequant",
        }
    _check_production_topk_padding_membership_and_ties()
    _check_combined_fp4_budget()
    worker = wse_layer_worker
    live = set(worker._fixed_allocations)
    invalid = dict(
        vars(inputs),
        attention=dict(
            inputs.attention, pool_offset=worker.device_memory(worker_id=0).get_base_addr(memory="global").nbytes
        ),
    )
    options = dict(built=built, build_dir=tmp_path / "build", device_ids=st_device_ids)
    with pytest.raises(ValueError, match="exceeds a selected home GM window"):
        program.deploy(worker, invalid, **options)
    assert set(worker._fixed_allocations) == live
    binding.candidate_publication.held.require_published(worker)
    replacement = program.deploy(worker, inputs, **options)
    assert binding.candidate_publication.owner is None
    replacement.batch.close()
    replacement.batch.close()
    assert set(worker._fixed_allocations) == original


def _check_production_topk_padding_membership_and_ties():
    score = np.array([4, 3, 3, 0], "f4")
    scored = [(score, np.arange(4)), (score, np.array([0, 2]))]
    rows = np.array([[[2, 0]], [[0, 2]]], "<i4")
    assert measure_topk(rows, scored, cap=2)["passed"]
    rows[1, 0, 1] = 1
    assert measure_topk(rows, scored, cap=2)["first"] == 1
    assert not measure_topk(np.array([[0, -2]]), [(score, [0])], cap=2)["passed"]


def _check_combined_fp4_budget():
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
