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
from simpler.task_interface import CallConfig, DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import with_index_history
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_search import measure_topk
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import (
    layer_reference,
    measure_layer_fp4,
    measure_layer_outputs,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_layer
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    assemble,
    collect,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import test_l20_c1_full as full
from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import test_l24_c1_reindex as reindex

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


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


@pytest.mark.parametrize("layer", [20, 24])
def test_hadamard(layer, st_platform, st_device_ids, tmp_path, monkeypatch):
    """Exercise both quantization branches on a short layer with sender-only Post blocks."""
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    runner = full if layer == 20 else reindex
    built = runner.program.build(build_dir=tmp_path / "build")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        for mode in (1, 2):
            sample = inputs.make_inputs("l20_c1_full")
            if mode == 1:
                sample.options["index_transform"] = "hadamard"
            else:
                sample.options["li_hadamard_transpose"] = np.eye(128, dtype="<u2") * 0x3F80
            with_index_history(sample)
            if layer == 24:
                sample.options.update(layer=layer, rotated_cache_by_layer={"24": context.window(24, 8)})
                sample.index = context.reindex_sample(sample.index, sample.options["index_seed"] + 4)
                sample.incoming = dict(context.cpu_predecessor(sample), cpu_fixture=True)
            source = sample.options if layer == 20 else sample.incoming
            key = "index_history_basis" if layer == 20 else "index_cache_basis"
            with patch.dict(source, {key: "wrong basis"}), pytest.raises(ValueError, match="index K history"):
                runner.program.prepare(worker, sample, built=built)
            expected = layer_reference(sample, wse_mhc=layer == 24)
            config = CallConfig()
            config.enable_dep_gen = True
            config.output_prefix = str(tmp_path / f"capture-{mode}")
            binding = runner.program.deploy(worker, sample, built=built, config=config)
            try:
                _check_hadamard(binding, layer, mode)
                specs = runner.fields(binding, expected)
                actual = collect(worker, binding, expected, specs=specs)
                owners = {k: v["owners"] for k, v in specs.items()}
                if layer == 20:
                    verify_candidate_pool(binding)
                verify_indexer(binding)
                pool = actual["compressed_pool"][0] if layer == 20 else sample.incoming["pool"]
                verify_c1_fetch(binding, layer, actual["selected_positions"], pool, sample.attention["table"])
                check_layer(binding, layer)
                checks = measure_layer_outputs(sample, assemble(actual, owners, {}), expected)
                assert all(v["passed"] for v in checks.values()), {k: v for k, v in checks.items() if not v["passed"]}
            finally:
                binding.close()
            assert not worker._fixed_allocations


def _check_hadamard(binding, layer, mode):
    args = binding.args
    base = 2364 if layer == 20 else 2315
    assert args.scalar_count() == 1 and args.scalar(0) == mode
    readers = (13, 16, 26, 29, 49, 52, 62, 65, 85, 88, 98, 101, 121, 124, 134, 137)
    cores = ((0, *readers) if layer == 20 else readers) if mode == 2 else ()
    assert args.tensor_count() == base + len(cores)
    for slot, core in enumerate(cores, base):
        field = args.tensor(slot)
        assert args.tag(slot) == TensorArgType.INPUT
        assert DataType(field.dtype) == (DataType.BFLOAT16 if core == 0 else DataType.UINT8)
        address, size = native_span(field)
        win = binding.worker.device_memory().get_base_addr(coreid=core)
        assert size == 32768 and address % 64 == 0 and 0 <= address - win.base <= win.nbytes - size
