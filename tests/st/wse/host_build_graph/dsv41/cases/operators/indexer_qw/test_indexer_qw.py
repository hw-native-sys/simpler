# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Indexer Q/W and its local Scan inputs on one Device."""

import json

import numpy as np
import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_indexer_graph
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_qw import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.indexer_qw import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.indexer_qw import program as indexer_qw

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _outputs(worker, binding, inputs):
    scan = binding.scan_inputs
    query = indexer_qw.local_scan_q(scan["scan_q"])
    weights = indexer_qw.local_scan_weights(scan["scan_weights"])
    outputs = {
        "scan_q": np.stack([read(worker, e, "u1", (1, 2176)) for e in query]),
        "scan_weights": np.stack([read(worker, e, "bf16", (1, 32)) for e in weights]),
    }
    if inputs.get("observe_rope"):
        endpoint = binding.ropes[0, 0]
        outputs["query_rope"] = read(worker, endpoint, "bf16", (1, 32, 128))
    return outputs


@pytest.mark.parametrize("case,remap", [("fixed_batch", False), ("query_midpoints", False), ("fixed_batch", True)])
def test_indexer_qw(case, remap, tmp_path, st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            placement = (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0) if remap else None
            binding = indexer_qw.prepare(worker, inputs, q_placement=placement)
            try:
                calendar = run_indexer_binding(worker, indexer_qw, binding, tmp_path)
                check_indexer_graph(json.loads((tmp_path / "capture/deps.json").read_text()), calendar)
                if remap:
                    assert calendar["cores"][119]
                return _outputs(worker, binding, inputs)
            finally:
                if getattr(worker, "_dsv41_pending", None) is None:
                    binding.batch.close()

        values = samples.make_inputs(case)
        actual = run(values)
        expected = golden.reference(values)
        assert actual.keys() == expected.keys()
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_wrong_query_core():
    columns = [0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17]
    assert indexer_qw.query_ranks([columns] * 4)[:4] == (0, 30, 60, 90)
    columns[0], columns[1] = columns[1], columns[0]
    with pytest.raises(ValueError):
        indexer_qw.query_ranks([columns] * 4)
