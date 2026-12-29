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
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common import SWAPPED_CORE_IDS
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read, run_indexer_binding
from tests.st.wse.host_build_graph.dsv41.cases.indexer_qw import application, golden
from tests.st.wse.host_build_graph.dsv41.cases.indexer_qw.runner import compare
from tests.st.wse.host_build_graph.dsv41.common import indexer_build, indexer_qw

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
        first = query[0]
        endpoint = binding.projection.frames[first.child, first.core].endpoint("rope")
        outputs["query_rope"] = read(worker, endpoint, "bf16", (1, 32, 128))
    return outputs


@pytest.mark.parametrize("case,remap", [("fixed_batch", False), ("query_midpoints", False), ("fixed_batch", True)])
def test_indexer_qw(case, remap, tmp_path, st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            placement = SWAPPED_CORE_IDS if remap else None
            binding = indexer_qw.prepare(worker, inputs, q_placement=placement)
            try:
                calendar = run_indexer_binding(worker, indexer_build, binding, tmp_path)
                if remap:
                    query = indexer_qw.local_scan_q(binding.scan_inputs["scan_q"])
                    assert tuple(endpoint.core for endpoint in query) == SWAPPED_CORE_IDS
                    graph = json.loads((tmp_path / "capture/deps.json").read_text())
                    # K130 runs both the 64-Block projection and the full-width post stage.
                    (post,) = (
                        int(task["task_id"])
                        for task in graph["tasks"]
                        if indexer_qw.QW_IDS["q"] in task["kernel_ids"] and task["block_num"] == len(query)
                    )
                    assert any(job["task"] == post and job["block"] == 0 for job in calendar["cores"][119])
                return _outputs(worker, binding, inputs)
            finally:
                binding.batch.close()

        application.example(case, run, compare)


def test_replay_and_rebind(tmp_path, st_platform, st_device_ids):
    built = indexer_build.build(build_dir=tmp_path / "build")
    options = dict(spec=WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")

    def run(worker, case, repetitions):
        inputs = golden.make_inputs(case)
        expected = golden.reference(inputs)
        binding = indexer_qw.prepare(worker, inputs)
        entry = built.register(binding)
        values = []
        try:
            with patch.object(worker, "copy_to", side_effect=AssertionError("Indexer replay uploaded SRAM")):
                for _ in range(repetitions):
                    completion = entry.launch(binding, CallConfig())
                    entry.wait(completion, timeout=180)
                    actual = _outputs(worker, binding, inputs)
                    assert actual.keys() == expected.keys()
                    for name, reference in expected.items():
                        compare(actual[name], reference, exact=True)
                    values.append(actual)
            entry.retire(completion)
            addresses = tuple((v.core, v.offset) for pair in binding.projection.inputs for v in pair)
            return values, addresses
        finally:
            binding.batch.close()

    with Worker(**options) as worker:
        worker.init()
        (first, replay), original = run(worker, "fixed_batch", 2)
        (rebound,), changed = run(worker, "query_midpoints", 1)
    with Worker(**options) as worker:
        worker.init()
        (fresh,), final = run(worker, "query_midpoints", 1)
    assert original == changed == final
    for name, value in first.items():
        compare(replay[name], value, exact=True)
    for name, value in rebound.items():
        compare(fresh[name], value, exact=True)
    assert not np.array_equal(first["scan_q"], rebound["scan_q"])
