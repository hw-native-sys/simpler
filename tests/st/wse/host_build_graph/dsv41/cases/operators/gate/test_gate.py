# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Gate routing, dispatch, replay and placement on a single Device."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, EXPERT_UP, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate

# ── Results ───────────────────────────


def collect_fields(worker, fields, cap):
    views = {
        "selected": {rank: read(worker, endpoint, "u1", (1, 24)) for rank, endpoint in enumerate(fields["selected"])},
        "weights": {rank: read(worker, endpoint, "<f4", (1, 6)) for rank, endpoint in enumerate(fields["weights"])},
    }
    for slot, members in enumerate(EXPERT_UP):
        prefix = f"slot{slot}_"
        views[prefix + "slot_count"] = {
            rank: read(worker, endpoint, "u1", (1, 8))
            for rank, endpoint in zip(members, fields[prefix + "count"], strict=True)
        }
        for suffix, width in (("q", 5120), ("s", 160)):
            views[prefix + "expert_input_" + suffix] = {
                rank: read(worker, endpoint, "u1", (cap, width))
                for rank, endpoint in zip(members, fields[prefix + "expert_input_" + suffix], strict=True)
            }
        if slot < 3:
            rank = members[0]
            views[prefix + "map"] = {rank: read(worker, fields[prefix + "map"][0], "u1", (cap, 8))}
            for row in range(cap):
                views[prefix + f"index_{row}"] = {rank: read(worker, fields[prefix + f"index_{row}"][0], "u1", (1, 4))}
                views[prefix + f"weight_{row}"] = {
                    rank: read(worker, fields[prefix + f"weight_{row}"][0], "<f4", (1, 1))
                }
    return views


# ── Execution ─────────────────────────

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as runtime:
        runtime.init()
        yield runtime


@pytest.mark.parametrize("case", samples.CASES)
def test_gate(worker, case, tmp_path):
    inputs = samples.make_inputs(case)
    handle = worker.register(gate.build_fields(build_dir=tmp_path))
    try:
        for placement in (None, (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0)):
            with SramBinding(worker) as batch:
                args, fields = gate.prepare_fields(batch, inputs, placement)
                assert args.scalar_count() == 16 and args.scalar(15) == 8
            try:
                previous = None
                for _ in range(2 if placement is None else 1):
                    batch.wait(batch.launch(handle, args), timeout=300)
                    outputs = collect_fields(worker, gate.gate_outputs(fields, observe_dispatch=True), 16)
                    errors, count = golden.check_precision(case, outputs)
                    assert count > 0 and not errors, "\n".join(errors)
                    if previous is not None:
                        for name, tensors in outputs.items():
                            for rank, value in tensors.items():
                                np.testing.assert_array_equal(value, previous[name][rank])
                    previous = outputs
            finally:
                batch.close()
        with SramBinding(worker) as batch:
            args, tied = gate.prepare_fields(
                batch, dict(inputs, weights=np.zeros_like(inputs["weights"]), bias=np.zeros_like(inputs["bias"]))
            )
        try:
            batch.wait(batch.launch(handle, args), timeout=300)
            results = gate.gate_outputs(tied)
            for ids, weights in zip(results["selected"], results["weights"], strict=True):
                np.testing.assert_array_equal(read(worker, ids, "<i4", (6,)), np.arange(6))
                np.testing.assert_allclose(read(worker, weights, "<f4", (6,)), 0.25, atol=1e-6)
        finally:
            batch.close()
    finally:
        worker.unregister(handle)


@pytest.mark.parametrize("column", [0, 1], ids=["codes", "scales"])
def test_external_mx_length(worker, column):
    inputs = samples.make_inputs("fixed_batch")
    external = list(inputs["external_mx"])
    external[column] = external[column][..., :-1]
    with pytest.raises(ValueError, match="Gate external_mx"), SramBinding(worker) as batch:
        gate.prepare_fields(batch, dict(inputs, external_mx=external))
