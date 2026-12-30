# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate the single-Device residual and expert stages against their original goldens."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, EXPERT_UP, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.ffn import inputs as samples
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.ffn.program import DOWN_GROUPS

# ── Results ───────────────────────────


def collect_fields(worker, fields, cap):
    views = {}
    for slot, producers in enumerate(EXPERT_UP):
        for suffix, width in (("q", 2304), ("s", 72)):
            name = f"slot{slot}_expert_full_{suffix}"
            views[name] = {
                rank: read(worker, endpoint, "u1", (cap, width))
                for rank, endpoint in zip(producers[:20], fields[name], strict=True)
            }
        root = DOWN_GROUPS[slot][0]
        views[f"slot{slot}_result"] = {root: read(worker, fields[f"slot{slot}_result"][0], "bf16", (cap, 5120))}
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
def test_ffn(worker, case, tmp_path):
    inputs = samples.make_inputs(case)
    handle = worker.register(ffn.build_preset(build_dir=tmp_path))
    try:
        for placement in (None, (119, *(physical_core_id(owner) for owner in range(1, CORES - 1)), 0)):
            with SramBinding(worker) as batch:
                args, fields, cap = ffn.prepare_preset(batch, inputs, placement)
                assert args.scalar_count() == 17 and args.scalar(16) == 0
            try:
                previous = None
                for _ in range(2 if placement is None else 1):
                    batch.wait(batch.launch(handle, args), timeout=300)
                    outputs = collect_fields(worker, fields, cap)
                    errors, count = golden.check_precision(case, outputs)
                    assert count > 0 and not errors, "\n".join(errors)
                    if previous is not None:
                        for name, tensors in outputs.items():
                            for rank, value in tensors.items():
                                np.testing.assert_array_equal(value, previous[name][rank])
                    previous = outputs
            finally:
                batch.close()
    finally:
        worker.unregister(handle)
