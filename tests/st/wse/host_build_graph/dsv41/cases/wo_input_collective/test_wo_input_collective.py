# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Run the original full operator acceptance criteria and verify actual tagged DMA routes."""

from collections import Counter
from functools import partial

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.collective_trace import transfers
from tests.st.wse.host_build_graph.dsv41.cases.wo_input import runner as wo
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.wo_input_collective import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def resident_inputs(worker, inputs, *, device_ids, **kwargs):
    def store(child, core, payload):
        base = worker.device_memory(worker_id=child).get_base_addr(coreid=core) + 0x900000
        upload(worker, base, payload)
        return Endpoint(base, len(payload), child, core, device_ids[child])

    # All roots are outside the consumer group. Move each rotation to the next device.
    roots = np.asarray(inputs["attention"].data).reshape(16, 32, 512)
    attention = tuple(store(i % 4, 16 + i // 4, encode_bf16(row)) for i, row in enumerate(roots))
    rotation = np.asarray(inputs["rotation"].data, dtype="<f4").tobytes()
    rotations = tuple(store((i // 8 + 1) % 4, (i // 32) * 8 + i % 8, rotation) for i in range(64))
    return program.prepare(
        worker, dict(inputs, attention=attention, rotation=rotations), device_ids=device_ids, **kwargs
    )


@pytest.mark.parametrize(
    "plan", [0, 1, 2, 3, "resident"], ids=["allgather", "gather-broadcast", "transpose", "scatter", "resident"]
)
def test_wo_input(monkeypatch, tmp_path, st_device_ids, plan):
    resident = plan == "resident"
    if resident:
        plan = 0
    monkeypatch.setattr(wo.program, "build", partial(program.build, plan=plan))
    monkeypatch.setattr(wo.program, "prepare", resident_inputs if resident else program.prepare)
    wo.run_case("fixed_batch", tmp_path, chip_level=2, device_ids=st_device_ids)
    expected = [
        {(101, 4224): 448},
        {(102, 4224): 56, (103, 33792): 56},
        {(104, 512): 448, (105, 16): 448, (106, 4096): 448, (107, 128): 448},
        {(102, 4224): 56, (108, 4096): 56, (109, 128): 56, (106, 4096): 448, (107, 128): 448},
    ][plan]
    # Eight of the default 512 attention slices stay on their original core.
    expected[110, 1024] = 512 if resident else 504
    if resident:
        expected[114, 2048] = 64
    assert transfers(tmp_path, cross_device={110: 768, 114: 128} if resident else {110: 768}) == Counter(
        {key: count * 2 for key, count in expected.items()}
    )
