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

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.collective_trace import transfers
from tests.st.wse.host_build_graph.dsv41.cases.engram import runner as engram
from tests.st.wse.host_build_graph.dsv41.operators.engram_collective import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", ["fixed_batch", "remapped", "masked"])
def test_engram(monkeypatch, tmp_path, st_device_ids, case):
    monkeypatch.setattr(engram.program, "build", program.build)
    monkeypatch.setattr(engram.program, "deploy", program.deploy)
    engram.run_case(case, tmp_path, chip_level=2, device_ids=st_device_ids)
    assert transfers(tmp_path, cross_device={121: 240, 122: 3, 123: 120}) == Counter(
        {(121, 12672): 316, (122, 192): 3, (123, 512): 158}
    )
    if case == "fixed_batch":
        assert transfers(tmp_path, "capture-layer-lookup", cross_device={121: 240, 123: 120}) == Counter(
            {(121, 12672): 316, (123, 512): 158}
        )
