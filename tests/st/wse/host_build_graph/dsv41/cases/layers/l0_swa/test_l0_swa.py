# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The original full-size L0 layer case."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.application import cases
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.runner import run_case
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_layer(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


def test_remapped_output_stages(request, tmp_path, st_device_ids):
    counts = {"wo_input": 30, "wo_projection": 20, "hc_ffn": 20, "gate": 30, "ffn": 30}
    rows = {
        name: tuple(tuple((7 * block + 5 * stage + child) % 30 for block in range(count)) for child in range(4))
        for stage, (name, count) in enumerate(counts.items(), start=1)
    }
    run_case(
        "l0_swa",
        tmp_path / "remapped",
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        stage_placements=rows,
    )
