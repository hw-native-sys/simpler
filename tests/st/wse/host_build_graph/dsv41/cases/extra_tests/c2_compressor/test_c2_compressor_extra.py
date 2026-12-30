# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run each complete compressor on a single Device."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    physical_core_id,
)

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize(
    ("case", "remapped"),
    [("norm", False), ("norm_following", False), ("norm_following_main_cache", False), ("norm_following", True)],
)
def test_resident_whole_operator(case, remapped, tmp_path, st_platform, st_device_ids, monkeypatch):
    from .resident import run_resident_case  # noqa: PLC0415

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    placement = (119, *(physical_core_id(i) for i in range(1, CORES - 1)), 0) if remapped else None
    run_resident_case(case, tmp_path, platform=st_platform, device_ids=st_device_ids, placement=placement)
