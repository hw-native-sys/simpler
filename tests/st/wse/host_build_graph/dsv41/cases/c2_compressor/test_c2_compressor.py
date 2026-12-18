# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original source cases; native execution is serialized by the validation owner."""

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.placement import remapped_rows
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from .application import cases
from .resident import run_resident_case
from .runner import run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_operator(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


@pytest.mark.parametrize("case", ("norm", "norm_following", "norm_following_main_cache"))
def test_resident_whole_operator(request, case, tmp_path, st_device_ids):
    run_resident_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


def test_c2_compressor_placement_remapped(request, tmp_path, st_device_ids):
    rows = remapped_rows(20)
    run_case(
        "fixed_batch",
        tmp_path,
        device_ids=st_device_ids,
        placement=rows,
        chip_level=requested_chip_level(request, default=2),
    )


def test_c2_compressor_resident_remapped(request, tmp_path, st_device_ids):
    run_resident_case(
        "norm",
        tmp_path,
        placement=remapped_rows(20),
        chip_level=requested_chip_level(request, default=2),
        device_ids=st_device_ids,
    )
