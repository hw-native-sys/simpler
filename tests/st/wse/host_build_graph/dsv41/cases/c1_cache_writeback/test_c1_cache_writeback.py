# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original complete C1 writer/K/cache-reader cases with exact final checks."""

import os

import pytest

from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application
from .runner import run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", application.cases)
def test_c1_cache_writeback(request, case, tmp_path, st_device_ids):
    run_case(
        case,
        tmp_path,
        chip_level=requested_chip_level(request),
        profile=os.environ["DSV41_PROFILE"],
        pto_isa_root=None,
        device_ids=st_device_ids,
    )
