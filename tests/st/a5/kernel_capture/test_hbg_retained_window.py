# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 level-2 swimlane records for retained HBG models."""

import pytest

from tests.st.common.kernel_capture.test_hbg_capture import check_retained_swimlane

pytestmark = [
    pytest.mark.device_count(1),
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("capture_replay"),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a5"]),
    pytest.mark.runtime("host_build_graph"),
]


@pytest.mark.manual(["a5"])
def test_hbg_l2_retained_window_reads_multiple_rows_per_worker(tmp_path, request):
    check_retained_swimlane(tmp_path, request, replay=1, level=2)
