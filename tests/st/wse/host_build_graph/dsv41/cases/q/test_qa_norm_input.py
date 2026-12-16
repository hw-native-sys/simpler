# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Whole Q execution through the source-declared resident QR binding."""

import os

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.q.runner import run_case
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.runtime("host_build_graph"),
]


def test_gather_reads_only_quantized_shards_and_preserves_padding(request, tmp_path, st_device_ids):
    run_case(
        "q_small",
        tmp_path,
        chip_level=requested_chip_level(request),
        profile=os.environ["DSV41_PROFILE"],
        pto_isa_root=None,
        source_mode="qr_source",
        device_ids=st_device_ids,
    )
