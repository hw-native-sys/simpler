# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original layer case with caller-supplied serialized WSE resource."""

import os
from pathlib import Path

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.runner import run_with_worker

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_l25_c1_reuse(wse_layer_worker, st_device_ids):
    work = Path(os.environ["DSV41_LAYER_WORK"]) / "l25_c1_reuse"
    run_with_worker(wse_layer_worker, "l25_c1_reuse", work, pto_isa_root=None, device_ids=st_device_ids)
