# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from pathlib import Path

import pytest

from tests.st.wse.host_build_graph.scene_helpers import build_callable


@pytest.fixture(scope="session")
def wse_empty_callable():
    kernels = Path(__file__).resolve().parents[3] / "st/wse/host_build_graph/direct_launch/kernels"
    return build_callable("wsesim", kernels, "empty_orch.cpp", [], [])
