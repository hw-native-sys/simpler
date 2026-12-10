# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The complete original layer and all declared terminal/replica contracts."""

import pytest

from . import program

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]


def test_l25_c1_reuse(dsv41_workspace):
    if dsv41_workspace.predecessors is None:
        pytest.skip("Provide genuine verified L20/L24 outputs via DSV41_RUN_ROOT")
    result = program.run(dsv41_workspace.root / "layer")
    assert len(result["metrics"]) == 110
    assert result["stages"] == program.EXPECTED_NATIVE_INVOCATIONS
    assert result["replicas"]["status"] == "PASS"
    assert len(result["replicas"]["checks"]) == 34
