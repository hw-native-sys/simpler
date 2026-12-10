# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original-size native WO cases and acknowledged arena reuse."""

import pytest

from . import application, program
from .cases.wo_mx32_boundary import application as boundary

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]


@pytest.mark.parametrize("case", application.cases)
def test_wo_projection(case, dsv41_workspace):
    if tuple(dsv41_workspace.devices) != (0, 1, 2, 3):
        pytest.skip("This WO placement contract selects physical devices0..3")
    metrics = program.run(case, dsv41_workspace.root / case, repeats=2)
    assert len(metrics) == 2 and all(row["passed"] for row in metrics)


@pytest.mark.parametrize("case", boundary.cases)
def test_wo_mx32_boundary(case, dsv41_workspace):
    if tuple(dsv41_workspace.devices) != (0, 1, 2, 3):
        pytest.skip("This WO placement contract selects physical devices0..3")
    metrics = program.run(case, dsv41_workspace.root / "wo_mx32_boundary" / case, application_module=boundary)
    assert len(metrics) == 2 and all(row["passed"] for row in metrics)
