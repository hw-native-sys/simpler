# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original-size numerical and reuse checks on four reticles."""

import pytest

from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(4)]
CASES = ["fixed_batch", "random", "tail", "generation2", "zero", "boundary"]


def test_qa_norm(dsv41_workspace):
    program.run(CASES, dsv41_workspace.root / "results")


def test_fused_qa_norm(dsv41_workspace):
    program.run(CASES, dsv41_workspace.root / "results", fused=True)
