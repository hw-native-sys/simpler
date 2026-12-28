# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Whole LM head on one Device."""

import subprocess
from pathlib import Path

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.lm_head import application
from tests.st.wse.host_build_graph.dsv41.cases.lm_head.runner import run_case
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.lm_head import program
from tests.st.wse.host_build_graph.dsv41.operators.lm_head.kernels.orchestration import deploy

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", application.cases)
def test_lm_head(case, tmp_path, st_platform, st_device_ids):
    run_case(case, tmp_path, st_platform, st_device_ids, program=program)


def test_lm_head_placement_remapped(tmp_path, st_platform, st_device_ids):
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    run_case("full_vocabulary", tmp_path, st_platform, st_device_ids, program=program, placement=(143, *cores[1:]))


def test_vocabulary_boundaries():
    """All C++ consumers and the Python upload slicing must agree at every N16 boundary."""
    assert len(deploy.BOUNDARIES) == 121
    checks = "\n".join(
        f"static_assert(dsv41::vocab::boundary({rank}) == {edge});" for rank, edge in enumerate(deploy.BOUNDARIES)
    )
    subprocess.run(
        ["c++", "-std=c++17", "-x", "c++", "-fsyntax-only", "-I", str(Path(deploy.__file__).parent), "-"],
        input='#include "vocabulary.h"\n' + checks,
        text=True,
        check=True,
    )
