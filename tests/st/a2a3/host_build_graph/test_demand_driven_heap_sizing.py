# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""End-to-end demand-driven HBG GM heap sizing, reuse, and cap enforcement tests."""

import pytest

from tests.st.hbg_heap_sizing_support import (
    load_vector_example_callable,
    verify_demand_driven_heap_growth_reuse_and_cap_enforcement,
)


@pytest.mark.platforms(["a2a3sim", "a2a3"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(1)
def test_demand_driven_heap_growth_reuse_and_cap_enforcement(st_platform, st_device_ids):
    """Verify monotonic demand-driven HBG heap growth, reuse, and cap refusal."""
    callable_obj = load_vector_example_callable(st_platform)
    verify_demand_driven_heap_growth_reuse_and_cap_enforcement(callable_obj, st_platform, int(st_device_ids[0]))
