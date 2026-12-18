# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the same predicate, write and downstream read on A6 as on A5."""

from copy import deepcopy

from simpler_setup import scene_test
from tests.st.a5.host_build_graph.predicated_dispatch import test_predicated_dispatch as reference


@scene_test(level=2, runtime="host_build_graph")
class TestPredicatedDispatchA6(reference.TestPredicatedDispatchA5):
    CALLABLE = deepcopy(reference.TestPredicatedDispatchA5.CALLABLE)
    CASES = [
        {**case, "platforms": ["a6", "a5sim"], "manual": True} for case in reference.TestPredicatedDispatchA5.CASES
    ]
