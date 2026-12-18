# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original full layer comparison and native public build/deploy entry."""

from ....layers.l24_c1_reindex.program import build, deploy
from .. import context

INTERFACE_VERSION = 2
cases = ("l24_c1_reindex", "l24_c1_reindex_128k", "l24_c1_reindex_standalone", "l24_c1_reindex_standalone_128k")
__all__ = ["build", "deploy", "example", "cases", "final_checks"]


HANDOFF_EXACT = ("selected_positions",)
final_checks = {"layer_precision": context.check_c1_precision}


def example(case, run, compare):
    inputs = context.make_inputs(24, case)
    expected = context.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name in HANDOFF_EXACT:
            compare(actual[name], value)
        compare(actual[name], final_check="layer_precision")
