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
from . import golden

INTERFACE_VERSION = 2
cases = ("l24_c1_reindex",)
__all__ = ["build", "deploy", "example", "cases"]


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    actual = run(inputs)
    for name, value in expected.items():
        if name in ("weights", "c2_state") or "_weight_" in name:
            compare(actual[name], value, atol=1e-5, rtol=1e-4, max_nrms=0.008)
        elif name.endswith("_result"):
            compare(actual[name], value, atol=0.002, rtol=0.016, max_nrms=0.008)
        else:
            compare(actual[name], value)
