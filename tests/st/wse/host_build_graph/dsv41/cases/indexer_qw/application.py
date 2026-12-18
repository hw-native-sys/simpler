# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exact comparisons for the independent Q and head-weight projections."""

from . import golden

cases = ("fixed_batch", "query_midpoints")


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    expected = golden.reference(inputs)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        compare(actual[name], value, exact=True)
