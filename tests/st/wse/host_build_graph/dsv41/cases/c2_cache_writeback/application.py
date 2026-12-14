# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original full-size C2 writeback cases and unchanged exact comparison."""

from . import golden

INTERFACE_VERSION = 2
cases = ("single_page", "cross_page_two_batches", "key_midpoints")
CACHE_OWNERS = (2, 5, 18, 26, 44, 65, 89, 110)
PROBE_BLOCK = 114


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected, exact=True)
